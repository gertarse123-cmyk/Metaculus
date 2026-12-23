"""Run the bot.

  uv run python main.py --mode tournament        # seasonal tournament + MiniBench, once
  uv run python main.py --mode loop --minutes 110  # keep polling (used by GitHub Actions)
  uv run python main.py --mode test_questions --dry-run  # bot-testing-area, nothing published

Every forecast is appended to logs/forecasts.jsonl with member forecasts, cost and
which research lanes worked; the research text is archived in logs/research/ so
later backtests can replay it without leaking the outcome.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import dotenv

dotenv.load_dotenv()

from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()

from forecasting_tools import MetaculusClient  # noqa: E402
from forecasting_tools.helpers.metaculus_client import ApiFilter  # noqa: E402

from fbot.budget import OutOfCredits, choose_tier, ensure_credits, read_key_status  # noqa: E402
from fbot.config import Settings, resolve_tier  # noqa: E402
from fbot.forecaster import EnsembleBot  # noqa: E402

logger = logging.getLogger("fbot")
TEST_TOURNAMENT = "bot-testing-area"


def tournament_ids(settings: Settings, mode: str) -> list[str | int]:
    if mode == "test_questions":
        return [TEST_TOURNAMENT]
    if mode == "minibench":
        return [settings.minibench_id]
    seasonal: str | int = settings.tournament_id or MetaculusClient.CURRENT_AI_COMPETITION_ID
    ids: list[str | int] = [seasonal]
    if settings.forecast_minibench:
        ids.append(settings.minibench_id)
    return ids


async def open_questions(client: MetaculusClient, tid: str | int):
    api_filter = ApiFilter(allowed_tournaments=[tid], allowed_statuses=["open"], group_question_mode="unpack_subquestions")
    return await client.get_questions_matching_filter(api_filter)


def append_log(settings: Settings, record: dict, research: str | None, key: str) -> None:
    log_dir = Path(settings.log_dir)
    (log_dir / "research").mkdir(parents=True, exist_ok=True)
    with open(log_dir / "forecasts.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    if research:
        (log_dir / "research" / f"{key}.md").write_text(research, encoding="utf-8")


def readable(prediction) -> str:
    try:
        if isinstance(prediction, float):
            return f"{prediction:.4f}"
        if hasattr(prediction, "predicted_options"):
            return json.dumps({o.option_name: round(o.probability, 4) for o in prediction.predicted_options}, ensure_ascii=False)
        if hasattr(prediction, "declared_percentiles"):
            return json.dumps({round(p.percentile, 2): p.value for p in prediction.declared_percentiles})
    except Exception:  # noqa: BLE001
        pass
    return str(prediction)[:500]


async def run_once(settings: Settings, mode: str, dry_run: bool, deadline: float | None = None) -> tuple[int, int]:
    """Forecast every open, not-yet-forecast question. Returns (done, failed)."""
    client = MetaculusClient()
    done = failed = 0
    for tid in tournament_ids(settings, mode):
        try:
            questions = await open_questions(client, tid)
        except Exception as exc:  # noqa: BLE001
            logger.error("could not load questions for %s: %s", tid, exc)
            failed += 1
            continue
        todo = [q for q in questions if not q.already_forecasted]
        logger.info("%s: %d open, %d new", tid, len(questions), len(todo))
        for question in todo:
            if done + failed >= settings.max_questions_per_run:
                logger.info("MAX_QUESTIONS_PER_RUN reached")
                return done, failed
            if deadline and time.time() > deadline:
                return done, failed
            status = read_key_status()
            ensure_credits(settings, status)  # raises OutOfCredits
            tier = resolve_tier(settings, choose_tier(settings, status.remaining if status else None))
            bot = EnsembleBot(settings, tier)
            bot.publish_reports_to_metaculus = settings.publish and not dry_run
            started = time.time()
            reports = await bot.forecast_questions([question], return_exceptions=True)
            report = reports[0] if reports else None
            after = read_key_status()
            cost = (after.usage - status.usage) if (after and status and after.usage is not None and status.usage is not None) else None
            key = str(question.id_of_question)
            record = {
                "time": datetime.now(timezone.utc).isoformat(),
                "tournament": tid,
                "post_id": question.id_of_post,
                "question_id": question.id_of_question,
                "url": question.page_url,
                "type": type(question).__name__,
                "title": question.question_text,
                "tier": tier.name,
                "models": tier.forecasters,
                "critic_rounds": tier.critic_rounds,
                "member_values": bot.member_values.get(key),
                "lanes": bot.lane_status.get(key),
                "cost_usd": round(cost, 4) if cost is not None else None,
                "seconds": round(time.time() - started, 1),
                "published": bot.publish_reports_to_metaculus,
            }
            if isinstance(report, BaseException) or report is None:
                record["error"] = f"{type(report).__name__}: {str(report)[:500]}"
                failed += 1
                logger.error("FAILED %s: %s", question.page_url, record["error"])
                append_log(settings, record, None, key)
            else:
                record["final"] = readable(report.prediction)
                done += 1
                logger.info("OK %s -> %s (cost %s)", question.page_url, record["final"], record["cost_usd"])
                append_log(settings, record, bot.research_text.get(key), key)
    return done, failed


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Metaculus ensemble forecasting bot")
    parser.add_argument("--mode", choices=["tournament", "minibench", "test_questions", "loop"], default="tournament")
    parser.add_argument("--dry-run", action="store_true", help="forecast but do not publish")
    parser.add_argument("--minutes", type=float, default=110, help="loop mode: how long to keep polling")
    parser.add_argument("--interval", type=float, default=15, help="loop mode: minutes between polls")
    args = parser.parse_args()

    if not os.getenv("METACULUS_TOKEN"):
        # Not configured yet: stay green so scheduled runs don't e-mail failures every 2 hours.
        logger.warning("METACULUS_TOKEN is not set: nothing to do until the secret is added")
        return 0
    if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        # No model key yet (credits not received): every question would fail and turn
        # the workflow red every 2 hours. Stay green until the key is added.
        logger.warning("No model API key (OPENROUTER_API_KEY) set: nothing to do until it is added")
        return 0
    settings = Settings()
    total_done = total_failed = 0
    try:
        if args.mode == "loop":
            deadline = time.time() + args.minutes * 60
            while time.time() < deadline:
                d, f = asyncio.run(run_once(settings, "tournament", args.dry_run, deadline))
                total_done += d
                total_failed += f
                remaining = deadline - time.time()
                if remaining < args.interval * 60:
                    break
                time.sleep(args.interval * 60)
        else:
            total_done, total_failed = asyncio.run(run_once(settings, args.mode, args.dry_run))
    except OutOfCredits as exc:
        logger.error("STOPPED: %s", exc)
        return 3
    logger.info("finished: %d forecasts, %d failures", total_done, total_failed)
    # A failure makes the workflow red, and GitHub e-mails the repo owner.
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
