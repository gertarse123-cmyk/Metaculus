"""Backtest the bot on questions that have already resolved.

Leak control (the main trap in forecasting backtests):
- The bot is told that "today" is the question's open time, and AskNews is asked
  only for articles published before that moment. Web search, resolution pages
  and prediction markets are switched off: they would show the answer.
- If logs/research/<question_id>.md exists (research archived when the live bot
  forecast that question), it is reused instead: that is the cleanest replay.
- Models know what happened before their training cutoff. Use --min-open-date
  (a date after the models' cutoff) so they cannot simply remember outcomes.

Steps (all need METACULUS_TOKEN; `run` also needs OPENROUTER_API_KEY and spends credits):
  uv run python backtest.py fetch --tournaments minibench --resolved-after 2026-11-01 --limit 60
  uv run python backtest.py plan  --tier lean
  uv run python backtest.py run   --tier lean --name lean --max-cost 3
  uv run python backtest.py run   --tier lean --critic-rounds 1 --critic-model openrouter/openai/gpt-6.1-sol --name lean_critic --max-cost 5
  uv run python backtest.py report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dotenv

dotenv.load_dotenv()

from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import CanceledResolution, OutOfBoundsResolution  # noqa: E402
from forecasting_tools.helpers.metaculus_client import ApiFilter  # noqa: E402

from fbot.budget import read_key_status  # noqa: E402
from fbot.config import TIERS, Settings, resolve_tier  # noqa: E402
from fbot.forecaster import EnsembleBot  # noqa: E402
from fbot.scoring import binary_scores, bootstrap_diff, continuous_scores, mc_scores  # noqa: E402

logger = logging.getLogger("backtest")
DATA = Path("backtest_data")
QUESTIONS_FILE = DATA / "questions.json"
RESULTS = DATA / "results"
TYPES = {"binary": BinaryQuestion, "multiple_choice": MultipleChoiceQuestion, "numeric": NumericQuestion, "date": DateQuestion}


# ----------------------------------------------------------------------------- fetch
def cmd_fetch(args) -> int:
    client = MetaculusClient()
    tournaments = [t.strip() for t in args.tournaments.split(",") if t.strip()]
    api_filter = ApiFilter(
        allowed_tournaments=tournaments,
        allowed_statuses=["resolved"],
        allowed_types=["binary", "multiple_choice", "numeric", "date"],
        scheduled_resolve_time_gt=datetime.fromisoformat(args.resolved_after).replace(tzinfo=timezone.utc),
        open_time_gt=datetime.fromisoformat(args.min_open_date).replace(tzinfo=timezone.utc) if args.min_open_date else None,
        group_question_mode="unpack_subquestions",
    )
    questions = asyncio.run(client.get_questions_matching_filter(api_filter, num_questions=args.limit, error_if_question_target_missed=False))
    keep = []
    for q in questions:
        res = q.typed_resolution
        if res is None or isinstance(res, CanceledResolution) or q.open_time is None:
            continue
        keep.append({"type": q.get_question_type(), "data": json.loads(q.model_dump_json())})
    DATA.mkdir(exist_ok=True)
    QUESTIONS_FILE.write_text(json.dumps(keep, ensure_ascii=False, indent=1))
    by_type: dict[str, int] = {}
    for item in keep:
        by_type[item["type"]] = by_type.get(item["type"], 0) + 1
    print(f"saved {len(keep)} resolved questions to {QUESTIONS_FILE}: {by_type}")
    return 0


def load_questions(path: Path) -> list[MetaculusQuestion]:
    items = json.loads(path.read_text())
    return [TYPES[i["type"]].model_validate(i["data"]) for i in items if i["type"] in TYPES]


# ----------------------------------------------------------------------------- plan / run
def build_tier(args, settings: Settings):
    if args.forecasters:
        settings.forecasters_override = [m.strip() for m in args.forecasters.split(",")]
    if args.critic_model:
        settings.critic_model_override = args.critic_model
    if args.critic_rounds is not None:
        settings.critic_rounds_override = args.critic_rounds
    return resolve_tier(settings, TIERS[args.tier])


def cmd_plan(args) -> int:
    settings = Settings()
    tier = build_tier(args, settings)
    questions = load_questions(Path(args.questions))
    calls = len(tier.forecasters) * (1 + 2 * tier.critic_rounds)
    est = len(questions) * tier.est_cost_per_question
    print(f"{len(questions)} questions x {calls} model calls (models: {tier.forecasters}, critic rounds {tier.critic_rounds})")
    print(f"rough cost: ${est:.2f} (tier estimate ${tier.est_cost_per_question}/question; check real cost after 5 questions)")
    return 0


def outcome_position(question, final) -> float | str:
    res = question.typed_resolution
    if res == OutOfBoundsResolution.BELOW_LOWER_BOUND:
        return "below"
    if res == OutOfBoundsResolution.ABOVE_UPPER_BOUND:
        return "above"
    value = res.timestamp() if isinstance(res, datetime) else float(res)
    xs = [p.value for p in final.get_cdf()]
    if value < xs[0]:
        return "below"
    if value > xs[-1]:
        return "above"
    for i in range(len(xs) - 1):
        if xs[i] <= value <= xs[i + 1]:
            span = xs[i + 1] - xs[i]
            return i + ((value - xs[i]) / span if span else 0.0)
    return len(xs) - 2


def score(question, prediction) -> dict[str, float]:
    if isinstance(question, BinaryQuestion):
        return binary_scores(float(prediction), bool(question.typed_resolution))
    if isinstance(question, MultipleChoiceQuestion):
        dist = {o.option_name: o.probability for o in prediction.predicted_options}
        return mc_scores(dist, str(question.typed_resolution))
    cdf = [p.percentile for p in prediction.get_cdf()]
    return continuous_scores(cdf, outcome_position(question, prediction))


async def run_variant(args) -> int:
    settings = Settings()
    settings.publish = False
    settings.use_web_search = settings.use_resolution_sources = settings.use_markets = False
    if args.no_research:
        settings.use_asknews = False
    tier = build_tier(args, settings)
    questions = load_questions(Path(args.questions))
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.name}.jsonl"
    done_ids = set()
    if out.exists():
        done_ids = {json.loads(line)["question_id"] for line in out.read_text().splitlines() if line.strip()}
    start = read_key_status()
    archive = Path(args.archive_dir)
    for q in questions:
        if q.id_of_question in done_ids:
            continue
        now = read_key_status()
        if start and now and start.usage is not None and now.usage is not None and now.usage - start.usage > args.max_cost:
            print(f"stopping: spent ${now.usage - start.usage:.2f} > --max-cost {args.max_cost}")
            break
        as_of = q.open_time + timedelta(hours=1)
        bot = EnsembleBot(settings, tier, as_of=as_of)
        archived = archive / f"{q.id_of_question}.md"
        if archived.exists() and not args.no_research:
            bot.research_override[str(q.id_of_question)] = archived.read_text()
        if args.no_research:
            bot.research_override[str(q.id_of_question)] = "No research available. Forecast from the question text and your background knowledge as of the date given."
        try:
            pred = await bot.forecast_offline(q)
            prediction = pred.prediction_value
            s = score(q, prediction)
            row = {"question_id": q.id_of_question, "type": q.get_question_type(), "title": q.question_text,
                   "as_of": as_of.isoformat(), "scores": s, "members": bot.member_values.get(str(q.id_of_question)),
                   "lanes": bot.lane_status.get(str(q.id_of_question))}
            if isinstance(prediction, float):
                row["p"] = prediction
                row["outcome"] = bool(q.typed_resolution)
        except Exception as exc:  # noqa: BLE001
            row = {"question_id": q.id_of_question, "type": q.get_question_type(), "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(q.id_of_question, row.get("scores") or row.get("error"))
    end = read_key_status()
    if start and end and start.usage is not None and end.usage is not None:
        print(f"credits spent by this run: ${end.usage - start.usage:.2f}")
    return 0


# ----------------------------------------------------------------------------- report
def calibration_table(rows: list[dict]) -> str:
    bins = [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)]
    lines = ["  forecast bin | n | mean forecast | share Yes"]
    for lo, hi in bins:
        sel = [r for r in rows if "p" in r and lo <= r["p"] < hi]
        if sel:
            mp = sum(r["p"] for r in sel) / len(sel)
            yes = sum(1 for r in sel if r["outcome"]) / len(sel)
            lines.append(f"  {lo:.0%}-{min(hi, 1):.0%} | {len(sel)} | {mp:.0%} | {yes:.0%}")
    return "\n".join(lines)


def cmd_report(args) -> int:
    variants = {}
    for path in sorted(RESULTS.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        variants[path.stem] = {r["question_id"]: r for r in rows}
    if not variants:
        print("no results yet")
        return 1
    for name, rows in variants.items():
        ok = [r for r in rows.values() if "scores" in r]
        errors = len(rows) - len(ok)
        if not ok:
            print(f"{name}: no scored rows ({errors} errors)")
            continue
        mean_base = sum(r["scores"]["baseline"] for r in ok) / len(ok)
        binary = [r for r in ok if r["type"] == "binary"]
        brier = sum(r["scores"]["brier"] for r in binary) / len(binary) if binary else math.nan
        print(f"\n== {name}: {len(ok)} scored, {errors} errors | mean baseline-like score {mean_base:+.1f} | binary Brier {brier:.3f} (n={len(binary)})")
        if binary:
            print(calibration_table(binary))
    names = list(variants)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = variants[names[i]], variants[names[j]]
            shared = [q for q in a if q in b and "scores" in a[q] and "scores" in b[q]]
            if len(shared) < 5:
                continue
            d, lo, hi = bootstrap_diff([a[q]["scores"]["baseline"] for q in shared], [b[q]["scores"]["baseline"] for q in shared])
            verdict = "no clear difference" if lo <= 0 <= hi else (f"{names[i]} better" if d > 0 else f"{names[j]} better")
            print(f"\n{names[i]} minus {names[j]} on {len(shared)} shared questions: {d:+.1f} per question (90% CI {lo:+.1f} to {hi:+.1f}) -> {verdict}")
    print("\nSmall samples mislead: one bot maker saw +23.9 per question on 10 questions turn into -12.7 later. Trust differences only when the interval excludes 0 on 40+ questions.")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--tournaments", default="minibench")
    f.add_argument("--resolved-after", default="2026-10-01")
    f.add_argument("--min-open-date", default="", help="only questions opened after this date (after the models' training cutoff)")
    f.add_argument("--limit", type=int, default=60)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--questions", default=str(QUESTIONS_FILE))
        p.add_argument("--tier", choices=list(TIERS), default="lean")
        p.add_argument("--forecasters", default="")
        p.add_argument("--critic-model", default="")
        p.add_argument("--critic-rounds", type=int, default=None)
        if name == "run":
            p.add_argument("--name", required=True)
            p.add_argument("--max-cost", type=float, default=3.0, help="stop after spending this many USD")
            p.add_argument("--no-research", action="store_true", help="blind baseline: measures what research adds")
            p.add_argument("--archive-dir", default="logs/research")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.cmd == "fetch":
        return cmd_fetch(args)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "run":
        return asyncio.run(run_variant(args))
    return cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
