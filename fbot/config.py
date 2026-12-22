"""All settings in one place.

Every value can be overridden with an environment variable (in GitHub Actions:
Settings -> Secrets and variables -> Actions -> Variables), so changing models or
budget never needs a code change.

Model ids change every few months. Run `uv run python check_models.py` (or the
"Check models" workflow) at the start of each season and put the current ids into
the FORECASTERS / CRITIC_MODEL / UTILITY_MODEL variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Tier:
    """A set of models with a rough cost per question (USD).

    `est_cost_per_question` is only used to choose a tier from the remaining
    credits. Replace it with the real figure from logs/forecasts.jsonl
    (field `cost_usd`) after the first few dozen questions.
    """

    name: str
    forecasters: list[str]
    critic_model: str | None
    critic_rounds: int
    est_cost_per_question: float


# Defaults as of December 2026 (OpenRouter ids). Different vendors on purpose:
# bot makers report that several model families beat many samples of one model.
LEAN = Tier(
    name="lean",
    forecasters=[
        "openrouter/google/gemini-4-hydrogen",
        "openrouter/anthropic/claude-sonnet-5.5",
        "openrouter/openai/gpt-6-luna",
    ],
    critic_model=None,
    critic_rounds=0,
    est_cost_per_question=0.08,
)

STANDARD = Tier(
    name="standard",
    forecasters=[
        "openrouter/google/gemini-4-argon",
        "openrouter/anthropic/claude-opus-5.5",
        "openrouter/openai/gpt-6.1-sol",
    ],
    critic_model="openrouter/openai/gpt-6.1-sol",
    critic_rounds=1,
    est_cost_per_question=0.90,
)

TIERS = {"lean": LEAN, "standard": STANDARD}


@dataclass
class Settings:
    # --- which questions -------------------------------------------------
    # Slug or numeric id of the seasonal tournament. Empty = the id that the
    # installed forecasting-tools version calls "current" (may be last season!).
    tournament_id: str = field(default_factory=lambda: _env("TOURNAMENT_ID", ""))
    minibench_id: str = field(default_factory=lambda: _env("MINIBENCH_ID", "minibench"))
    forecast_minibench: bool = field(default_factory=lambda: _env_bool("FORECAST_MINIBENCH", True))

    # --- models -----------------------------------------------------------
    # "auto" picks the best tier that the remaining credits can pay for.
    tier: str = field(default_factory=lambda: _env("TIER", "auto"))
    forecasters_override: list[str] = field(default_factory=lambda: _env_list("FORECASTERS", []))
    critic_model_override: str = field(default_factory=lambda: _env("CRITIC_MODEL", ""))
    critic_rounds_override: int = field(default_factory=lambda: _env_int("CRITIC_ROUNDS", -1))
    # Cheap model for web-search briefs and as a fallback answer parser.
    utility_model: str = field(default_factory=lambda: _env("UTILITY_MODEL", "openrouter/openai/gpt-6-luna"))
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 300))
    max_output_tokens: int = field(default_factory=lambda: _env_int("MAX_OUTPUT_TOKENS", 16000))

    # --- research lanes (each fails soft) -----------------------------------
    use_asknews: bool = field(default_factory=lambda: _env_bool("USE_ASKNEWS", True))
    use_web_search: bool = field(default_factory=lambda: _env_bool("USE_WEB_SEARCH", True))
    use_resolution_sources: bool = field(default_factory=lambda: _env_bool("USE_RESOLUTION_SOURCES", True))
    use_markets: bool = field(default_factory=lambda: _env_bool("USE_MARKETS", True))
    web_search_results: int = field(default_factory=lambda: _env_int("WEB_SEARCH_RESULTS", 5))

    # --- final forecast guards ----------------------------------------------
    binary_floor: float = field(default_factory=lambda: _env_float("BINARY_FLOOR", 0.02))
    binary_ceiling: float = field(default_factory=lambda: _env_float("BINARY_CEILING", 0.98))
    mc_floor: float = field(default_factory=lambda: _env_float("MC_FLOOR", 0.01))
    # Shrink toward 50% when members disagree about the side of 50% (k<1 shrinks).
    disagreement_shrink: float = field(default_factory=lambda: _env_float("DISAGREEMENT_SHRINK", 1.0))

    # --- budget ---------------------------------------------------------------
    # Stop (and fail the workflow, which e-mails the repo owner) below this.
    min_credits_usd: float = field(default_factory=lambda: _env_float("MIN_CREDITS_USD", 2.0))
    # Questions expected until the end of the season; used by TIER=auto.
    season_end: str = field(default_factory=lambda: _env("SEASON_END", ""))  # YYYY-MM-DD
    questions_per_day: float = field(default_factory=lambda: _env_float("QUESTIONS_PER_DAY", 7.0))
    max_questions_per_run: int = field(default_factory=lambda: _env_int("MAX_QUESTIONS_PER_RUN", 40))

    # --- output ------------------------------------------------------------------
    publish: bool = field(default_factory=lambda: _env_bool("PUBLISH", True))
    log_dir: str = field(default_factory=lambda: _env("LOG_DIR", "logs"))


def resolve_tier(settings: Settings, chosen: Tier) -> Tier:
    """Apply FORECASTERS / CRITIC_MODEL / CRITIC_ROUNDS overrides to a tier."""
    forecasters = settings.forecasters_override or chosen.forecasters
    critic = settings.critic_model_override or chosen.critic_model
    rounds = chosen.critic_rounds if settings.critic_rounds_override < 0 else settings.critic_rounds_override
    if not critic:
        rounds = 0
    return Tier(
        name=chosen.name + ("+custom" if settings.forecasters_override else ""),
        forecasters=forecasters,
        critic_model=critic,
        critic_rounds=rounds,
        est_cost_per_question=chosen.est_cost_per_question,
    )
