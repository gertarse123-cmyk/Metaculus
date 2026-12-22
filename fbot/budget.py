"""Credit checks against the OpenRouter key (the free credits arrive as such a key).

GET https://openrouter.ai/api/v1/key returns usage and, for keys with a limit,
`limit_remaining`. Reading it before and after each question gives the exact
cost of that question, whatever litellm's own cost tracking says.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone

import requests

from .config import LEAN, STANDARD, Settings, Tier

logger = logging.getLogger(__name__)


@dataclass
class KeyStatus:
    usage: float | None
    limit: float | None
    remaining: float | None


def read_key_status() -> KeyStatus | None:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        resp = requests.get(
            "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=20
        )
        resp.raise_for_status()
        data = resp.json().get("data", {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not read OpenRouter key status: %s", exc)
        return None
    usage = data.get("usage")
    limit = data.get("limit")
    remaining = data.get("limit_remaining")
    if remaining is None and limit is not None and usage is not None:
        remaining = float(limit) - float(usage)
    return KeyStatus(
        usage=float(usage) if usage is not None else None,
        limit=float(limit) if limit is not None else None,
        remaining=float(remaining) if remaining is not None else None,
    )


def expected_remaining_questions(settings: Settings, today: date | None = None) -> float | None:
    if not settings.season_end:
        return None
    today = today or datetime.now(timezone.utc).date()
    end = date.fromisoformat(settings.season_end)
    days = max(0, (end - today).days)
    return max(1.0, days * settings.questions_per_day)


def choose_tier(settings: Settings, remaining_credits: float | None, today: date | None = None) -> Tier:
    """TIER=lean|standard forces a tier. TIER=auto: the best tier whose estimated
    cost per question fits in remaining credits / expected remaining questions.
    Unknown credits or season end -> lean (the safe choice)."""
    if settings.tier in ("lean", "standard"):
        return LEAN if settings.tier == "lean" else STANDARD
    questions_left = expected_remaining_questions(settings, today)
    if remaining_credits is None or questions_left is None:
        return LEAN
    per_question = remaining_credits / questions_left
    return STANDARD if per_question >= STANDARD.est_cost_per_question else LEAN


class OutOfCredits(RuntimeError):
    pass


def ensure_credits(settings: Settings, status: KeyStatus | None) -> None:
    if status is None or status.remaining is None:
        return
    if status.remaining < settings.min_credits_usd:
        raise OutOfCredits(
            f"OpenRouter credits left ${status.remaining:.2f} < MIN_CREDITS_USD ${settings.min_credits_usd:.2f}"
        )
