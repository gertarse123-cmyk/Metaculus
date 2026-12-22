"""Combining the ensemble members' forecasts.

Choices and the evidence behind them (Metaculus bot-maker reports, 2025-2026):
- Plain mean of members beat median, trimmed mean, a judge model and an
  extremizer for at least one prize-winning bot; never publish a number outside
  the members' own range (the mean never does).
- Clamping binary forecasts to roughly 2-98% limits the damage of confident misses.
- Numeric: the pointwise mean of the members' CDFs (a mixture) keeps the spread
  of disagreement instead of hiding it, as a median of CDFs would.
"""

from __future__ import annotations

import math
from statistics import mean


def aggregate_binary(
    probs: list[float],
    floor: float = 0.02,
    ceiling: float = 0.98,
    disagreement_shrink: float = 1.0,
) -> float:
    if not probs:
        raise ValueError("no member forecasts")
    p = mean(probs)
    # Members on both sides of 50%: optionally pull toward 50% (k<1).
    if disagreement_shrink != 1.0 and min(probs) < 0.4 and max(probs) > 0.6:
        p = 0.5 + (p - 0.5) * disagreement_shrink
    return min(ceiling, max(floor, p))


def aggregate_multiple_choice(
    member_dists: list[dict[str, float]], options: list[str], floor: float = 0.01
) -> dict[str, float]:
    if not member_dists:
        raise ValueError("no member forecasts")
    avg = {opt: mean(d[opt] for d in member_dists) for opt in options}
    return apply_floor(avg, floor)


def apply_floor(dist: dict[str, float], floor: float) -> dict[str, float]:
    """Give every option at least `floor` and keep the sum at exactly 1."""
    n = len(dist)
    if floor * n >= 1:
        raise ValueError("floor too high for number of options")
    total = sum(dist.values())
    norm = {k: v / total for k, v in dist.items()}
    # Distribute: options under the floor are lifted, others scaled down.
    low = {k for k, v in norm.items() if v < floor}
    while True:
        rest_mass = 1 - floor * len(low)
        rest_total = sum(v for k, v in norm.items() if k not in low)
        scaled = {k: (floor if k in low else v * rest_mass / rest_total) for k, v in norm.items()}
        new_low = {k for k, v in scaled.items() if v < floor - 1e-12}
        if new_low <= low:
            break
        low |= new_low
    # exact sum to 1 (fix float drift on the largest option)
    drift = 1 - sum(scaled.values())
    top = max(scaled, key=scaled.get)
    scaled[top] += drift
    return scaled


def mean_cdf(cdfs: list[list[float]]) -> list[float]:
    """Pointwise mean of CDFs evaluated on the same grid."""
    if not cdfs:
        raise ValueError("no CDFs")
    length = len(cdfs[0])
    if any(len(c) != length for c in cdfs):
        raise ValueError("CDF grids differ")
    return [mean(c[i] for c in cdfs) for i in range(length)]


def spread_summary(probs: list[float]) -> str:
    if not probs:
        return ""
    return f"members {', '.join(f'{p:.0%}' for p in probs)}; range {min(probs):.0%}-{max(probs):.0%}"


def logit(p: float) -> float:
    p = min(1 - 1e-9, max(1e-9, p))
    return math.log(p / (1 - p))
