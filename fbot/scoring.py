"""Proper scores for backtests.

`baseline_*` follow the shape of Metaculus' baseline score (log score relative
to a uniform/50% forecast, x100): 0 = no better than chance, positive = better.
They are close to, not identical with, the official formulas, which is fine for
comparing variants of this bot on the same questions.
"""

from __future__ import annotations

import math
import random
from statistics import mean


def binary_scores(p: float, outcome: bool) -> dict[str, float]:
    q = p if outcome else 1 - p
    q = min(max(q, 1e-6), 1 - 1e-6)
    return {"baseline": 100 * math.log2(q / 0.5), "brier": (p - (1.0 if outcome else 0.0)) ** 2, "log": math.log(q)}


def mc_scores(dist: dict[str, float], outcome: str) -> dict[str, float]:
    n = len(dist)
    q = min(max(dist.get(outcome, 0.0), 1e-6), 1.0)
    brier = sum((v - (1.0 if k == outcome else 0.0)) ** 2 for k, v in dist.items())
    return {"baseline": 100 * math.log2(q * n) / math.log2(n), "brier": brier, "log": math.log(q)}


def continuous_scores(cdf: list[float], outcome_index: float | str) -> dict[str, float]:
    """cdf: values on the question's grid (len k+1, k bins inside the range).
    outcome_index: position 0..k on that grid, or 'below'/'above'."""
    k = len(cdf) - 1
    if outcome_index == "below":
        mass, width = cdf[0], 1.0
    elif outcome_index == "above":
        mass, width = 1 - cdf[-1], 1.0
    else:
        i = min(k - 1, max(0, int(math.floor(float(outcome_index)))))
        mass, width = cdf[i + 1] - cdf[i], 1.0 / k
    density_ratio = max(mass, 1e-6) / width  # vs a uniform density of 1 over the range
    return {"baseline": 100 * math.log2(density_ratio) / 2, "log": math.log(max(mass, 1e-6))}


def bootstrap_diff(a: list[float], b: list[float], iters: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of paired differences a-b with a 90% bootstrap interval."""
    if len(a) != len(b) or not a:
        raise ValueError("need paired, non-empty samples")
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(iters))
    return mean(diffs), means[int(0.05 * iters)], means[int(0.95 * iters)]
