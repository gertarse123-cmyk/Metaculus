
import pytest

from fbot.aggregation import aggregate_binary, aggregate_multiple_choice, apply_floor, mean_cdf
from fbot.budget import choose_tier
from fbot.config import Settings
from fbot.scoring import binary_scores, bootstrap_diff, continuous_scores, mc_scores
from datetime import date


def test_binary_mean_and_clamp():
    assert aggregate_binary([0.2, 0.3, 0.4]) == pytest.approx(0.3)
    assert aggregate_binary([0.001, 0.0, 0.005]) == 0.02
    assert aggregate_binary([0.999, 1.0]) == 0.98


def test_binary_within_member_range():
    probs = [0.1, 0.15, 0.7]
    p = aggregate_binary(probs)
    assert min(probs) <= p <= max(probs)


def test_disagreement_shrink():
    assert aggregate_binary([0.2, 0.9], disagreement_shrink=0.8) == pytest.approx(0.5 + (0.55 - 0.5) * 0.8)
    assert aggregate_binary([0.6, 0.9], disagreement_shrink=0.8) == pytest.approx(0.75)


def test_mc_floor_sums_to_one():
    d = apply_floor({"a": 0.97, "b": 0.03, "c": 0.0}, 0.01)
    assert abs(sum(d.values()) - 1) < 1e-12
    assert min(d.values()) >= 0.01 - 1e-12
    agg = aggregate_multiple_choice([{"a": 0.5, "b": 0.5, "c": 0.0}, {"a": 0.7, "b": 0.3, "c": 0.0}], ["a", "b", "c"])
    assert agg["c"] == pytest.approx(0.01)
    assert abs(sum(agg.values()) - 1) < 1e-12


def test_mean_cdf():
    assert mean_cdf([[0, 0.5, 1], [0, 0.1, 1]]) == [0, 0.3, 1]


def test_scores():
    assert binary_scores(0.5, True)["baseline"] == pytest.approx(0)
    assert binary_scores(0.9, True)["baseline"] > 0 > binary_scores(0.9, False)["baseline"]
    assert mc_scores({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}, "a")["baseline"] == pytest.approx(0)
    uniform = [i / 200 for i in range(201)]
    assert continuous_scores(uniform, 100.5)["baseline"] == pytest.approx(0, abs=1e-9)


def test_bootstrap():
    d, lo, hi = bootstrap_diff([1, 2, 3, 4, 5], [0, 1, 2, 3, 4])
    assert d == pytest.approx(1) and lo == pytest.approx(1) and hi == pytest.approx(1)


def test_choose_tier():
    s = Settings()
    s.tier = "auto"
    s.season_end = "2027-05-01"
    s.questions_per_day = 7
    today = date(2027, 1, 10)  # 111 days -> 777 questions
    assert choose_tier(s, None, today).name == "lean"
    assert choose_tier(s, 50.0, today).name == "lean"
    assert choose_tier(s, 1000.0, today).name == "standard"
    s.tier = "standard"
    assert choose_tier(s, 1.0, today).name == "standard"
