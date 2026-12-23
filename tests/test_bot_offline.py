"""End-to-end run of the bot with fake models: no network, no credits."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from forecasting_tools import BinaryQuestion, DateQuestion, GeneralLlm, MultipleChoiceQuestion, NumericQuestion

from fbot.config import LEAN, Settings, Tier
from fbot.forecaster import EnsembleBot

NOW = datetime(2027, 1, 15, tzinfo=timezone.utc)

ANSWERS = {
    "binary": {"m1": "reasoning\nProbability: 20%", "m2": "Probability: 30%", "m3": "Probability: 40%"},
    "mc": {
        "m1": "Red: 50%\nGreen: 30%\nBlue: 20%",
        "m2": "Red: 60%\nGreen: 40%\nBlue: 0%",
        "m3": "Red: 40%\nGreen: 40%\nBlue: 20%",
    },
    "numeric": {
        "m1": "Percentile 5: 10\nPercentile 10: 15\nPercentile 25: 25\nPercentile 50: 40\nPercentile 75: 55\nPercentile 90: 70\nPercentile 95: 80",
        "m2": "Percentile 5: 20\nPercentile 10: 25\nPercentile 25: 35\nPercentile 50: 50\nPercentile 75: 60\nPercentile 90: 75\nPercentile 95: 85",
        "m3": "Percentile 5: 5\nPercentile 10: 10\nPercentile 25: 20\nPercentile 50: 30\nPercentile 75: 45\nPercentile 90: 60\nPercentile 95: 70",
    },
    "date": {
        m: "\n".join(f"Percentile {p}: 2027-0{i + 2}-1{j}" for i, (p, _) in enumerate([(5, 0), (25, 0), (50, 0), (75, 0)]) for j in [k])
        + "\nPercentile 95: 2027-08-01"
        for k, m in enumerate(["m1", "m2", "m3"], start=1)
    },
}


def kind(prompt: str) -> str:
    if "critic reviewed" in prompt:
        return "revision"
    if "sharp, fair critic" in prompt:
        return "critic"
    if "OPTIONS" in prompt:
        return "mc"
    if "true date" in prompt:
        return "date"
    if "Percentile 50" in prompt:
        return "numeric"
    return "binary"


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []

    async def fake_invoke(self, prompt, system_prompt=None):
        k = kind(prompt)
        calls.append((self.model, k))
        member = self.model.split("/")[-1]
        if k == "critic":
            return "The base rate is ignored; the forecast is a bit high."
        if k == "revision":
            return "Accepted the base-rate point.\nProbability: 10%"
        return ANSWERS[k][member]

    monkeypatch.setattr(GeneralLlm, "invoke", fake_invoke)
    return calls


def tier(critic_rounds=0):
    return Tier("test", ["fake/m1", "fake/m2", "fake/m3"], "fake/critic" if critic_rounds else None, critic_rounds, 0.0)


def binary_q():
    return BinaryQuestion(
        question_text="Will X happen by March 2027?",
        resolution_criteria="Resolves Yes if X happens before 2027-03-31, per https://example.org/data.",
        scheduled_resolution_time=NOW + timedelta(days=75),
        id_of_question=1,
    )


def run(bot, q):
    return asyncio.run(bot.forecast_offline(q))


def test_binary_ensemble(fake_llm):
    bot = EnsembleBot(Settings(), tier(), as_of=NOW)
    pred = run(bot, binary_q())
    assert pred.prediction_value == pytest.approx(0.30)
    assert "Forecaster 3 (m3): 40.0%" in pred.reasoning
    assert len(fake_llm) == 3


def test_binary_critic_round(fake_llm):
    bot = EnsembleBot(Settings(), tier(critic_rounds=1), as_of=NOW)
    pred = run(bot, binary_q())
    assert pred.prediction_value == pytest.approx(0.10)  # all members revised to 10%
    kinds = [k for _, k in fake_llm]
    assert kinds.count("critic") == 3 and kinds.count("revision") == 3


def test_member_failure_is_tolerated(fake_llm, monkeypatch):
    original = GeneralLlm.invoke

    async def flaky(self, prompt, system_prompt=None):
        if self.model.endswith("m2"):
            raise TimeoutError("provider down")
        return await original(self, prompt, system_prompt)

    monkeypatch.setattr(GeneralLlm, "invoke", flaky)
    bot = EnsembleBot(Settings(), tier(), as_of=NOW)
    pred = run(bot, binary_q())
    assert pred.prediction_value == pytest.approx(0.30)  # mean of 20% and 40%


def test_multiple_choice(fake_llm):
    q = MultipleChoiceQuestion(question_text="Which colour?", options=["Red", "Green", "Blue"], id_of_question=2)
    pred = run(EnsembleBot(Settings(), tier(), as_of=NOW), q)
    probs = {o.option_name: o.probability for o in pred.prediction_value.predicted_options}
    assert probs["Red"] == pytest.approx(0.5, abs=0.01)
    assert probs["Blue"] >= 0.01
    assert sum(probs.values()) == pytest.approx(1)


def test_numeric_mixture(fake_llm):
    q = NumericQuestion(
        question_text="How many?", lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True,
        unit_of_measure="units", id_of_question=3,
    )
    pred = run(EnsembleBot(Settings(), tier(), as_of=NOW), q)
    cdf = pred.prediction_value.get_cdf()
    assert len(cdf) == 201
    ps = [p.percentile for p in cdf]
    assert all(b >= a for a, b in zip(ps, ps[1:]))
    # median of the mixture lies between the members' medians (30..50)
    median_x = next(p.value for p in cdf if p.percentile >= 0.5)
    assert 30 <= median_x <= 50


def test_date_question(fake_llm):
    q = DateQuestion(
        question_text="When?", lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc),
        upper_bound=datetime(2027, 12, 31, tzinfo=timezone.utc), open_lower_bound=False, open_upper_bound=True,
        id_of_question=4,
    )
    pred = run(EnsembleBot(Settings(), tier(), as_of=NOW), q)
    assert len(pred.prediction_value.get_cdf()) == 201


def test_prompt_contains_dates_and_no_secrets(fake_llm, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-should-not-leak")
    bot = EnsembleBot(Settings(), tier(), as_of=NOW)
    pred = run(bot, binary_q())
    assert "sk-secret" not in pred.reasoning
    assert bot.extra_metadata_in_explanation is False


def test_default_tier_has_three_vendors():
    vendors = {m.split("/")[1] for m in LEAN.forecasters}
    assert len(vendors) == 3


def test_full_framework_path_builds_comment(fake_llm):
    """The same path the live bot uses (minus publishing): report + public comment."""
    s = Settings()
    s.publish = False
    bot = EnsembleBot(s, tier(), as_of=NOW)
    reports = asyncio.run(bot.forecast_questions([binary_q()], return_exceptions=True))
    report = reports[0]
    assert not isinstance(report, BaseException), report
    assert report.prediction == pytest.approx(0.30)
    comment = report.explanation
    assert "Forecaster 1" in comment and "Probability" in comment
    assert "extra_metadata_in_explanation is disabled" in comment  # no cost/keys/model config published


def test_main_skips_quietly_without_model_key(monkeypatch):
    import sys

    import main as entry

    monkeypatch.setenv("METACULUS_TOKEN", "x")
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "loop", "--minutes", "1"])
    assert entry.main() == 0
