"""Prompts. Each rule here answers a failure that bot makers reported in public
post-mortems (2025-2026), noted in brackets so the reason stays visible."""

from __future__ import annotations

from datetime import datetime


def _days_left(question, today: datetime) -> str:
    end = question.scheduled_resolution_time or question.close_time
    if end is None:
        return "unknown"
    days = (end - today).total_seconds() / 86400
    return f"{days:.1f} days (scheduled resolution {end:%Y-%m-%d %H:%M} UTC)"


CONDITIONAL_NOTE = """
NOTE: This is a conditional question. Forecast only the CHILD question, given the stated resolution of the parent question. Never re-forecast the parent.
"""


def question_block(question, research: str, today: datetime) -> str:
    cond = CONDITIONAL_NOTE if getattr(question, "conditional_type", None) in ("yes", "no") else ""
    return f"""{cond}QUESTION
{question.question_text}

BACKGROUND
{question.background_info or "(none)"}

RESOLUTION CRITERIA
{question.resolution_criteria or "(none)"}

FINE PRINT
{question.fine_print or "(none)"}

Today is {today:%Y-%m-%d} (UTC). Time left until resolution: {_days_left(question, today)}.

RESEARCH (gathered automatically; may be incomplete, outdated or partly irrelevant)
{research}
"""


# Shared method. [b] = bot-maker report it addresses.
METHOD = """How to work:
1. Restate precisely what must happen, by which date, for the question to resolve each way. Note the exact window: things that happened before it, announcements, or partial steps do not count unless the criteria say so. [precursors counted as completion]
2. Outside view first: name a reference class and its base rate before using the news. Ask how often things like this happen within a window of this length. [double-counting headlines; directional bias]
3. Status quo: what happens if nothing changes? Most questions resolve toward the status quo, especially with little time left.
4. Inside view: list the specific evidence that moves you from the base rate, and how much. Prefer primary sources and official data over commentary. If a prediction market is about exactly the same event, treat its price as strong evidence; if its terms differ, adjust for the difference. [primary sources beat summaries]
5. Check yourself: would you be surprised either way? Avoid both hedging at the middle and false certainty."""


def binary_prompt(question, research: str, today: datetime) -> str:
    return f"""You are an expert forecaster competing in a forecasting tournament scored by log score. Calibration matters more than boldness.

{question_block(question, research, today)}
{METHOD}

Write your reasoning concisely (under 500 words). The last line must be exactly:
Probability: ZZ%
where ZZ is a number between 1 and 99."""


def multiple_choice_prompt(question, research: str, today: datetime) -> str:
    options = "\n".join(f"- {o}" for o in question.options)
    lines = "\n".join(f"{o}: XX%" for o in question.options)
    return f"""You are an expert forecaster competing in a forecasting tournament scored by log score. Calibration matters more than boldness.

{question_block(question, research, today)}
OPTIONS
{options}

{METHOD}
6. Leave some probability on every option that is still possible; a 0% on an option that happens is a disaster under log score.

Write your reasoning concisely (under 500 words). End with exactly one line per option, using the option names verbatim, summing to 100%:
{lines}"""


def _bounds_text(question) -> str:
    unit = getattr(question, "unit_of_measure", None) or ""
    lo = question.nominal_lower_bound if getattr(question, "nominal_lower_bound", None) is not None else question.lower_bound
    hi = question.nominal_upper_bound if getattr(question, "nominal_upper_bound", None) is not None else question.upper_bound
    lo_txt = ("The question creator thinks values below {v} are unlikely but possible."
              if question.open_lower_bound else "The value cannot be below {v}.").format(v=f"{lo} {unit}".strip())
    hi_txt = ("The question creator thinks values above {v} are unlikely but possible."
              if question.open_upper_bound else "The value cannot be above {v}.").format(v=f"{hi} {unit}".strip())
    return f"{lo_txt} {hi_txt}"


NUMERIC_METHOD_EXTRA = """6. Anchor on data: the latest value, its recent trend and its normal volatility over a window as long as the time left. Build the median from that anchor, then set the spread from how much such values usually move. [median accuracy is the hard part; distributions too narrow lost the most]
7. Do not make the spread artificially wide either; wide-for-safety forecasts also lose points. Make the 10th and 90th percentiles genuinely 10% / 90% likely."""


def numeric_prompt(question, research: str, today: datetime) -> str:
    unit = question.unit_of_measure or "(not stated; infer from the question)"
    return f"""You are an expert forecaster competing in a forecasting tournament scored by log score on the probability density at the true value.

{question_block(question, research, today)}
UNITS: {unit}
BOUNDS: {_bounds_text(question)}

{METHOD}
{NUMERIC_METHOD_EXTRA}

Write your reasoning concisely (under 500 words). Then give the final answer as plain numbers in the stated units (no words like "million", no scientific notation, no ranges), strictly increasing:
Percentile 5: X
Percentile 10: X
Percentile 25: X
Percentile 50: X
Percentile 75: X
Percentile 90: X
Percentile 95: X"""


def date_prompt(question, research: str, today: datetime) -> str:
    lo = question.lower_bound.date().isoformat()
    hi = question.upper_bound.date().isoformat()
    return f"""You are an expert forecaster competing in a forecasting tournament scored by log score on the probability density at the true date.

{question_block(question, research, today)}
RANGE: between {lo} and {hi}{" (earlier dates possible)" if question.open_lower_bound else ""}{" (later dates possible)" if question.open_upper_bound else ""}.

{METHOD}
{NUMERIC_METHOD_EXTRA}

Write your reasoning concisely (under 500 words). Then give the final answer as dates in YYYY-MM-DD format, strictly increasing:
Percentile 5: YYYY-MM-DD
Percentile 10: YYYY-MM-DD
Percentile 25: YYYY-MM-DD
Percentile 50: YYYY-MM-DD
Percentile 75: YYYY-MM-DD
Percentile 90: YYYY-MM-DD
Percentile 95: YYYY-MM-DD"""


def critic_prompt(question, research: str, today: datetime, forecast_text: str) -> str:
    return f"""You are a sharp, fair critic reviewing another forecaster's work before it is submitted to a tournament scored by log score.

{question_block(question, research, today)}
THE FORECASTER'S REASONING AND ANSWER
{forecast_text}

Find the errors that would change the number most. Check in this order:
1. Misread resolution criteria, window or units.
2. Facts in the research that the forecaster ignored or got wrong; claims not supported by the research.
3. Base rate: missing, wrong reference class, or not used.
4. Overconfidence (too close to 0/100% or too narrow) or underconfidence (hedging near the middle without reason).
If the forecast is sound, say so briefly; do not invent problems. Do not give your own final number. Under 300 words."""


def revision_suffix(critique: str) -> str:
    return f"""

A critic reviewed your first answer:
---
{critique}
---
Consider the critique on its merits. Accept points that are correct, reject points that are wrong, and say which and why in a few sentences. Then give your final answer in exactly the same format as required above (the format lines must come last)."""
