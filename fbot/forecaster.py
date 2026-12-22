"""The ensemble bot.

Flow for every question:
  research (4 lanes, once) -> each ensemble member forecasts (optionally one or
  more critic/revision rounds) -> deterministic parsing -> aggregation -> guards
  -> forecast + comment with every member's reasoning published to Metaculus.

The forecasting-tools framework handles the Metaculus API, conditional
questions, comments and posting. This class only supplies research, the member
forecasts and the aggregation.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from forecasting_tools import (
    ConditionalPrediction,
    ConditionalQuestion,
    PredictionAffirmed,
    PredictionTypes,
    BinaryPrediction,
    BinaryQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

from . import prompts
from .aggregation import aggregate_binary, aggregate_multiple_choice, mean_cdf, spread_summary
from .config import Settings, Tier
from .parsing import parse_binary, parse_date_percentiles, parse_multiple_choice, parse_percentiles
from .research import gather_research

logger = logging.getLogger(__name__)


@dataclass
class MemberResult:
    model: str
    value: Any
    text: str


def short_name(model: str) -> str:
    return model.split("/")[-1]


class EnsembleBot(ForecastBot):
    _max_concurrent_questions = 1

    def __init__(self, settings: Settings, tier: Tier, as_of: datetime | None = None, **kwargs: Any) -> None:
        self.settings = settings
        self.tier = tier
        self.as_of = as_of  # set only in backtests
        self.lane_status: dict[str, dict[str, str]] = {}
        self.research_text: dict[str, str] = {}
        self.research_override: dict[str, str] = {}  # backtests: archived research by question id
        self.member_values: dict[str, list[Any]] = {}
        llm_kwargs = dict(
            temperature=None,
            timeout=settings.llm_timeout_s,
            allowed_tries=2,
            max_tokens=settings.max_output_tokens,
        )
        self.member_llms = [GeneralLlm(model=m, **llm_kwargs) for m in tier.forecasters]
        self.critic_llm = GeneralLlm(model=tier.critic_model, **llm_kwargs) if tier.critic_model else None
        utility = GeneralLlm(model=settings.utility_model, temperature=0, timeout=120, allowed_tries=2)
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=settings.publish and as_of is None,
            skip_previously_forecasted_questions=as_of is None,
            enable_summarize_research=False,
            extra_metadata_in_explanation=False,  # never publish keys or config in comments
            llms={
                "default": self.member_llms[0],
                "summarizer": utility,
                "parser": utility,
                "researcher": "no_research",
            },
            **kwargs,
        )

    # ------------------------------------------------------------------ helpers
    def _today(self) -> datetime:
        return self.as_of or datetime.now(timezone.utc)

    @staticmethod
    def _key(question: MetaculusQuestion) -> str:
        return str(question.id_of_question or question.page_url or question.question_text[:60])

    async def run_research(self, question: MetaculusQuestion) -> str:
        key = self._key(question)
        if key in self.research_override:
            self.lane_status[key] = {"archive": "ok"}
            self.research_text[key] = self.research_override[key]
            return self.research_override[key]
        bundle = await gather_research(question, self.settings, as_of=self.as_of)
        self.lane_status[key] = bundle.lane_status
        self.research_text[key] = bundle.to_markdown()
        return self.research_text[key]

    async def forecast_offline(self, question: MetaculusQuestion):
        """Research + forecast without publishing (backtests, tests)."""
        notepad = await self._initialize_notepad(question)
        async with self._note_pad_lock:
            self._note_pads.append(notepad)
        try:
            research = await self.run_research(question)
            return await self._make_prediction(question, research)
        finally:
            await self._remove_notepad(question)

    async def _member_answer(self, llm: GeneralLlm, prompt: str, question, research: str, parse) -> MemberResult:
        """One member: first answer, then critic rounds. Returns parsed value."""
        text = await llm.invoke(prompt)
        value = await parse(text)
        history = [f"**First answer**\n\n{text}"]
        for round_no in range(self.tier.critic_rounds):
            if self.critic_llm is None:
                break
            critique = await self.critic_llm.invoke(prompts.critic_prompt(question, research, self._today(), text))
            revised = await llm.invoke(prompt + "\n\nYOUR FIRST ANSWER\n" + text + prompts.revision_suffix(critique))
            revised_value = await parse(revised)
            history.append(f"**Critic (round {round_no + 1})**\n\n{critique}\n\n**Revised answer**\n\n{revised}")
            text, value = revised, revised_value
        return MemberResult(model=llm.model, value=value, text="\n\n".join(history))

    async def _run_members(self, question, research: str, prompt: str, parse) -> list[MemberResult]:
        tasks = [self._member_answer(llm, prompt, question, research, parse) for llm in self.member_llms]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        good: list[MemberResult] = []
        for llm, res in zip(self.member_llms, results):
            if isinstance(res, BaseException):
                logger.warning("member %s failed on %s: %s", llm.model, question.page_url, res)
            else:
                good.append(res)
        if not good:
            raise RuntimeError(f"all ensemble members failed: {[str(r)[:200] for r in results]}")
        return good

    @staticmethod
    def _reasoning(header: str, members: list[MemberResult], fmt) -> str:
        parts = [header]
        for i, m in enumerate(members, 1):
            parts.append(f"## Forecaster {i} ({short_name(m.model)}): {fmt(m.value)}\n\n{m.text}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ binary
    async def _parse_binary(self, text: str) -> float:
        value = parse_binary(text)
        if value is None:
            pred: BinaryPrediction = await structure_output(
                text, BinaryPrediction, model=self.get_llm("parser", "llm"),
                additional_instructions="Take the final probability stated at the end of the text.",
            )
            value = pred.prediction_in_decimal
        return float(value)

    async def _run_forecast_on_binary(self, question: BinaryQuestion, research: str) -> ReasonedPrediction[float]:
        prompt = prompts.binary_prompt(question, research, self._today())
        members = await self._run_members(question, research, prompt, self._parse_binary)
        probs = [m.value for m in members]
        final = aggregate_binary(
            probs, self.settings.binary_floor, self.settings.binary_ceiling, self.settings.disagreement_shrink
        )
        self.member_values[self._key(question)] = probs
        header = f"# Ensemble forecast: {final:.1%}\nMean of {len(probs)} forecasters ({spread_summary(probs)}), clamped to {self.settings.binary_floor:.0%}-{self.settings.binary_ceiling:.0%}."
        return ReasonedPrediction(prediction_value=final, reasoning=self._reasoning(header, members, lambda v: f"{v:.1%}"))

    # ------------------------------------------------------------------ multiple choice
    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        options = list(question.options)

        async def parse(text: str) -> dict[str, float]:
            dist = parse_multiple_choice(text, options)
            if dist is None:
                parsed: PredictedOptionList = await structure_output(
                    text, PredictedOptionList, model=self.get_llm("parser", "llm"),
                    additional_instructions=f"Use exactly these option names: {options}. Take the final probabilities at the end of the text; include options with 0%.",
                )
                dist = {o.option_name: o.probability for o in parsed.predicted_options}
                if set(dist) != set(options):
                    raise ValueError(f"parsed options {list(dist)} != {options}")
                total = sum(dist.values())
                dist = {k: v / total for k, v in dist.items()}
            return dist

        prompt = prompts.multiple_choice_prompt(question, research, self._today())
        members = await self._run_members(question, research, prompt, parse)
        final = aggregate_multiple_choice([m.value for m in members], options, self.settings.mc_floor)
        self.member_values[self._key(question)] = [m.value for m in members]
        fmt = lambda d: ", ".join(f"{k} {v:.0%}" for k, v in d.items())  # noqa: E731
        header = f"# Ensemble forecast\n{fmt(final)}\n\nMean of {len(members)} forecasters, every option at least {self.settings.mc_floor:.0%}."
        prediction = PredictedOptionList(
            predicted_options=[PredictedOption(option_name=k, probability=v) for k, v in final.items()]
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=self._reasoning(header, members, fmt))

    # ------------------------------------------------------------------ numeric / date
    async def _distribution_from_members(self, question, members: list[MemberResult]) -> NumericDistribution:
        dists = []
        for m in members:
            pts = [Percentile(percentile=p / 100, value=v) for p, v in m.value.items()]
            dists.append(NumericDistribution.from_question(pts, question))
        cdfs = [d.get_cdf() for d in dists]
        xs = [pt.value for pt in cdfs[0]]
        averaged = mean_cdf([[pt.percentile for pt in c] for c in cdfs])
        combined = [Percentile(value=x, percentile=min(1.0, max(0.0, p))) for x, p in zip(xs, averaged)]
        return NumericDistribution.from_question(combined, question)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        async def parse(text: str) -> dict[int, float]:
            pts = parse_percentiles(text)
            if pts is None:
                parsed: list[Percentile] = await structure_output(
                    text, list[Percentile], model=self.get_llm("parser", "llm"),
                    additional_instructions=clean_indents(f"""
                        Take the final percentile list at the end of the text. Give values in the question's units: {question.unit_of_measure}.
                        Percentile 10 becomes percentile 0.1. Convert words like 'million' into plain numbers in those units."""),
                )
                pts = {round(p.percentile * 100): p.value for p in parsed}
                vals = [pts[k] for k in sorted(pts)]
                if len(pts) < 4 or any(b <= a for a, b in zip(vals, vals[1:])):
                    raise ValueError(f"bad percentile list {pts}")
            return pts

        prompt = prompts.numeric_prompt(question, research, self._today())
        members = await self._run_members(question, research, prompt, parse)
        final = await self._distribution_from_members(question, members)
        self.member_values[self._key(question)] = [m.value for m in members]
        fmt = lambda d: f"median {d.get(50, '?')}, 10-90%: {d.get(10, d.get(5, '?'))} to {d.get(90, d.get(95, '?'))}"  # noqa: E731
        header = f"# Ensemble forecast\nMixture (pointwise mean of CDFs) of {len(members)} forecasters."
        return ReasonedPrediction(prediction_value=final, reasoning=self._reasoning(header, members, fmt))

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        async def parse(text: str) -> dict[int, float]:
            pts = parse_date_percentiles(text)
            if pts is None:
                parsed: list[DatePercentile] = await structure_output(
                    text, list[DatePercentile], model=self.get_llm("parser", "llm"),
                    additional_instructions="Take the final percentile list at the end of the text. Percentile 10 becomes 0.1. Assume midnight UTC.",
                )
                pts = {round(p.percentile * 100): p.value.timestamp() for p in parsed}
                vals = [pts[k] for k in sorted(pts)]
                if len(pts) < 4 or any(b <= a for a, b in zip(vals, vals[1:])):
                    raise ValueError(f"bad date percentile list {pts}")
            return pts

        prompt = prompts.date_prompt(question, research, self._today())
        members = await self._run_members(question, research, prompt, parse)
        final = await self._distribution_from_members(question, members)
        self.member_values[self._key(question)] = [m.value for m in members]

        def fmt(d: dict[int, float]) -> str:
            med = d.get(50)
            return "median " + (datetime.fromtimestamp(med, timezone.utc).strftime("%Y-%m-%d") if med else "?")

        header = f"# Ensemble forecast\nMixture (pointwise mean of CDFs) of {len(members)} forecasters."
        return ReasonedPrediction(prediction_value=final, reasoning=self._reasoning(header, members, fmt))

    # ------------------------------------------------------------------ conditional (from the official template)

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

