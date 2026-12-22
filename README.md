# Metaculus ensemble forecasting bot

An automated forecaster for the [Metaculus FutureEval bot tournaments](https://www.metaculus.com/futureeval/participate/)
(seasonal tournament + MiniBench). Built on the official
[metac-bot-template](https://github.com/Metaculus/metac-bot-template) and its
`forecasting-tools` framework, which handle the Metaculus API, question types,
posting and comments. It runs unattended on GitHub Actions at no cost for public repositories.

## What it does for each new question

1. **Research, four lanes, each failing soft** (an outage costs context, never a forecast):
   AskNews news search; a short web-search brief through OpenRouter's web plugin
   (cheap model); the resolution sources named in the question, fetched and cleaned
   by code (raw text, nothing summarised away or invented); liquid Polymarket
   markets matched by keyword, with prices and volume.
2. **Ensemble of models from different vendors** each writes a forecast with the
   same method: exact resolution window -> base rate -> status quo -> evidence ->
   calibrated number.
3. **Optional critic rounds** (the Summer 2026 winner used a forecaster/critic
   debate): a critic model looks for the errors that would move the number most and
   each forecaster revises.
4. **Deterministic parsing** with regular expressions; an LLM parser is only the fallback.
5. **Aggregation**: mean of members for binary and multiple choice; pointwise mean
   of CDFs (a mixture) for numeric and date questions. Binary clamped to 2-98%,
   every multiple-choice option at least 1%.
6. **Publishing** the forecast and a comment with each member's full reasoning
   (comments are required for prizes). No cost, keys or config are ever put in comments.
7. **Logging** member forecasts, cost (read from the OpenRouter key before/after),
   and which research lanes worked to `logs/forecasts.jsonl`; the research text is
   archived per question for leak-free backtests. Logs live on the `bot-logs` branch.

## Why these choices (public post-mortems of 2025-2026 bot makers)

- Winners used about two research sources, non-winners one; primary sources beat summaries.
- Plain averaging beat median, trimmed mean, judge models and extremizers; several
  model families beat many samples of one model; clamping limits confident misses.
- Coverage decides a lot: a skipped question scores 0. GitHub cron fires late, so the
  workflow polls inside one ~110-minute job every 2 hours.
- The worst losses came from bugs, so parsing and aggregation are covered by offline tests.
- Bigger pipelines mostly added cost. This bot stays small on purpose.

## Budget

Models are chosen in tiers (`fbot/config.py`). `TIER=auto` picks the best tier that the
remaining OpenRouter credits can pay for until `SEASON_END`. Below `MIN_CREDITS_USD` the
bot stops and the workflow fails, which e-mails the repository owner. Tier costs in
`config.py` are estimates; replace them with real `cost_usd` values from the logs.

## Commands

```bash
uv sync
uv run pytest -q                                      # offline tests, no keys needed
uv run python check_models.py                         # current model ids and prices
uv run python main.py --mode test_questions --dry-run # forecast test questions, publish nothing
uv run python main.py --mode tournament               # one pass: season + MiniBench
uv run python main.py --mode loop --minutes 110       # what GitHub Actions runs
uv run python backtest.py --help                      # leak-free backtest on resolved questions
```

## Backtest

`backtest.py` replays resolved questions as of their open time: AskNews is restricted
to articles published before that moment, other lanes are off, and archived research
from the live bot is reused when available. Questions should open after the models'
training cutoff (`--min-open-date`). `report` prints mean scores, a calibration table
and paired differences between variants with bootstrap intervals. Compare `blind`
(no research) with `lean` to measure what research adds.

## Workflows

| Workflow | When | What |
|---|---|---|
| Forecast | every 2 h | polls the season + MiniBench and forecasts new questions |
| Test bot | manual | tests + forecasts 3 questions from bot-testing-area, publishes nothing |
| Backtest | manual | fetches resolved questions, runs variants, uploads the report |
| Check models | manual | lists current model ids and prices |
| Tests | on push | offline test suite |

Secrets: `METACULUS_TOKEN`, `OPENROUTER_API_KEY`, `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET`.
Variables (optional): `TOURNAMENT_ID`, `SEASON_END`, `TIER`, `FORECASTERS`,
`CRITIC_MODEL`, `CRITIC_ROUNDS`, `UTILITY_MODEL`, `FORECAST_MINIBENCH`, `MIN_CREDITS_USD`.

## License

The code written for this bot is MIT-licensed (see LICENSE). `bot_helpers.py` and the
conditional-question methods in `fbot/forecaster.py` come from Metaculus' public
metac-bot-template, which Metaculus publishes for participants to build on.
