"""Research lanes. Each lane fails soft: an outage costs context, never a forecast.

Lanes (bot makers report that winners used ~2 sources, non-winners ~1):
1. AskNews news search (free for tournament participants).
2. A short web-search brief through OpenRouter's web plugin (cheap model).
3. The resolution sources named in the question, fetched and cleaned by code
   (raw text, no LLM summary, so nothing is invented on the way).
4. Liquid Polymarket markets found by keyword, with prices and volume.

For backtests (`as_of` set) only lane 1 runs, restricted to articles published
before `as_of`; the other lanes would leak the outcome.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

import requests

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; forecasting-bot/1.0; +https://github.com)"
MAX_SOURCE_CHARS = 5000
MAX_SOURCES = 3


@dataclass
class ResearchBundle:
    sections: dict[str, str] = field(default_factory=dict)
    lane_status: dict[str, str] = field(default_factory=dict)  # lane -> ok/empty/error:<msg>/off

    def to_markdown(self) -> str:
        if not self.sections:
            return "No research could be gathered. Forecast from background knowledge and the question text."
        parts = []
        for title, body in self.sections.items():
            parts.append(f"## {title}\n{body.strip()}")
        return "\n\n".join(parts)


# ----------------------------------------------------------------------------- AskNews


async def asknews_lane(query: str, as_of: datetime | None = None) -> str:
    if as_of is None:
        from forecasting_tools import AskNewsSearcher

        return await AskNewsSearcher().get_formatted_news_async(query)

    # Backtest: only articles published before `as_of`.
    from asknews_sdk import AsyncAskNewsSDK

    end = int(as_of.timestamp())
    start = int((as_of - timedelta(days=120)).timestamp())
    async with AsyncAskNewsSDK(
        client_id=os.getenv("ASKNEWS_CLIENT_ID"),
        client_secret=os.getenv("ASKNEWS_SECRET"),
        api_key=os.getenv("ASKNEWS_API_KEY"),
        scopes={"news"},
    ) as ask:
        response = await ask.news.search_news(
            query=query,
            n_articles=12,
            return_type="dicts",
            historical=True,
            start_timestamp=start,
            end_timestamp=end,
        )
    articles = [a for a in (response.as_dicts or []) if a.pub_date.timestamp() <= end]
    if not articles:
        return ""
    articles.sort(key=lambda a: a.pub_date, reverse=True)
    lines = []
    for a in articles:
        lines.append(f"**{a.eng_title}** ({a.pub_date:%Y-%m-%d}, {a.source_id})\n{a.summary}")
    return "\n\n".join(lines)


# ----------------------------------------------------------------------------- web search


def openrouter_model_id(model: str) -> str:
    return model.removeprefix("openrouter/")


def web_search_lane_sync(question_text: str, criteria: str, today: str, model: str, max_results: int) -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    prompt = (
        "You are a research assistant for a forecaster. Search the web and report, with dates and "
        "source names, the most recent facts that bear on the question below: the current status, "
        "scheduled events before the deadline, official statements, and relevant numbers. "
        "Quote numbers exactly. Do not give a probability. Keep it under 400 words.\n\n"
        f"Today: {today}\nQuestion: {question_text}\nResolution criteria: {criteria[:1500]}"
    )
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        data=json.dumps(
            {
                "model": openrouter_model_id(model),
                "messages": [{"role": "user", "content": prompt}],
                "plugins": [{"id": "web", "max_results": max_results}],
                "max_tokens": 1500,
            }
        ),
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    message = data["choices"][0]["message"]
    text = message.get("content") or ""
    citations = []
    for ann in message.get("annotations") or []:
        url = (ann.get("url_citation") or {}).get("url")
        if url and url not in citations:
            citations.append(url)
    if citations:
        text += "\n\nSources: " + ", ".join(citations[:8])
    return text


# ----------------------------------------------------------------------------- resolution sources

_URL_RE = re.compile(r"https?://[^\s\)\]\"'<>]+")


def extract_source_urls(*texts: str | None) -> list[str]:
    urls: list[str] = []
    for text in texts:
        for raw in _URL_RE.findall(text or ""):
            url = raw.rstrip(".,;:")
            host = re.sub(r"^https?://", "", url).split("/")[0].lower()
            if "metaculus.com" in host:
                continue
            if url.lower().endswith((".pdf", ".zip", ".xlsx", ".xls", ".csv.gz", ".png", ".jpg")):
                continue
            if url not in urls:
                urls.append(url)
    return urls[:MAX_SOURCES]


class _TextExtractor(HTMLParser):
    _skip = {"script", "style", "noscript", "svg", "header", "footer", "nav", "form"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._skip:
            self.depth += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "td", "th"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._skip and self.depth > 0:
            self.depth -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self.depth == 0:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:  # malformed HTML: keep what was parsed
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return parser.title.strip(), text.strip()


def fetch_source_sync(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=25, stream=True)
    resp.raise_for_status()
    ctype = resp.headers.get("content-type", "")
    raw = resp.raw.read(2_000_000, decode_content=True)
    body = raw.decode(resp.encoding or "utf-8", errors="replace")
    if "html" in ctype or body.lstrip().lower().startswith(("<!doctype", "<html")):
        title, text = html_to_text(body)
    elif "json" in ctype or "text" in ctype or "csv" in ctype:
        title, text = "", body
    else:
        return ""
    text = text[:MAX_SOURCE_CHARS]
    head = f"Source: {url}" + (f" ({title})" if title else "")
    return f"{head}\n{text}"


# ----------------------------------------------------------------------------- markets

_STOP = set(
    "will the a an of in on at by to for be is are was were and or not than more less before after "
    "with from as this that which what who whom when where how does do did between during any its it "
    "least most higher lower over under above below reach exceed end".split()
)


def market_query(question_title: str, max_terms: int = 4) -> str:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.&'-]*", question_title)
    keep = [w for w in words if w.lower() not in _STOP and not re.fullmatch(r"(19|20)\d\d", w)]
    # Prefer proper nouns and numbers, keep original order.
    scored = sorted(range(len(keep)), key=lambda i: (not (keep[i][0].isupper() or keep[i][0].isdigit()), i))
    chosen = sorted(scored[:max_terms])
    return " ".join(keep[i] for i in chosen)


def parse_polymarket(payload: dict, min_volume: float = 50_000, limit: int = 5) -> list[str]:
    rows: list[str] = []
    for event in payload.get("events") or []:
        if event.get("closed"):
            continue
        for market in event.get("markets") or []:
            volume = float(market.get("volumeNum") or market.get("volume") or 0)
            if volume < min_volume:
                continue
            try:
                prices = json.loads(market.get("outcomePrices") or "[]")
                yes = float(prices[0])
            except (ValueError, IndexError, TypeError):
                continue
            rows.append(
                f"- Polymarket: \"{market.get('question') or event.get('title')}\" "
                f"Yes {yes:.0%} (volume ${volume:,.0f}; event ends {str(event.get('endDate') or '?')[:10]})"
            )
            if len(rows) >= limit:
                return rows
    return rows


def markets_lane_sync(question_title: str) -> str:
    query = market_query(question_title)
    if not query:
        return ""
    resp = requests.get(
        "https://gamma-api.polymarket.com/public-search",
        params={"q": query, "limit_per_type": 8, "events_status": "active"},
        headers={"User-Agent": USER_AGENT},
        timeout=20,
    )
    resp.raise_for_status()
    rows = parse_polymarket(resp.json())
    if not rows:
        return ""
    return (
        "Markets found by keyword search. They may use different resolution criteria, dates or "
        "thresholds than this question; use one only if it is about the same event, and adjust.\n"
        + "\n".join(rows)
    )


# ----------------------------------------------------------------------------- orchestration


async def _run_lane(bundle: ResearchBundle, lane: str, title: str, coro) -> None:
    try:
        result = await coro
        if result and result.strip():
            bundle.sections[title] = result
            bundle.lane_status[lane] = "ok"
        else:
            bundle.lane_status[lane] = "empty"
    except Exception as exc:  # noqa: BLE001 - every lane must fail soft
        msg = str(exc).replace("\n", " ")[:160]
        logger.warning("research lane %s failed: %s", lane, msg)
        bundle.lane_status[lane] = f"error: {type(exc).__name__}: {msg}"


async def gather_research(question, settings, as_of: datetime | None = None) -> ResearchBundle:
    bundle = ResearchBundle()
    today = (as_of or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    title = question.question_text
    criteria = f"{question.resolution_criteria or ''}\n{question.fine_print or ''}"
    jobs = []

    if settings.use_asknews and (os.getenv("ASKNEWS_CLIENT_ID") or os.getenv("ASKNEWS_API_KEY")):
        jobs.append(_run_lane(bundle, "asknews", "News (AskNews)", asknews_lane(title, as_of)))
    else:
        bundle.lane_status["asknews"] = "off"

    live = as_of is None
    if live and settings.use_web_search:
        jobs.append(
            _run_lane(
                bundle,
                "web",
                "Web search brief",
                asyncio.to_thread(
                    web_search_lane_sync, title, criteria, today, settings.utility_model, settings.web_search_results
                ),
            )
        )
    else:
        bundle.lane_status["web"] = "off"

    if live and settings.use_resolution_sources:
        urls = extract_source_urls(question.resolution_criteria, question.fine_print, question.background_info)
        for i, url in enumerate(urls):
            jobs.append(
                _run_lane(bundle, f"source{i + 1}", f"Resolution source {i + 1} (raw page text, truncated)",
                          asyncio.to_thread(fetch_source_sync, url))
            )
        if not urls:
            bundle.lane_status["sources"] = "none named"
    else:
        bundle.lane_status["sources"] = "off"

    if live and settings.use_markets:
        jobs.append(_run_lane(bundle, "markets", "Prediction markets", asyncio.to_thread(markets_lane_sync, title)))
    else:
        bundle.lane_status["markets"] = "off"

    await asyncio.gather(*jobs)
    # Stable section order for the prompt.
    order = ["News (AskNews)", "Web search brief", "Prediction markets"]
    ordered = {k: bundle.sections[k] for k in order if k in bundle.sections}
    ordered.update({k: v for k, v in bundle.sections.items() if k not in ordered})
    bundle.sections = ordered
    return bundle
