"""Deterministic parsing of model answers.

Regex first (no extra cost, no extra failure point). The bot falls back to an LLM
parser only when these functions return None.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

_NUM = r"[-+]?\d[\d,_]*(?:\.\d+)?|[-+]?\.\d+"


def _to_float(text: str) -> float:
    return float(text.replace(",", "").replace("_", "").replace(" ", ""))


def parse_binary(text: str) -> float | None:
    """Return the LAST 'Probability: XX%' in the text as a fraction 0..1."""
    if not text:
        return None
    matches = re.findall(
        r"probability[ \t]*[:=][ \t]*\**[ \t]*(" + _NUM + r")[ \t]*(%?)", text, flags=re.IGNORECASE
    )
    if not matches:
        return None
    value_text, percent = matches[-1]
    value = _to_float(value_text)
    if percent or value > 1:
        value = value / 100.0
    if not 0.0 <= value <= 1.0:
        return None
    return value


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def parse_multiple_choice(text: str, options: list[str]) -> dict[str, float] | None:
    """Parse 'Option: XX%' lines from the final block. Renormalises to sum 1.

    Uses the last occurrence of each option so that drafts earlier in the text are
    ignored. Returns None unless every option is found.
    """
    if not text:
        return None
    found: dict[str, float] = {}
    lines = text.splitlines()
    norm_options = {opt: _norm(opt) for opt in options}
    for line in lines:
        cleaned = line.strip().strip("*-• ").replace("**", "")
        m = re.match(r"^(.*?)[:=]\s*(" + _NUM + r")\s*(%?)\s*$", cleaned)
        if not m:
            continue
        label = _norm(re.sub(r"^option\s*[a-z0-9]?\s*[:.)-]?\s*", "", m.group(1), flags=re.I)) or _norm(m.group(1))
        label_full = _norm(m.group(1))
        for opt, norm in norm_options.items():
            if label == norm or label_full == norm or label_full.endswith(" " + norm) and len(norm) > 2:
                value = _to_float(m.group(2))
                if m.group(3) or value > 1:
                    value /= 100.0
                found[opt] = value
                break
    if set(found) != set(options):
        return None
    total = sum(found.values())
    if total <= 0 or any(v < 0 for v in found.values()):
        return None
    # A model that writes 30/30/30 means roughly that; renormalise.
    if not 0.8 <= total <= 1.2:
        return None
    return {k: v / total for k, v in found.items()}


_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12}


def parse_percentiles(text: str, allow_scale_words: bool = False) -> dict[int, float] | None:
    """Parse 'Percentile 10: 123' lines. Returns {10: 123.0, ...} or None.

    Uses the last occurrence of each percentile. Requires at least 4 strictly
    increasing values. Scale words (k, million...) are only applied when the
    caller says the question's unit does not already include them.
    """
    if not text:
        return None
    result: dict[int, float] = {}
    pattern = re.compile(
        r"percentile[ \t]*(\d{1,2})[ \t]*[:=][ \t]*\**[ \t]*\$?[ \t]*(" + _NUM + r")[ \t]*([a-zA-Z]+)?",
        flags=re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        pct = int(m.group(1))
        if not 0 < pct < 100:
            continue
        value = _to_float(m.group(2))
        word = (m.group(3) or "").lower()
        if word in _SCALE:
            if not allow_scale_words:
                return None  # ambiguous units: let the LLM parser decide
            value *= _SCALE[word]
        result[pct] = value
    if len(result) < 4:
        return None
    ordered = [result[p] for p in sorted(result)]
    if any(b <= a for a, b in zip(ordered, ordered[1:])):
        return None
    return dict(sorted(result.items()))


def parse_date_percentiles(text: str) -> dict[int, float] | None:
    """Parse 'Percentile 10: 2027-03-01' lines into unix timestamps."""
    if not text:
        return None
    result: dict[int, float] = {}
    pattern = re.compile(
        r"percentile\s*(\d{1,2})\s*[:=]\s*\**\s*(\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?)",
        flags=re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        pct = int(m.group(1))
        raw = m.group(2).replace(" ", "T").rstrip("Z")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        result[pct] = dt.timestamp()
    if len(result) < 4:
        return None
    ordered = [result[p] for p in sorted(result)]
    if any(b <= a for a, b in zip(ordered, ordered[1:])):
        return None
    return dict(sorted(result.items()))
