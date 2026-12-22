"""Print current OpenRouter models from the vendors the bot uses, with prices.

Free: OpenRouter's model list needs no key. Run it at the start of each season
(or via the "Check models" workflow) and set FORECASTERS / CRITIC_MODEL /
UTILITY_MODEL repository variables to ids that exist today.
"""

import re
import sys

import requests

PATTERN = re.compile(r"^(openai/gpt-|anthropic/claude-|google/gemini-|x-ai/grok-|deepseek/)")


def main() -> int:
    data = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    rows = []
    for m in data:
        if not PATTERN.match(m["id"]):
            continue
        p = m.get("pricing", {})
        try:
            prompt = float(p.get("prompt", 0)) * 1e6
            completion = float(p.get("completion", 0)) * 1e6
        except (TypeError, ValueError):
            continue
        rows.append((m["id"].split("/")[0], -int(m.get("created") or 0), m["id"], prompt, completion, m.get("context_length")))
    rows.sort()
    print(f"{'model id (prefix with openrouter/)':55} {'$/M in':>8} {'$/M out':>8} {'context':>9}")
    for _, _, mid, pin, pout, ctx in rows:
        print(f"{mid:55} {pin:8.2f} {pout:8.2f} {ctx or 0:>9}")
    print("\nRough cost of one forecast call: ~15k input + ~4k output tokens.")
    print("cost_usd = 0.015 * $in + 0.004 * $out. A question = members x (1 + 2 x critic_rounds) calls.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
