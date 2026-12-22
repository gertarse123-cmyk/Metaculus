import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("METACULUS_TOKEN", "test-token")
# Research lanes off in tests: no network.
for name in ("USE_ASKNEWS", "USE_WEB_SEARCH", "USE_RESOLUTION_SOURCES", "USE_MARKETS"):
    os.environ[name] = "false"
os.environ.pop("ASKNEWS_CLIENT_ID", None)
os.environ.pop("OPENROUTER_API_KEY", None)
