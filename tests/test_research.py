import json

from fbot.research import extract_source_urls, html_to_text, market_query, parse_polymarket


def test_extract_source_urls_skips_metaculus_and_files():
    text = "Per https://www.bls.gov/cpi/data.htm. See https://www.metaculus.com/questions/1/ and https://x.org/a.pdf, also (https://fred.stlouisfed.org/series/UNRATE)."
    assert extract_source_urls(text) == ["https://www.bls.gov/cpi/data.htm", "https://fred.stlouisfed.org/series/UNRATE"]


def test_html_to_text_drops_scripts_and_keeps_title():
    html = "<html><head><title>CPI</title><script>var x=1</script></head><body><nav>menu</nav><p>CPI rose 0.3%</p></body></html>"
    title, text = html_to_text(html)
    assert title == "CPI"
    assert "CPI rose 0.3%" in text and "var x" not in text and "menu" not in text


def test_market_query_keeps_key_terms():
    q = market_query("Will the Federal Reserve cut rates at its March 2027 meeting?")
    assert "Federal" in q and "Reserve" in q and "2027" not in q and "Will" not in q


def test_parse_polymarket_filters_volume_and_closed():
    payload = {
        "events": [
            {"title": "Fed decision in March", "endDate": "2027-03-18T00:00:00Z", "closed": False,
             "markets": [
                 {"question": "Fed cuts 25 bps in March?", "outcomePrices": json.dumps(["0.31", "0.69"]), "volumeNum": 2_500_000},
                 {"question": "Fed cuts 50 bps in March?", "outcomePrices": json.dumps(["0.02", "0.98"]), "volumeNum": 900},
             ]},
            {"title": "old", "closed": True, "markets": [{"question": "x", "outcomePrices": "[\"0.5\",\"0.5\"]", "volumeNum": 1e7}]},
        ]
    }
    rows = parse_polymarket(payload)
    assert len(rows) == 1 and "Yes 31%" in rows[0] and "$2,500,000" in rows[0]
