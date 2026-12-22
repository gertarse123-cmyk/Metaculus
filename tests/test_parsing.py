from fbot.parsing import parse_binary, parse_date_percentiles, parse_multiple_choice, parse_percentiles


def test_binary_takes_last_value():
    text = "Draft: Probability: 80%\n...on reflection...\nProbability: 35%"
    assert parse_binary(text) == 0.35


def test_binary_decimal_and_bold():
    assert parse_binary("**Probability: 0.07**") == 0.07
    assert parse_binary("Probability: 7.5%") == 0.075


def test_binary_missing_or_invalid():
    assert parse_binary("I think it's likely") is None
    assert parse_binary("Probability: 150%") is None


def test_multiple_choice_basic_and_renormalise():
    text = "reasoning...\nOption A: 20%\nOption B: 30%\n**Option C**: 48%"
    d = parse_multiple_choice(text, ["Option A", "Option B", "Option C"])
    assert d is not None
    assert abs(sum(d.values()) - 1) < 1e-9
    assert abs(d["Option C"] - 0.48 / 0.98) < 1e-9


def test_multiple_choice_real_names_and_missing():
    opts = ["0 or 1", "2-3", "4 or more"]
    text = "0 or 1: 50%\n2-3: 35%\n4 or more: 15%"
    assert parse_multiple_choice(text, opts) == {"0 or 1": 0.5, "2-3": 0.35, "4 or more": 0.15}
    assert parse_multiple_choice("0 or 1: 50%\n2-3: 50%", opts) is None


def test_multiple_choice_rejects_wild_sums():
    assert parse_multiple_choice("A: 90%\nB: 90%", ["A", "B"]) is None


def test_percentiles_last_occurrence_and_commas():
    text = "Percentile 10: 1\nPercentile 50: 2\n...final:\nPercentile 5: 1,000\nPercentile 25: 2,500\nPercentile 50: 3,100.5\nPercentile 75: 4,000\nPercentile 95: 6,000"
    p = parse_percentiles(text)
    # draft and final lists mixed -> not monotonic -> None, so the LLM parser takes over
    assert p is None


def test_percentiles_clean_list():
    text = "Percentile 5: 10\nPercentile 10: 12\nPercentile 25: 15\nPercentile 50: 20\nPercentile 75: 26\nPercentile 90: 33\nPercentile 95: 40"
    assert parse_percentiles(text) == {5: 10, 10: 12, 25: 15, 50: 20, 75: 26, 90: 33, 95: 40}


def test_percentiles_scale_words_are_left_to_llm_parser():
    text = "Percentile 10: 5 million\nPercentile 50: 7 million\nPercentile 90: 9 million\nPercentile 95: 10 million"
    assert parse_percentiles(text) is None


def test_percentiles_must_increase():
    text = "Percentile 10: 5\nPercentile 50: 4\nPercentile 90: 9\nPercentile 95: 10"
    assert parse_percentiles(text) is None


def test_negative_numbers():
    text = "Percentile 10: -3.5\nPercentile 25: -1\nPercentile 50: 0\nPercentile 75: 1.2\nPercentile 90: 2"
    assert parse_percentiles(text) == {10: -3.5, 25: -1, 50: 0, 75: 1.2, 90: 2}


def test_dates():
    text = "Percentile 5: 2027-01-10\nPercentile 25: 2027-02-01\nPercentile 50: 2027-03-01\nPercentile 75: 2027-04-15\nPercentile 95: 2027-06-30"
    d = parse_date_percentiles(text)
    assert d is not None and list(d) == [5, 25, 50, 75, 95]
