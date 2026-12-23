import pytest

from analyze_ft_refill_linger import (
    COMPARISON_METRICS,
    build_comparisons,
    validate,
    write_readme,
    write_tables,
)


def _protocol():
    return {
        "configs": "stock ft_base ft_linger500",
        "logprobs": "20",
        "reps": "2",
        "rep_start": "1",
        "input_len": "1024",
        "output_len": "128",
        "max_concurrency": "native",
        "num_prompts": "4",
        "warmup_prompts_per_cell": "2",
    }


def _row(config, rep, throughput):
    row = {
        "config": config,
        "logprobs": "20",
        "rep": str(rep),
        "successful": "4",
        "failed": "0",
        "duration_s": "1.0",
        "input_tokens": str(4 * 1024),
        "output_tokens": str(4 * 128),
    }
    row.update({metric: "10.0" for metric in COMPARISON_METRICS})
    row["request_throughput"] = str(throughput)
    row["output_token_throughput"] = str(throughput * 128)
    return row


def _rows():
    rows = []
    for rep in (1, 2):
        rows.extend(
            [
                _row("stock", rep, 8),
                _row("ft_base", rep, 10),
                _row("ft_linger500", rep, 12),
            ]
        )
    return rows


def test_refill_analyzer_accepts_exact_complete_matrix():
    validate(_rows(), _protocol())


def test_refill_analyzer_rejects_missing_cell():
    with pytest.raises(ValueError, match="result matrix mismatch"):
        validate(_rows()[:-1], _protocol())


def test_refill_analyzer_rejects_default_shape_token_mismatch():
    rows = _rows()
    rows[0]["input_tokens"] = "1"
    with pytest.raises(ValueError, match="input token mismatch"):
        validate(rows, _protocol())


def test_refill_analyzer_builds_causal_and_product_comparisons():
    comparisons = build_comparisons(_rows())
    indexed = {
        (row["comparison"], row["metric"]): row
        for row in comparisons
    }
    assert indexed[
        ("linger_vs_base", "request_throughput")
    ]["ratio_mean"] == pytest.approx(1.2)
    assert indexed[
        ("linger_vs_stock", "request_throughput")
    ]["ratio_mean"] == pytest.approx(1.5)


def test_refill_analyzer_writes_decision_table(tmp_path):
    rows = _rows()
    comparisons = build_comparisons(rows)
    output = tmp_path / "tables.md"

    write_tables(output, _protocol(), rows, comparisons)

    text = output.read_text()
    assert "1024 input -> 128 output" in text
    assert "| 20 | 8.00 | 10.00 | 12.00 |" in text
    assert "accept" in text
    assert "baseline optimized FT versus vanilla stock" in text


def test_refill_analyzer_labels_single_run_without_confidence_interval(
    tmp_path,
):
    protocol = _protocol()
    protocol["reps"] = "1"
    rows = [row for row in _rows() if row["rep"] == "1"]
    output = tmp_path / "tables.md"

    write_tables(output, protocol, rows, build_comparisons(rows))

    text = output.read_text()
    assert "throughput change (single run)" in text
    assert "(single run)" in text
    assert "cannot establish a confidence interval" in text
    assert "| reject |" in text


def test_refill_analyzer_writes_self_describing_readme(tmp_path):
    output = tmp_path / "README.md"

    write_readme(output, _protocol())

    text = output.read_text()
    assert "1024 input and 128 output tokens" in text
    assert "max concurrency `native`" in text
    assert "2 seed-matched repetitions" in text
    assert "`rejected_candidate.patch`" in text
