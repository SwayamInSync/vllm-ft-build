import pytest
from analyze_ft_coordination import (
    COMPARISON_METRICS,
    aggregate_rows,
    comparison_rows,
    validate,
    write_tables,
)


def _protocol():
    return {
        "phase": "default",
        "configs": "ft_base ft_coord",
        "baseline": "ft_base",
        "logprobs": "20",
        "reps": "2",
        "rep_start": "1",
        "input_len": "1024",
        "output_len": "128",
        "concurrency": "256",
        "num_prompts": "4",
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
    return [
        _row(config, rep, throughput)
        for rep in (1, 2)
        for config, throughput in (("ft_base", 10), ("ft_coord", 12))
    ]


def test_coordination_analyzer_validates_exact_tokens():
    validate(_rows(), _protocol())

    rows = _rows()
    rows[0]["output_tokens"] = "1"
    with pytest.raises(ValueError, match="output token mismatch"):
        validate(rows, _protocol())


def test_coordination_analyzer_builds_paired_comparison():
    comparisons = comparison_rows(_rows(), _protocol())
    throughput = next(
        row for row in comparisons if row["metric"] == "request_throughput"
    )
    assert throughput["ratio_mean"] == pytest.approx(1.2)


def test_coordination_analyzer_handles_zero_short_workload_metrics():
    rows = _rows()
    for row in rows:
        row["mean_tpot_ms"] = "0"
    comparisons = comparison_rows(rows, _protocol())
    tpot = next(row for row in comparisons if row["metric"] == "mean_tpot_ms")
    assert tpot["ratio_mean"] == 1


def test_coordination_analyzer_writes_summary_table(tmp_path):
    rows = _rows()
    output = tmp_path / "tables.md"

    write_tables(
        output,
        _protocol(),
        aggregate_rows(rows),
        comparison_rows(rows, _protocol()),
    )

    text = output.read_text()
    assert "1024 input -> 128 output tokens" in text
    assert "| ft_coord | 12.00 | +20.00%" in text
