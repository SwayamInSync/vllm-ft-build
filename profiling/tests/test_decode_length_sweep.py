import csv

import pytest

from analyze_decode_length_sweep import (
    AGGREGATE_METRICS,
    aggregate_rows,
    validate,
    write_tables,
)


def make_protocol():
    return {
        "configs": "stock_api1 ft1_inline",
        "input_lengths": "8 32",
        "output_lengths": "128 256",
        "reps": "2",
        "mode": "graphs",
        "concurrency": "256",
        "num_prompts": "4",
    }


def make_row(config, input_len, output_len, rep):
    row = {
        "config": config,
        "input_len": str(input_len),
        "output_len": str(output_len),
        "mode": "graphs",
        "concurrency": "256",
        "rep": str(rep),
        "successful": "4",
        "failed": "0",
        "total_input_tokens": str(4 * input_len),
        "total_output_tokens": str(4 * output_len),
    }
    row.update({metric: "1.0" for metric in AGGREGATE_METRICS})
    return row


def make_rows():
    return [
        make_row(config, input_len, output_len, rep)
        for config in ("stock_api1", "ft1_inline")
        for input_len in (8, 32)
        for output_len in (128, 256)
        for rep in (1, 2)
    ]


def test_decode_sweep_accepts_complete_exact_matrix():
    validate(make_rows(), make_protocol())


def test_decode_sweep_rejects_incomplete_matrix():
    with pytest.raises(ValueError, match="incomplete matrix"):
        validate(make_rows()[:-1], make_protocol())


def test_decode_sweep_rejects_corrupt_token_count():
    rows = make_rows()
    rows[0]["total_output_tokens"] = "1"
    with pytest.raises(ValueError, match="output-token mismatch"):
        validate(rows, make_protocol())


def test_decode_sweep_writes_one_table_per_input_length(tmp_path):
    protocol = make_protocol()
    aggregate = aggregate_rows(make_rows())
    path = tmp_path / "tables.md"
    write_tables(path, aggregate, protocol)
    text = path.read_text()

    assert text.count("### Input length") == 2
    assert "### Input length 8 tokens" in text
    assert "### Input length 32 tokens" in text
    assert "| 256 |" in text
    assert "FT-opt 1 loop / inline" in text
    assert "optimized FT stack" in text


def test_decode_sweep_aggregate_is_csv_serializable(tmp_path):
    rows = aggregate_rows(make_rows())
    path = tmp_path / "aggregate.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
