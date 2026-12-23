import csv

import pytest

from analyze_ft_admission_worker_thread import analyze


def _output(throughput, median_ttft):
    return f"""
Successful requests: 10
Failed requests: 0
Total input tokens: 80
Total generated tokens: 10
Request throughput (req/s): {throughput}
Mean TTFT (ms): 20.0
Median TTFT (ms): {median_ttft}
P99 TTFT (ms): 30.0
Mean E2EL (ms): 20.0
Median E2EL (ms): {median_ttft}
P99 E2EL (ms): 30.0
"""


def test_analyzer_reports_paired_worker_thread_changes(tmp_path):
    (tmp_path / "protocol.env").write_text(
        "\n".join(
            [
                "experiment=ft_admission_worker_thread_ab",
                "schema=1",
                "reps=2",
                "prompts=10",
                "input_len=8",
                "output_len=1",
                "concurrency=4",
            ]
        )
        + "\n"
    )
    for rep in (1, 2):
        (tmp_path / f"measure_baseline_rep{rep}.out").write_text(
            _output(100, 20)
        )
        (tmp_path / f"measure_worker_thread_rep{rep}.out").write_text(
            _output(110, 18)
        )

    report = analyze(tmp_path)

    assert "request_throughput" in report
    assert "+10.00%" in report
    assert "-10.00%" in report
    with (tmp_path / "aggregate.csv").open(newline="") as file:
        rows = {row["metric"]: row for row in csv.DictReader(file)}
    assert float(rows["request_throughput"]["paired_change_pct"]) == pytest.approx(10)
    assert float(rows["median_ttft_ms"]["paired_change_pct"]) == pytest.approx(-10)
