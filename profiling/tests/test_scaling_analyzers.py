import pytest

from analyze_api_scaling import METRICS, read_protocol, validate_matrix
from analyze_ipc_workload_screen import mean_sd_ci95 as ipc_mean_sd_ci95


def make_row(axis_field, axis_value, rep, *, concurrency=256):
    row = {
        "config": f"config{axis_value}",
        axis_field: str(axis_value),
        "mode": "graphs",
        "concurrency": str(concurrency),
        "rep": str(rep),
        "successful": "600",
        "failed": "0",
        "total_input_tokens": str(600 * 128),
        "total_output_tokens": str(600 * 96),
    }
    row.update({metric: "1.0" for metric in METRICS})
    return row


def validate(rows):
    validate_matrix(
        rows,
        axis_field="api_count",
        expected_axis_values=[1, 2],
        expected_reps=2,
        expected_mode="graphs",
        expected_concurrency=256,
        expected_prompts=600,
        expected_input_len=128,
        expected_output_len=96,
    )


def test_scaling_matrix_accepts_complete_exact_cells():
    rows = [
        make_row("api_count", api_count, rep)
        for api_count in (1, 2)
        for rep in (1, 2)
    ]
    validate(rows)


def test_scaling_matrix_rejects_duplicate_cells():
    row = make_row("api_count", 1, 1)
    with pytest.raises(ValueError, match="duplicate benchmark cells"):
        validate([row, row.copy()])


def test_scaling_matrix_rejects_incomplete_protocol_matrix():
    rows = [
        make_row("api_count", 1, 1),
        make_row("api_count", 1, 2),
        make_row("api_count", 2, 1),
    ]
    with pytest.raises(ValueError, match=r"missing=.*\(2, 2\)"):
        validate(rows)


def test_scaling_protocol_rejects_wrong_experiment(tmp_path):
    (tmp_path / "protocol.env").write_text(
        "experiment=ft_render_scaling\nschema=1\n"
    )
    with pytest.raises(ValueError, match="expected experiment=stock_api_scaling"):
        read_protocol(tmp_path, "stock_api_scaling")


def test_protocol_less_matrix_rejects_failed_requests():
    row = make_row("api_count", 1, 1)
    row["failed"] = "1"
    with pytest.raises(ValueError, match="failed requests present"):
        validate_matrix([row], axis_field="api_count")


def test_protocol_less_matrix_rejects_corrupt_token_totals():
    row = make_row("api_count", 1, 1)
    row["total_output_tokens"] = "1"
    with pytest.raises(ValueError, match="invalid output-token total"):
        validate_matrix([row], axis_field="api_count")


def test_ipc_analyzer_uses_student_t_interval_for_six_repetitions():
    values = [1.01, 1.02, 1.03, 1.04, 1.05, 1.06]
    mean, sd, low, high = ipc_mean_sd_ci95(values)
    expected_half_width = 2.571 * sd / len(values) ** 0.5

    assert low == pytest.approx(mean - expected_half_width)
    assert high == pytest.approx(mean + expected_half_width)
