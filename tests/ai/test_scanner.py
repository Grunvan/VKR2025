import numpy as np
import pytest

from ai_qa.scanner import compute_ece, render_scan_html, run_model_scan


@pytest.mark.ai
def test_ece_zero_for_perfectly_calibrated_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert compute_ece(y, p) == 0.0


@pytest.mark.ai
def test_ece_high_for_miscalibrated_predictions():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.99, 0.99, 0.99, 0.99, 0.01, 0.01, 0.01, 0.01])
    assert compute_ece(y, p) > 0.8


@pytest.mark.ai
def test_model_scan_passes_calibration_and_overconfidence_gates(baseline_bundle):
    probs = baseline_bundle.model.predict_proba(baseline_bundle.eval_texts)[:, 1]
    report = run_model_scan(baseline_bundle.eval_texts, baseline_bundle.eval_labels, probs)

    assert report.eval_size == len(baseline_bundle.eval_labels)
    assert report.ece <= 0.15
    assert report.overconfident_error_rate <= 0.05
    assert report.underconfident_rate <= 0.25
    assert len(report.slices) >= 3


@pytest.mark.ai
def test_model_scan_flags_injected_overconfidence_and_slice_drop():
    texts = ["short text"] * 30 + ["a much longer sentence with many words " * 3] * 30
    y_true = [0, 1] * 30
    # Deliberately break short texts with confident wrong predictions
    probs = [0.95 if y == 0 else 0.05 for y in y_true[:30]] + [
        0.05 if y == 0 else 0.95 for y in y_true[30:]
    ]
    report = run_model_scan(texts, y_true, probs)
    categories = {issue.category for issue in report.issues}
    assert "overconfidence" in categories
    assert "performance_slice" in categories
    assert "calibration" in categories


@pytest.mark.ai
def test_render_scan_html_writes_valid_report(baseline_bundle, tmp_path):
    probs = baseline_bundle.model.predict_proba(baseline_bundle.eval_texts)[:, 1]
    report = run_model_scan(baseline_bundle.eval_texts, baseline_bundle.eval_labels, probs)
    out_file = tmp_path / "scan.html"
    content = render_scan_html(report, output_path=out_file)

    assert out_file.is_file()
    assert "Automated Model Scan Report" in content
    assert "Data Slice Performance" in content
    assert f"{report.ece:.4f}" in content
