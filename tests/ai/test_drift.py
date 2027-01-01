import numpy as np
import pytest

from ai_qa.drift import compute_psi, evaluate_drift, render_drift_html


@pytest.mark.ai
def test_psi_near_zero_for_identical_distributions():
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=500)
    assert compute_psi(x, x) < 0.01


@pytest.mark.ai
def test_psi_high_for_shifted_distributions():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=500)
    cur = rng.normal(2.5, 1.0, size=500)
    assert compute_psi(ref, cur) > 0.25


@pytest.mark.ai
def test_no_drift_on_in_distribution_holdout_split(baseline_bundle):
    texts = baseline_bundle.eval_texts
    probs = baseline_bundle.model.predict_proba(texts)[:, 1]
    mid = len(texts) // 2

    report = evaluate_drift(texts[:mid], texts[mid:], probs[:mid], probs[mid:])
    assert report.any_drift is False
    assert all(not f.drifted for f in report.features)


@pytest.mark.ai
def test_detects_injected_text_length_data_drift(baseline_bundle):
    texts = baseline_bundle.eval_texts
    probs = baseline_bundle.model.predict_proba(texts)[:, 1]
    mid = len(texts) // 2

    ref_texts = texts[:mid]
    shifted_texts = [f"{t} {t} {t} extra context tokens added" for t in texts[mid:]]
    shifted_probs = baseline_bundle.model.predict_proba(shifted_texts)[:, 1]

    report = evaluate_drift(ref_texts, shifted_texts, probs[:mid], shifted_probs)
    drifted_names = {f.feature for f in report.features if f.drifted}
    assert report.any_drift is True
    assert "char_length" in drifted_names
    assert "word_count" in drifted_names


@pytest.mark.ai
def test_detects_injected_prediction_drift(baseline_bundle):
    texts = baseline_bundle.eval_texts
    probs = baseline_bundle.model.predict_proba(texts)[:, 1]
    mid = len(texts) // 2

    # Simulate sudden wave of toxic predictions
    shifted_probs = np.clip(probs[mid:] + 0.45, 0.0, 1.0)
    report = evaluate_drift(texts[:mid], texts[mid:], probs[:mid], shifted_probs)

    pred_feat = next(f for f in report.features if f.feature == "prediction_score")
    assert report.any_drift is True
    assert pred_feat.drifted is True
    assert pred_feat.psi >= 0.20


@pytest.mark.ai
def test_render_drift_html_writes_report(baseline_bundle, tmp_path):
    texts = baseline_bundle.eval_texts
    probs = baseline_bundle.model.predict_proba(texts)[:, 1]
    mid = len(texts) // 2
    report = evaluate_drift(texts[:mid], texts[mid:], probs[:mid], probs[mid:])

    out_file = tmp_path / "drift.html"
    html_text = render_drift_html(report, output_path=out_file)
    assert out_file.is_file()
    assert "Data &amp; Prediction Drift Report" in html_text
    assert "prediction_score" in html_text
