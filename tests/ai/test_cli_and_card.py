import json
import subprocess
import sys

import pytest

from ai_qa.__main__ import run_all_checks


@pytest.mark.ai
def test_run_all_checks_generates_all_reports(tmp_path):
    summary = run_all_checks(tmp_path)

    for fname in ("summary.json", "scan.html", "drift.html", "model_card.md"):
        assert (tmp_path / fname).is_file(), f"Missing generated artifact: {fname}"

    assert summary["eval_metrics"]["accuracy"] >= 0.88
    assert summary["fairness"]["max_fpr"] <= 0.20
    assert summary["drift"]["in_distribution_drift"] is False
    assert summary["drift"]["shifted_slice_drift"] is True


@pytest.mark.ai
def test_model_card_contains_required_sections_and_metrics(tmp_path):
    run_all_checks(tmp_path)
    card = (tmp_path / "model_card.md").read_text(encoding="utf-8")

    for section in (
        "## Model Details",
        "## Intended Use & Limitations",
        "## Holdout Evaluation Metrics",
        "## Adversarial Robustness",
        "## Fairness & Identity Bias",
        "## Calibration & Data Slice Scan",
        "## Data & Prediction Drift Check",
    ):
        assert section in card

    assert "| homoglyphs |" in card
    assert "Expected Calibration Error (ECE)" in card


@pytest.mark.ai
def test_cli_entrypoint_exits_zero_and_writes_summary(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "ai_qa", "run", "--report-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout.strip())
    assert "accuracy" in parsed and "roc_auc" in parsed
    assert (tmp_path / "model_card.md").is_file()
