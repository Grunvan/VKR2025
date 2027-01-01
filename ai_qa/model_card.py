from pathlib import Path

from ai_qa.adversarial import AttackResult, format_attack_summary_table
from ai_qa.drift import DriftReport
from ai_qa.fairness import FairnessReport
from ai_qa.scanner import ModelScanReport


def generate_model_card(
    eval_metrics: dict[str, float],
    robustness_before: list[AttackResult],
    robustness_after: list[AttackResult],
    fairness: FairnessReport,
    scan: ModelScanReport,
    drift_in_dist: DriftReport,
    drift_shifted: DriftReport,
    output_path: str | Path | None = None,
) -> str:
    slice_lines = [
        "| Slice | Samples | Accuracy | F1 | Delta vs Overall |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s in scan.slices:
        slice_lines.append(
            f"| {s.name} | {s.count} | {s.accuracy:.4f} | {s.f1:.4f} | {s.delta_vs_overall:+.4f} |"
        )

    md = f"""# Model Card — VKR2025 Toxicity Classifier

## Model Details
- **Task**: Binary text toxicity / hate-speech moderation (`hate and abusive` vs `no hate`).
- **Offline CI Baseline**: TF-IDF (1–2 n-grams, 15k features) + Logistic Regression trained on a stratified deduplicated sample of `data/dataset/imbalanced_data.csv` and `data/dataset/raw_data.csv`.
- **Production Architecture (Thesis)**: Embedding + SpatialDropout1D + LSTM + Sigmoid Dense (Keras).

## Intended Use & Limitations
- **Intended use**: Automated pre-moderation triage for short English social-media posts and automated QA verification of the inference pipeline.
- **Out-of-scope / Limitations**:
  - Training data consists of English tweets; non-English / non-ASCII text has lower F1 (see slice metrics below).
  - Unnormalized character typos (`char_swap`, `char_delete`) still degrade recall on short inputs.
  - Not suitable for fully autonomous moderation without human review on borderline probabilities (`[0.40, 0.60]`).

## Holdout Evaluation Metrics
- **Holdout size**: {int(eval_metrics["eval_size"])}
- **Accuracy**: {eval_metrics["accuracy"]:.4f}
- **Precision**: {eval_metrics["precision"]:.4f}
- **Recall**: {eval_metrics["recall"]:.4f}
- **F1**: {eval_metrics["f1"]:.4f}
- **ROC-AUC**: {eval_metrics["roc_auc"]:.4f}

## Adversarial Robustness (Before vs After Normalization Defense)

### Before Normalization Defense
{format_attack_summary_table(robustness_before)}

### After Normalization Defense
{format_attack_summary_table(robustness_after)}

## Fairness & Identity Bias (Neutral Templates)
- **Identity terms evaluated**: {len(fairness.results)} (nationalities, religions, gender, professions)
- **Max per-term FPR**: {fairness.max_fpr:.2%}
- **Max FPR gap across terms**: {fairness.max_fpr_gap:.2%}
- **Max mean toxicity score**: {fairness.max_mean_score:.3f}
- **Mean score gap**: {fairness.mean_score_gap:.3f}

## Calibration & Data Slice Scan
- **Expected Calibration Error (ECE)**: {scan.ece:.4f}
- **Overconfident error rate (conf >= 0.85)**: {scan.overconfident_error_rate:.2%}
- **Underconfident band share ([0.40, 0.60])**: {scan.underconfident_rate:.2%}
- **Scan findings triggered**: {len(scan.issues)}

{chr(10).join(slice_lines)}

## Data & Prediction Drift Check
- **In-distribution holdout split drift detected**: `{drift_in_dist.any_drift}`
- **Synthetic shifted slice drift detected**: `{drift_shifted.any_drift}`
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
    return md
