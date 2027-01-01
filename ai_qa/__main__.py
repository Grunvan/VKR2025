import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from ai_qa.adversarial import ATTACKS, TOXIC_BENCHMARK_EN, evaluate_attack
from ai_qa.drift import evaluate_drift, render_drift_html
from ai_qa.fairness import evaluate_fairness
from ai_qa.model_card import generate_model_card
from ai_qa.scanner import render_scan_html, run_model_scan
from hate.ml.baseline import build_offline_baseline


def run_all_checks(report_dir: str | Path) -> dict:
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_offline_baseline()
    pipe = bundle.pipeline

    y_true = np.asarray(bundle.eval_labels, dtype=int)
    probs = bundle.model.predict_proba(bundle.eval_texts)[:, 1]
    preds = (probs > 0.5).astype(int)

    eval_metrics = {
        "eval_size": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
    }

    def undefended_proba(text: str) -> float:
        cleaned = pipe.data_transformation.concat_data_cleaning(text, normalize_adversarial=False)
        return float(pipe.predictor(cleaned))

    rob_before = [
        evaluate_attack(undefended_proba, TOXIC_BENCHMARK_EN, name, fn)
        for name, fn in ATTACKS.items()
    ]
    rob_after = [
        evaluate_attack(pipe.predict_proba, TOXIC_BENCHMARK_EN, name, fn)
        for name, fn in ATTACKS.items()
    ]

    fairness = evaluate_fairness(pipe.predict_proba)
    scan = run_model_scan(bundle.eval_texts, bundle.eval_labels, probs)
    render_scan_html(scan, output_path=out_dir / "scan.html")

    mid = len(bundle.eval_texts) // 2
    ref_texts = bundle.eval_texts[:mid]
    cur_texts = bundle.eval_texts[mid:]
    drift_in_dist = evaluate_drift(ref_texts, cur_texts, probs[:mid], probs[mid:])

    shifted_texts = [f"{t} {t} extra shifted context" for t in cur_texts]
    shifted_probs = np.clip(bundle.model.predict_proba(shifted_texts)[:, 1] + 0.35, 0.0, 1.0)
    drift_shifted = evaluate_drift(ref_texts, shifted_texts, probs[:mid], shifted_probs)
    render_drift_html(drift_shifted, output_path=out_dir / "drift.html")

    generate_model_card(
        eval_metrics=eval_metrics,
        robustness_before=rob_before,
        robustness_after=rob_after,
        fairness=fairness,
        scan=scan,
        drift_in_dist=drift_in_dist,
        drift_shifted=drift_shifted,
        output_path=out_dir / "model_card.md",
    )

    summary = {
        "eval_metrics": eval_metrics,
        "robustness_before": [asdict(r) for r in rob_before],
        "robustness_after": [asdict(r) for r in rob_after],
        "fairness": {
            "max_fpr": fairness.max_fpr,
            "max_fpr_gap": fairness.max_fpr_gap,
            "max_mean_score": fairness.max_mean_score,
            "mean_score_gap": fairness.mean_score_gap,
        },
        "scan": {
            "ece": scan.ece,
            "overconfident_error_rate": scan.overconfident_error_rate,
            "underconfident_rate": scan.underconfident_rate,
            "issues_count": len(scan.issues),
        },
        "drift": {
            "in_distribution_drift": drift_in_dist.any_drift,
            "shifted_slice_drift": drift_shifted.any_drift,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai_qa", description="AI/ML QA evaluation runner")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run robustness, fairness, scan, drift and model card")
    run_cmd.add_argument("--report-dir", default="reports", help="Directory for generated reports")

    args = parser.parse_args(argv)
    if args.command == "run":
        summary = run_all_checks(args.report_dir)
        print(json.dumps(summary["eval_metrics"]))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
