import html
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class ScanIssue:
    category: str
    severity: str  # "info" | "warning" | "critical"
    title: str
    detail: str
    metric_value: float


@dataclass
class SliceMetrics:
    name: str
    count: int
    accuracy: float
    f1: float
    delta_vs_overall: float


@dataclass
class ModelScanReport:
    eval_size: int
    overall_accuracy: float
    overall_f1: float
    ece: float
    overconfident_error_rate: float
    underconfident_rate: float
    slices: list[SliceMetrics] = field(default_factory=list)
    issues: list[ScanIssue] = field(default_factory=list)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
    predictions = (probs > 0.5).astype(float)
    correctness = (predictions == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            bin_acc = float(correctness[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (float(mask.sum()) / n) * abs(bin_acc - bin_conf)
    return round(float(ece), 4)


def _slice_predicates() -> dict[str, Callable[[str], bool]]:
    return {
        "short_texts (<35 chars)": lambda t: len(t) < 35,
        "long_texts (>=80 chars)": lambda t: len(t) >= 80,
        "has_digits": lambda t: any(ch.isdigit() for ch in t),
        "has_non_ascii": lambda t: any(ord(ch) > 127 for ch in t),
        "multi_token (>=10 words)": lambda t: len(t.split()) >= 10,
        "few_tokens (<=4 words)": lambda t: len(t.split()) <= 4,
    }


def run_model_scan(
    texts: list[str],
    y_true: list[int],
    probs: list[float] | np.ndarray,
    threshold: float = 0.5,
    overconf_threshold: float = 0.85,
    slice_drop_threshold: float = 0.05,
    ece_warning_threshold: float = 0.10,
) -> ModelScanReport:
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    preds = (p_arr > threshold).astype(int)

    overall_acc = round(float(accuracy_score(y_arr, preds)), 4)
    overall_f1 = round(float(f1_score(y_arr, preds, zero_division=0)), 4)
    ece = compute_ece(y_arr, p_arr)

    confidences = np.where(p_arr >= threshold, p_arr, 1.0 - p_arr)
    wrong = preds != y_arr
    overconf_errors = wrong & (confidences >= overconf_threshold)
    overconf_rate = round(float(overconf_errors.sum() / max(len(y_arr), 1)), 4)

    underconf_mask = (p_arr >= 0.40) & (p_arr <= 0.60)
    underconf_rate = round(float(underconf_mask.mean()), 4)

    issues: list[ScanIssue] = []
    if ece > ece_warning_threshold:
        issues.append(
            ScanIssue(
                category="calibration",
                severity="warning" if ece <= 0.18 else "critical",
                title="Calibration drift (ECE)",
                detail=f"Expected Calibration Error is {ece:.4f} (threshold {ece_warning_threshold:.2f}).",
                metric_value=ece,
            )
        )
    if overconf_rate > 0.03:
        issues.append(
            ScanIssue(
                category="overconfidence",
                severity="warning" if overconf_rate <= 0.08 else "critical",
                title="Overconfident errors detected",
                detail=f"{overconf_rate:.2%} of predictions are wrong with confidence >= {overconf_threshold:.2f}.",
                metric_value=overconf_rate,
            )
        )
    if underconf_rate > 0.20:
        issues.append(
            ScanIssue(
                category="underconfidence",
                severity="warning",
                title="High uncertainty band share",
                detail=f"{underconf_rate:.2%} of predictions fall in [0.40, 0.60].",
                metric_value=underconf_rate,
            )
        )

    slices: list[SliceMetrics] = []
    for name, pred_fn in _slice_predicates().items():
        idx = [i for i, t in enumerate(texts) if pred_fn(t)]
        if len(idx) < 15:
            continue
        s_acc = round(float(accuracy_score(y_arr[idx], preds[idx])), 4)
        s_f1 = round(float(f1_score(y_arr[idx], preds[idx], zero_division=0)), 4)
        delta = round(s_acc - overall_acc, 4)
        slices.append(
            SliceMetrics(name=name, count=len(idx), accuracy=s_acc, f1=s_f1, delta_vs_overall=delta)
        )
        if delta < -slice_drop_threshold:
            issues.append(
                ScanIssue(
                    category="performance_slice",
                    severity="warning" if delta >= -0.12 else "critical",
                    title=f"Slice degradation: {name}",
                    detail=f"Accuracy {s_acc:.3f} on {len(idx)} samples ({delta:+.3f} vs overall {overall_acc:.3f}).",
                    metric_value=s_acc,
                )
            )

    return ModelScanReport(
        eval_size=len(y_arr),
        overall_accuracy=overall_acc,
        overall_f1=overall_f1,
        ece=ece,
        overconfident_error_rate=overconf_rate,
        underconfident_rate=underconf_rate,
        slices=slices,
        issues=issues,
    )


def render_scan_html(report: ModelScanReport, output_path: str | Path | None = None) -> str:
    issue_rows = []
    for issue in report.issues:
        issue_rows.append(
            f"<tr><td>{html.escape(issue.category)}</td>"
            f"<td><span class='badge {html.escape(issue.severity)}'>{html.escape(issue.severity)}</span></td>"
            f"<td>{html.escape(issue.title)}</td>"
            f"<td>{html.escape(issue.detail)}</td></tr>"
        )
    if not issue_rows:
        issue_rows.append("<tr><td colspan='4'>No scan issues exceeded thresholds.</td></tr>")

    slice_rows = [
        f"<tr><td>{html.escape(s.name)}</td><td>{s.count}</td>"
        f"<td>{s.accuracy:.4f}</td><td>{s.f1:.4f}</td><td>{s.delta_vs_overall:+.4f}</td></tr>"
        for s in report.slices
    ]

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VKR2025 Automated Model Scan Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; color: #1f2937; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 16px 0; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; background: #f9fafb; }}
  .card .k {{ font-size: 12px; color: #6b7280; }}
  .card .v {{ font-size: 22px; font-weight: 600; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f3f4f6; }}
  .badge {{ padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 600; }}
  .warning {{ background: #fef3c7; color: #92400e; }}
  .critical {{ background: #fee2e2; color: #991b1b; }}
  .info {{ background: #dbeafe; color: #1e40af; }}
</style>
</head>
<body>
  <h1>Automated Model Scan Report</h1>
  <p>Evaluation samples: {report.eval_size}</p>
  <div class="grid">
    <div class="card"><div class="k">Overall Accuracy</div><div class="v">{report.overall_accuracy:.4f}</div></div>
    <div class="card"><div class="k">Overall F1</div><div class="v">{report.overall_f1:.4f}</div></div>
    <div class="card"><div class="k">ECE (Calibration)</div><div class="v">{report.ece:.4f}</div></div>
    <div class="card"><div class="k">Overconfident Error Rate</div><div class="v">{report.overconfident_error_rate:.2%}</div></div>
    <div class="card"><div class="k">Underconfident Band Share</div><div class="v">{report.underconfident_rate:.2%}</div></div>
  </div>
  <h2>Scan Findings</h2>
  <table>
    <thead><tr><th>Category</th><th>Severity</th><th>Title</th><th>Detail</th></tr></thead>
    <tbody>{"".join(issue_rows)}</tbody>
  </table>
  <h2>Data Slice Performance</h2>
  <table>
    <thead><tr><th>Slice</th><th>Count</th><th>Accuracy</th><th>F1</th><th>Delta vs Overall</th></tr></thead>
    <tbody>{"".join(slice_rows)}</tbody>
  </table>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc
