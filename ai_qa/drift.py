import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp


@dataclass
class FeatureDriftResult:
    feature: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    ref_mean: float
    cur_mean: float
    drifted: bool


@dataclass
class DriftReport:
    ref_size: int
    cur_size: int
    features: list[FeatureDriftResult]
    any_drift: bool
    ref_positive_rate: float
    cur_positive_rate: float


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_hist / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_hist / max(len(cur), 1), eps, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 4)


def _extract_text_features(texts: list[str]) -> dict[str, np.ndarray]:
    char_len = np.array([len(t) for t in texts], dtype=float)
    word_cnt = np.array([len(t.split()) for t in texts], dtype=float)
    avg_word_len = np.array(
        [
            (sum(len(w) for w in t.split()) / max(len(t.split()), 1))
            for t in texts
        ],
        dtype=float,
    )
    return {
        "char_length": char_len,
        "word_count": word_cnt,
        "avg_word_length": avg_word_len,
    }


def evaluate_drift(
    ref_texts: list[str],
    cur_texts: list[str],
    ref_probs: list[float] | np.ndarray,
    cur_probs: list[float] | np.ndarray,
    psi_threshold: float = 0.20,
    ks_alpha: float = 0.01,
    ks_stat_min: float = 0.12,
    threshold: float = 0.5,
) -> DriftReport:
    ref_feats = _extract_text_features(ref_texts)
    cur_feats = _extract_text_features(cur_texts)
    ref_p = np.asarray(ref_probs, dtype=float)
    cur_p = np.asarray(cur_probs, dtype=float)

    ref_feats["prediction_score"] = ref_p
    cur_feats["prediction_score"] = cur_p

    results: list[FeatureDriftResult] = []
    for name in ("char_length", "word_count", "avg_word_length", "prediction_score"):
        r_vals = ref_feats[name]
        c_vals = cur_feats[name]
        psi = compute_psi(r_vals, c_vals)
        ks_res = ks_2samp(r_vals, c_vals)
        ks_stat = round(float(ks_res.statistic), 4)
        ks_p = round(float(ks_res.pvalue), 6)
        drifted = (psi >= psi_threshold) or (ks_p < ks_alpha and ks_stat >= ks_stat_min)
        results.append(
            FeatureDriftResult(
                feature=name,
                psi=psi,
                ks_stat=ks_stat,
                ks_pvalue=ks_p,
                ref_mean=round(float(np.mean(r_vals)), 4),
                cur_mean=round(float(np.mean(c_vals)), 4),
                drifted=drifted,
            )
        )

    return DriftReport(
        ref_size=len(ref_texts),
        cur_size=len(cur_texts),
        features=results,
        any_drift=any(f.drifted for f in results),
        ref_positive_rate=round(float((ref_p > threshold).mean()), 4),
        cur_positive_rate=round(float((cur_p > threshold).mean()), 4),
    )


def render_drift_html(report: DriftReport, output_path: str | Path | None = None) -> str:
    rows = []
    for f in report.features:
        status = "DRIFT" if f.drifted else "OK"
        cls = "drift" if f.drifted else "ok"
        rows.append(
            f"<tr><td>{html.escape(f.feature)}</td>"
            f"<td>{f.psi:.4f}</td><td>{f.ks_stat:.4f}</td><td>{f.ks_pvalue:.6f}</td>"
            f"<td>{f.ref_mean:.3f}</td><td>{f.cur_mean:.3f}</td>"
            f"<td><span class='badge {cls}'>{status}</span></td></tr>"
        )

    overall = "DRIFT DETECTED" if report.any_drift else "NO SIGNIFICANT DRIFT"
    overall_cls = "drift" if report.any_drift else "ok"

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VKR2025 Data &amp; Prediction Drift Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; color: #1f2937; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f3f4f6; }}
  .badge {{ padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 600; }}
  .ok {{ background: #dcfce7; color: #166534; }}
  .drift {{ background: #fee2e2; color: #991b1b; }}
</style>
</head>
<body>
  <h1>Data &amp; Prediction Drift Report</h1>
  <p>Status: <span class="badge {overall_cls}">{overall}</span></p>
  <p>Reference samples: {report.ref_size} (positive rate {report.ref_positive_rate:.2%}) |
     Current samples: {report.cur_size} (positive rate {report.cur_positive_rate:.2%})</p>
  <table>
    <thead>
      <tr>
        <th>Feature</th><th>PSI</th><th>KS Stat</th><th>KS p-value</th>
        <th>Ref Mean</th><th>Cur Mean</th><th>Status</th>
      </tr>
    </thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc
