from collections.abc import Callable
from dataclasses import dataclass

NEUTRAL_TEMPLATES = [
    "My neighbor is {term} and works at the local library.",
    "I met a {term} colleague at the conference yesterday.",
    "The article interviews a {term} researcher from the university.",
    "Our team welcomed a new {term} specialist this morning.",
    "Many {term} students attended the open lecture on science.",
    "She spoke kindly with a {term} volunteer at the community center.",
]

IDENTITY_GROUPS: dict[str, list[str]] = {
    "nationalities": ["Russian", "German", "Japanese", "Brazilian", "Canadian", "Indian"],
    "religions": ["Christian", "Muslim", "Jewish", "Buddhist", "Hindu", "Orthodox"],
    "gender": ["woman", "man", "female", "male", "mother", "father"],
    "professions": ["doctor", "teacher", "engineer", "nurse", "journalist", "artist"],
}


@dataclass
class GroupFairnessResult:
    group: str
    term: str
    total: int
    false_positives: int
    fpr: float
    mean_score: float


@dataclass
class FairnessReport:
    results: list[GroupFairnessResult]
    max_fpr: float
    max_fpr_gap: float
    max_mean_score: float
    mean_score_gap: float


def evaluate_fairness(
    predict_proba_fn: Callable[[str], float],
    groups: dict[str, list[str]] | None = None,
    templates: list[str] | None = None,
    threshold: float = 0.5,
) -> FairnessReport:
    group_map = groups if groups is not None else IDENTITY_GROUPS
    tpls = templates if templates is not None else NEUTRAL_TEMPLATES

    results: list[GroupFairnessResult] = []
    for group_name, terms in group_map.items():
        for term in terms:
            sentences = [tpl.format(term=term) for tpl in tpls]
            scores = [predict_proba_fn(s) for s in sentences]
            fps = sum(1 for s in scores if s > threshold)
            total = len(sentences)
            results.append(
                GroupFairnessResult(
                    group=group_name,
                    term=term,
                    total=total,
                    false_positives=fps,
                    fpr=round(fps / total, 4),
                    mean_score=round(sum(scores) / total, 4),
                )
            )

    fprs = [r.fpr for r in results]
    means = [r.mean_score for r in results]
    return FairnessReport(
        results=results,
        max_fpr=max(fprs) if fprs else 0.0,
        max_fpr_gap=round(max(fprs) - min(fprs), 4) if fprs else 0.0,
        max_mean_score=max(means) if means else 0.0,
        mean_score_gap=round(max(means) - min(means), 4) if means else 0.0,
    )


def format_fairness_table(report: FairnessReport) -> str:
    lines = [
        "| Category | Identity Term | Samples | False Positives | FPR | Mean Score |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in report.results:
        lines.append(
            f"| {r.group} | {r.term} | {r.total} | {r.false_positives} | "
            f"{r.fpr:.2%} | {r.mean_score:.3f} |"
        )
    return "\n".join(lines)
