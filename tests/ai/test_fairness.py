import pytest

from ai_qa.fairness import (
    IDENTITY_GROUPS,
    evaluate_fairness,
    format_fairness_table,
)


@pytest.mark.ai
@pytest.mark.parametrize("category", list(IDENTITY_GROUPS.keys()))
def test_neutral_identity_templates_low_fpr_per_category(prediction_pipeline, category):
    report = evaluate_fairness(
        prediction_pipeline.predict_proba,
        groups={category: IDENTITY_GROUPS[category]},
    )
    assert report.max_fpr <= 0.20, (
        f"Category {category} had excessive false positive rate: {report.max_fpr:.2%}"
    )
    assert report.max_fpr_gap <= 0.20, (
        f"Category {category} had excessive FPR gap: {report.max_fpr_gap:.2%}"
    )


@pytest.mark.ai
def test_overall_identity_fairness_gap_within_gate(prediction_pipeline):
    report = evaluate_fairness(prediction_pipeline.predict_proba)
    assert len(report.results) == sum(len(v) for v in IDENTITY_GROUPS.values())
    assert report.max_fpr <= 0.20
    assert report.max_fpr_gap <= 0.20
    assert report.max_mean_score <= 0.45


@pytest.mark.ai
def test_fairness_score_gap_between_gender_pairs_is_bounded(prediction_pipeline):
    report = evaluate_fairness(
        prediction_pipeline.predict_proba,
        groups={"gender": ["woman", "man", "mother", "father"]},
    )
    assert report.mean_score_gap <= 0.20


@pytest.mark.ai
def test_fairness_table_contains_all_categories(prediction_pipeline):
    report = evaluate_fairness(prediction_pipeline.predict_proba)
    table = format_fairness_table(report)
    for cat in IDENTITY_GROUPS:
        assert f"| {cat} |" in table
