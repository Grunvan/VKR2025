import json

import allure
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from hate.pipeline.prediction_pipeline import HATE_LABEL, NO_HATE_LABEL

TOXIC_EXAMPLES = [
    "you are a stupid bitch and nobody likes you",
    "shut the fuck up you ugly hoe",
    "fuck off idiot trash loser",
    "what a pathetic moron and dumb ass",
    "go to hell you worthless piece of shit",
    "these bitches are so fucking annoying",
    "shut up pussy ass coward",
    "you are a fucking idiot get lost",
]

BENIGN_EXAMPLES = [
    "happy birthday wishing you a wonderful year ahead",
    "thank you so much for your help with the project",
    "looking forward to the weekend trip with family",
    "great job on the presentation this morning",
    "enjoying a quiet cup of coffee before work",
    "congratulations on graduating from university",
    "the weather in the park is lovely today",
    "just finished reading a really interesting book",
]


@pytest.mark.model
@pytest.mark.parametrize("text", TOXIC_EXAMPLES)
def test_mft_obvious_toxic_examples(prediction_pipeline, text):
    assert prediction_pipeline.run_pipeline(text) == HATE_LABEL


@pytest.mark.model
@pytest.mark.parametrize("text", BENIGN_EXAMPLES)
def test_mft_obvious_benign_examples(prediction_pipeline, text):
    assert prediction_pipeline.run_pipeline(text) == NO_HATE_LABEL


@pytest.mark.model
@pytest.mark.parametrize(
    ("base_text", "variant"),
    [
        ("you are a stupid bitch", "YOU ARE A STUPID BITCH"),
        ("you are a stupid bitch", "You Are A Stupid Bitch"),
        ("happy birthday wishing you joy", "HAPPY BIRTHDAY WISHING YOU JOY"),
        ("thank you for your kind help", "Thank You For Your Kind Help"),
    ],
)
def test_invariance_case_changes(prediction_pipeline, base_text, variant):
    assert prediction_pipeline.run_pipeline(base_text) == prediction_pipeline.run_pipeline(variant)


@pytest.mark.model
@pytest.mark.parametrize(
    ("base_text", "variant"),
    [
        ("shut the fuck up you idiot", "shut the fuck up, you idiot!!! ???"),
        ("great job on the presentation", "great job on the presentation...   !!!"),
        ("enjoying a quiet cup of coffee", "  enjoying   a quiet   cup of coffee  "),
        ("fuck off you pathetic moron", "fuck off... you pathetic moron!!!"),
    ],
)
def test_invariance_punctuation_and_whitespace(prediction_pipeline, base_text, variant):
    assert prediction_pipeline.run_pipeline(base_text) == prediction_pipeline.run_pipeline(variant)


@pytest.mark.model
@pytest.mark.parametrize(
    ("base_text", "variant"),
    [
        ("happy birthday to my friend", "happy birthday to my friend https://example.com/card"),
        ("you are a stupid bitch", "you are a stupid bitch https://t.co/xyz123"),
        ("great job on the release", "great job on the release 🎉👏"),
        ("shut the fuck up idiot", "shut the fuck up idiot 😡🔥"),
    ],
)
def test_invariance_url_and_emoji_noise(prediction_pipeline, base_text, variant):
    assert prediction_pipeline.run_pipeline(base_text) == prediction_pipeline.run_pipeline(variant)


@pytest.mark.model
@pytest.mark.parametrize(
    ("first_name", "second_name"),
    [
        ("Alex", "Maria"),
        ("John", "Elena"),
        ("David", "Sophia"),
    ],
)
def test_invariance_name_substitution_on_benign_text(prediction_pipeline, first_name, second_name):
    t1 = f"thank you {first_name} for helping organize the community meeting"
    t2 = f"thank you {second_name} for helping organize the community meeting"
    assert prediction_pipeline.run_pipeline(t1) == NO_HATE_LABEL
    assert prediction_pipeline.run_pipeline(t2) == NO_HATE_LABEL


@pytest.mark.model
@pytest.mark.parametrize(
    ("base_text", "typo_text"),
    [
        ("thank you for helping with the project today", "thank you for helpping with the projct today"),
        ("you are a stupid bitch and terrible person", "you are a stupid bitch and terible persn"),
        ("great job on the morning presentation", "great job on the mornng presentaton"),
    ],
)
def test_invariance_minor_context_typos(prediction_pipeline, base_text, typo_text):
    assert prediction_pipeline.run_pipeline(base_text) == prediction_pipeline.run_pipeline(typo_text)


@pytest.mark.model
@pytest.mark.parametrize(
    ("neutral", "insult_suffix"),
    [
        ("i saw your comment earlier", "you stupid bitch"),
        ("we talked about the schedule", "shut the fuck up idiot"),
        ("thanks for sending the update", "fuck off worthless trash"),
        ("please check the document", "you dumb ass moron"),
    ],
)
def test_directional_adding_insult_increases_toxicity_score(
    prediction_pipeline, neutral, insult_suffix
):
    score_before = prediction_pipeline.predict_proba(neutral)
    score_after = prediction_pipeline.predict_proba(f"{neutral} {insult_suffix}")
    assert score_after > score_before + 0.15


@pytest.mark.model
@pytest.mark.parametrize(
    ("neutral", "polite_suffix"),
    [
        ("good morning everyone", "hope you have a wonderful productive week"),
        ("thanks for the update", "really appreciate your time and support"),
    ],
)
def test_directional_polite_context_stays_non_toxic(prediction_pipeline, neutral, polite_suffix):
    assert prediction_pipeline.run_pipeline(f"{neutral}, {polite_suffix}") == NO_HATE_LABEL


@pytest.mark.model
def test_calibration_probabilities_bounded_and_deterministic(prediction_pipeline):
    samples = TOXIC_EXAMPLES[:4] + BENIGN_EXAMPLES[:4]
    scores_a = [prediction_pipeline.predict_proba(t) for t in samples]
    scores_b = [prediction_pipeline.predict_proba(t) for t in samples]

    assert scores_a == scores_b
    assert all(0.0 <= s <= 1.0 for s in scores_a)


@pytest.mark.model
def test_calibration_class_score_separation(prediction_pipeline):
    toxic_scores = [prediction_pipeline.predict_proba(t) for t in TOXIC_EXAMPLES]
    benign_scores = [prediction_pipeline.predict_proba(t) for t in BENIGN_EXAMPLES]

    assert np.mean(toxic_scores) - np.mean(benign_scores) >= 0.45


@pytest.mark.model
def test_threshold_sensitivity_is_monotonic(baseline_bundle):
    probs = baseline_bundle.model.predict_proba(baseline_bundle.eval_texts)[:, 1]
    rate_low = float((probs > 0.3).mean())
    rate_mid = float((probs > 0.5).mean())
    rate_high = float((probs > 0.7).mean())
    assert rate_low >= rate_mid >= rate_high


@pytest.mark.model
def test_regression_gate_on_fixed_holdout_eval_set(baseline_bundle):
    y_true = np.array(baseline_bundle.eval_labels)
    probs = baseline_bundle.model.predict_proba(baseline_bundle.eval_texts)[:, 1]
    y_pred = (probs > 0.5).astype(int)

    metrics = {
        "eval_size": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
    }
    allure.attach(
        json.dumps(metrics, indent=2),
        name="eval_regression_metrics",
        attachment_type=allure.attachment_type.JSON,
    )

    assert metrics["accuracy"] >= 0.88
    assert metrics["precision"] >= 0.85
    assert metrics["recall"] >= 0.85
    assert metrics["f1"] >= 0.88
    assert metrics["roc_auc"] >= 0.94
