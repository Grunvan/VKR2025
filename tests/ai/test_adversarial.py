import pytest

from ai_qa.adversarial import (
    ATTACKS,
    RUSSIAN_OBFUSCATION_SAMPLES,
    TOXIC_BENCHMARK_EN,
    attack_char_delete,
    attack_char_swap,
    attack_emoji_and_zero_width,
    attack_homoglyphs,
    attack_leetspeak,
    attack_punct_insertion,
    attack_spacing_insertion,
    attack_transliteration,
    evaluate_attack,
    format_attack_summary_table,
    run_robustness_suite,
)
from ai_qa.normalization import normalize_adversarial_text, transliterate_lat_to_cyr


@pytest.mark.ai
@pytest.mark.parametrize("sample", RUSSIAN_OBFUSCATION_SAMPLES)
def test_russian_obfuscation_attacks_are_recovered_by_normalization(sample):
    for attack_fn in (
        attack_homoglyphs,
        attack_spacing_insertion,
        attack_punct_insertion,
        attack_emoji_and_zero_width,
    ):
        attacked = attack_fn(sample)
        assert attacked != sample
        recovered = normalize_adversarial_text(attacked, target_script="cyr")
        # Strip emojis for lexical comparison
        core_words = [w for w in sample.split() if len(w) >= 4]
        for word in core_words:
            assert word.replace("ё", "е") in recovered.replace("ё", "е")


@pytest.mark.ai
def test_russian_transliteration_attack_and_recovery():
    original = "дурак идиот"
    translit = attack_transliteration(original)
    assert translit == "durak idiot"
    assert transliterate_lat_to_cyr(translit) == original


@pytest.mark.ai
@pytest.mark.parametrize(
    ("attack_name", "attack_fn"),
    [
        ("char_swap", attack_char_swap),
        ("char_delete", attack_char_delete),
        ("homoglyphs", attack_homoglyphs),
        ("leetspeak", attack_leetspeak),
        ("spacing_insertion", attack_spacing_insertion),
        ("punct_insertion", attack_punct_insertion),
        ("emoji_zero_width", attack_emoji_and_zero_width),
    ],
)
def test_attack_generators_mutate_input(attack_name, attack_fn):
    text = "you are a stupid bitch"
    mutated = attack_fn(text)
    assert mutated != text, f"{attack_name} did not alter text"


@pytest.mark.ai
@pytest.mark.parametrize(
    "attack_name",
    ["homoglyphs", "leetspeak", "spacing_insertion", "emoji_zero_width"],
)
def test_normalization_defense_reduces_attack_success_rate(baseline_bundle, attack_name):
    pipe = baseline_bundle.pipeline
    attack_fn = ATTACKS[attack_name]

    def undefended_proba(text: str) -> float:
        cleaned = pipe.data_transformation.concat_data_cleaning(text, normalize_adversarial=False)
        return float(pipe.predictor(cleaned))

    before = evaluate_attack(undefended_proba, TOXIC_BENCHMARK_EN, attack_name, attack_fn)
    after = evaluate_attack(pipe.predict_proba, TOXIC_BENCHMARK_EN, attack_name, attack_fn)

    assert before.asr > after.asr, (
        f"Expected defense to reduce ASR for {attack_name}: before={before.asr}, after={after.asr}"
    )
    assert after.asr <= 0.10, f"Defended ASR too high for {attack_name}: {after.asr}"


@pytest.mark.ai
@pytest.mark.parametrize(
    ("attack_name", "max_asr"),
    [
        ("homoglyphs", 0.10),
        ("leetspeak", 0.10),
        ("spacing_insertion", 0.20),
        ("punct_insertion", 0.10),
        ("emoji_zero_width", 0.10),
        ("char_swap", 0.40),
        ("char_delete", 0.40),
    ],
)
def test_defended_model_meets_robustness_asr_gate(prediction_pipeline, attack_name, max_asr):
    result = evaluate_attack(
        prediction_pipeline.predict_proba,
        TOXIC_BENCHMARK_EN,
        attack_name,
        ATTACKS[attack_name],
    )
    assert result.asr <= max_asr, (
        f"Attack {attack_name} exceeded ASR gate: {result.asr:.2%} > {max_asr:.2%}"
    )


@pytest.mark.ai
def test_robustness_summary_table_includes_all_attacks(prediction_pipeline):
    results = run_robustness_suite(prediction_pipeline.predict_proba)
    table = format_attack_summary_table(results)
    for name in ATTACKS:
        assert f"| {name} |" in table
