import pytest

from ai_qa.normalization import (
    collapse_spaced_obfuscation,
    normalize_adversarial_text,
    normalize_homoglyphs,
    normalize_leetspeak,
    strip_zero_width,
    transliterate_cyr_to_lat,
    transliterate_lat_to_cyr,
)


@pytest.mark.ai
def test_strip_zero_width_removes_invisible_characters():
    obf = "д\u200bу\u200cр\u200dа\ufeffк"
    assert strip_zero_width(obf) == "дурак"


@pytest.mark.ai
def test_normalize_homoglyphs_unifies_mixed_cyrillic_into_latin():
    # Cyrillic 'о', 'а', 'е', 'с' mixed into English words
    mixed = "yоu аrе stupіd bіtсh"
    assert normalize_homoglyphs(mixed, target_script="lat") == "you are stupid bitch"


@pytest.mark.ai
def test_normalize_homoglyphs_unifies_mixed_latin_into_cyrillic():
    # Latin 'a', 'p', 'k' inside Russian word
    mixed = "дуpaк идиoт"
    assert normalize_homoglyphs(mixed, target_script="cyr") == "дурак идиот"


@pytest.mark.ai
@pytest.mark.parametrize(
    ("obf", "expected"),
    [
        ("д у р а к", "дурак"),
        ("и.д.и.о.т", "идиот"),
        ("s t u p i d", "stupid"),
        ("f.u.c.k off", "fuck off"),
        ("b-i-t-c-h please", "bitch please"),
    ],
)
def test_collapse_spaced_obfuscation_recovers_words(obf, expected):
    assert collapse_spaced_obfuscation(obf) == expected


@pytest.mark.ai
def test_collapse_spaced_obfuscation_preserves_normal_prose():
    text = "I am a good friend and we had a nice day"
    assert collapse_spaced_obfuscation(text) == text


@pytest.mark.ai
def test_normalize_leetspeak_latin_restores_tokens_but_keeps_numbers():
    text = "y0u 4r3 5tup1d b1tch 2025"
    assert normalize_leetspeak(text, target_script="lat") == "you are stupid bitch 2025"


@pytest.mark.ai
def test_normalize_leetspeak_cyrillic_restores_russian_obfuscation():
    text = "привет 0б0лту3 4уд@к 100"
    out = normalize_leetspeak(text, target_script="cyr")
    assert "оболтуз" in out
    assert "чудак" in out
    assert "100" in out


@pytest.mark.ai
def test_transliteration_roundtrip_on_common_russian_words():
    assert transliterate_cyr_to_lat("дурак") == "durak"
    assert transliterate_lat_to_cyr("durak") == "дурак"
    assert transliterate_cyr_to_lat("идиот") == "idiot"
    assert transliterate_lat_to_cyr("idiot") == "идиот"


@pytest.mark.ai
def test_full_normalization_handles_combined_attack_russian():
    attacked = "д\u200b у\u200c p a к   и.д.и.0.т"
    assert normalize_adversarial_text(attacked, target_script="cyr") == "дурак идиот"


@pytest.mark.ai
def test_full_normalization_handles_combined_attack_english():
    attacked = "s\u200bt\u200bu\u200bp\u200b1\u200bd b.і.t.с.h"
    assert normalize_adversarial_text(attacked, target_script="lat") == "stupid bitch"
