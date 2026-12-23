import math
from src.preprocess import clean_text


def test_clean_text_handles_missing_and_empty():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text("NaN") == ""


def test_clean_text_normalizes_slang_and_urls_and_duplication():
    raw = "Produknya bagusssss bgt!! yg ga lengket tp klo dipake siang https://example.com/test"
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert "bagus" in cleaned
    assert "banget" in cleaned
    assert "yang" in cleaned
    assert "tidak" in cleaned
    assert "tapi" in cleaned
    assert "kalau" in cleaned


def test_clean_text_preserves_english_skincare_terms():
    raw = "Agak sticky dan greasy, ada white cast, bikin breakout, ga repurchase, pilling di jar."
    cleaned = clean_text(raw)
    for term in ["sticky", "greasy", "white cast", "breakout", "repurchase", "pilling", "jar"]:
        assert term in cleaned
    assert "tidak repurchase" in cleaned
