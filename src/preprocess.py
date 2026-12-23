"""Text preprocessing utilities for COSRX Feedback Pulse."""

import math
import re
from typing import Any

# Pemetaan slang Bahasa Indonesia ringan -> bentuk baku
SLANG_MAP: dict[str, str] = {
    "yg": "yang",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "tp": "tapi",
    "tpi": "tapi",
    "bgt": "banget",
    "bgtt": "banget",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "krn": "karena",
    "karna": "karena",
    "dgn": "dengan",
    "utk": "untuk",
    "bikin": "membuat",
    "jd": "jadi",
    "jdi": "jadi",
    "blm": "belum",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "sy": "saya",
    "aku": "saya",
    "ak": "saya",
    "bisa": "bisa",
    "bs": "bisa",
    "dr": "dari",
    "sm": "sama",
    "sama": "sama",
    "aja": "saja",
    "aj": "saja",
    "bener": "benar",
    "bnr": "benar",
    "emg": "memang",
    "emang": "memang",
    "pake": "pakai",
    "pke": "pakai",
    "muka": "wajah",
    "bruntusan": "bruntusan",
}

# Istilah skincare penting Bahasa Inggris yang dijaga utuh
PRESERVED_SKINCARE_TERMS: tuple[str, ...] = (
    "white cast",
    "breakout",
    "sticky",
    "jar",
    "repurchase",
    "pilling",
    "greasy",
    "soothing",
    "hydrating",
    "moisturizing",
    "sunscreen",
    "oily",
    "dry",
    "acne",
)

_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")


def _is_missing(text: Any) -> bool:
    """Return True if input is None, NaN, or empty after stripping."""
    if text is None:
        return True
    if isinstance(text, float) and math.isnan(text):
        return True
    text_str = str(text).strip()
    return text_str == "" or text_str.lower() in {"nan", "none", "null"}


def clean_text(text: Any) -> str:
    """Clean and normalize Indonesian/English skincare review text.

    Steps:
    1. Safely handle None / NaN / empty inputs by returning "".
    2. Lowercase and strip URLs and HTML tags.
    3. Collapse 3+ repeated characters (e.g., 'bagusss' -> 'bagus') while
       keeping valid double letters (e.g., 'soothing', 'sunscreen', 'pilling').
    4. Remove excessive symbols/punctuation while preserving alphanumeric words.
    5. Normalize light Indonesian slang ('yg', 'ga'/'gak', 'tp', 'bgt', 'klo', etc.)
       while preserving key English skincare terms ('white cast', 'breakout',
       'sticky', 'jar', 'repurchase', 'pilling', 'greasy').
    """
    if _is_missing(text):
        return ""

    cleaned = str(text).lower().strip()
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = _NON_ALNUM_PATTERN.sub(" ", cleaned)
    cleaned = _REPEAT_CHAR_PATTERN.sub(r"\1", cleaned)

    tokens = cleaned.split()
    normalized_tokens = [SLANG_MAP.get(tok, tok) for tok in tokens]
    cleaned = " ".join(normalized_tokens)

    return _MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()
