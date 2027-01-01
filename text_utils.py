"""Shared text preprocessing utilities for training and inference.

Keeping preprocessing identical between `train_model.py` and `app.py` prevents
training-serving skew and guarantees reproducible predictions.
"""

from __future__ import annotations

import re

# Regex patterns used for text normalization during ML vectorization.
URL_PATTERN = re.compile(
    r"(?:https?://|www\.)\S+|\b[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:/\S*)?",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
CURRENCY_PATTERN = re.compile(r"(?:[\$£€₹]+|\b(?:rs\.?|inr|usd|eur|gbp)\b)", re.IGNORECASE)
COMMA_IN_NUMBER_PATTERN = re.compile(r"(?<=\d),(?=\d)")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d[\d\s\-()]{7,}\d)\b")
LONG_NUMBER_PATTERN = re.compile(r"\b\d{4,}\b")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s_]")
WHITESPACE_PATTERN = re.compile(r"\s+")

TLD_WHITELIST = {
    "com", "net", "org", "in", "co", "uk", "info", "biz", "xyz", "top", "site",
    "online", "live", "club", "link", "click", "shop", "vip", "pro", "app", "io",
    "me", "ly", "gg", "tk", "ml", "ga", "cf", "gq", "edu", "gov", "bank", "pay",
    "zip", "mov", "ru", "cn", "us", "ca", "au", "de", "fr", "it", "es", "jp",
}


def _replace_url(match: re.Match[str]) -> str:
    """Replace URL-like strings with a placeholder token only if they look real."""
    raw = match.group(0).rstrip(".,!?;:)'\"")
    lower = raw.lower()
    if lower.startswith(("http://", "https://", "www.")):
        return " urltoken "
    parts = lower.split("/")[0].split(".")
    tld = parts[-1] if parts else ""
    if tld in TLD_WHITELIST and any(c.isalpha() for c in parts[0]):
        return " urltoken "
    return raw


def preprocess_text(text: str) -> str:
    """Normalize SMS text for TF-IDF feature extraction.

    Preserves negation and transactional context words (e.g., 'do', 'not', 'never',
    'credited', 'successful', 'share') while normalizing URLs, emails, currency,
    phone numbers, and multi-digit codes/amounts.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.strip().lower()
    cleaned = URL_PATTERN.sub(_replace_url, cleaned)
    cleaned = EMAIL_PATTERN.sub(" emailtoken ", cleaned)
    cleaned = COMMA_IN_NUMBER_PATTERN.sub("", cleaned)
    cleaned = CURRENCY_PATTERN.sub(" currencytoken ", cleaned)
    cleaned = PHONE_PATTERN.sub(" phonetoken ", cleaned)
    cleaned = LONG_NUMBER_PATTERN.sub(" numtoken ", cleaned)
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned
