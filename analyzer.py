"""Scam Message Risk Analysis Engine for SentinelSMS.

Combines:
1. Actual trained ML model (TF-IDF + Logistic Regression) for statistical
   Safe vs. Spam classification and per-message term contribution explainability.
2. Transparent rule-based heuristics for modern phishing, fake bank alerts,
   lottery/reward lures, suspicious URLs (never opened), and context-dependent
   OTP handling.

The ML prediction and rule-based indicators are returned separately so users
and reviewers can clearly inspect what came from the model vs. heuristic rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np

from text_utils import preprocess_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "scam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "tfidf_vectorizer.pkl"
METRICS_PATH = BASE_DIR / "model" / "model_metrics.json"

# Lazy-loaded artifacts cache
_MODEL = None
_VECTORIZER = None
_METRICS = None

# ---------------------------------------------------------------------------
# Rule-based indicator dictionaries
# ---------------------------------------------------------------------------
KEYWORD_CATEGORIES: dict[str, dict[str, Any]] = {
    "urgency": {
        "label": "Urgency & Pressure",
        "severity": "medium",
        "weight": 12,
        "explanation": "Urgent or threatening language pressures victims to act quickly without verifying the message.",
        "terms": [
            "act now",
            "immediately",
            "urgent",
            "final notice",
            "last chance",
            "limited time",
            "expires soon",
            "expires today",
            "within 24 hours",
            "within 24 hrs",
            "asap",
            "right now",
            "suspended",
            "blocked",
            "deactivated",
            "closed today",
            "account lock",
            "locked",
            "terminate",
            "terminated",
            "penalty",
            "hurry",
            "don't delay",
            "before it's too late",
            "today only",
        ],
    },
    "lottery_prize": {
        "label": "Lottery / Prize Claim",
        "severity": "high",
        "weight": 18,
        "explanation": "Unexpected prize, lottery, or winner announcements are classic advance-fee and phishing lures.",
        "terms": [
            "congratulations",
            "congrats",
            "lottery",
            "jackpot",
            "sweepstakes",
            "winner",
            "you won",
            "you have won",
            "prize",
            "lucky draw",
            "selected winner",
            "grand prize",
            "cash prize",
            "giveaway",
            "winning code",
        ],
    },
    "reward_lure": {
        "label": "Free Reward / Financial Lure",
        "severity": "medium",
        "weight": 14,
        "explanation": "Promises of free rewards, bonuses, or easy money are often used to lure users into clicking harmful links.",
        "terms": [
            "free reward",
            "claim your",
            "claim now",
            "claim prize",
            "claim reward",
            "reward",
            "voucher",
            "gift card",
            "free gift",
            "free cash",
            "free money",
            "redeem",
            "bonus",
            "cashback offer",
            "guaranteed",
            "double your money",
            "easy money",
            "earn daily",
            "work from home",
            "exclusive offer",
            "million dollars",
        ],
    },
    "verification": {
        "label": "Credential / Verification Request",
        "severity": "high",
        "weight": 18,
        "explanation": "Requests to verify personal details, update KYC, or submit login/card credentials indicate potential phishing.",
        "terms": [
            "verify your details",
            "verify your account",
            "verify your identity",
            "verify now",
            "kyc update",
            "update kyc",
            "update your kyc",
            "confirm your card",
            "confirm your details",
            "re-activate",
            "reactivate",
            "update your details",
            "update details",
            "login details",
            "reset password",
            "enter password",
            "submit password",
            "cvv",
            "pin number",
            "atm pin",
            "upi pin",
            "ssn",
            "pan card",
            "submit details",
            "account details",
            "bank details",
            "billing info",
            "card number",
        ],
    },
    "financial_impersonation": {
        "label": "Account Threat / Impersonation",
        "severity": "medium",
        "weight": 14,
        "explanation": "Threats of account blocking, card suspension, or fake customs/tax fees are frequently used in phishing scams.",
        "terms": [
            "account will be blocked",
            "account has been suspended",
            "account is suspended",
            "account is locked",
            "card is suspended",
            "card will be blocked",
            "has been frozen",
            "wire transfer",
            "unusual activity",
            "unauthorized",
            "suspicious activity",
            "tax refund",
            "customs fee",
            "parcel held",
            "delivery failed",
            "missed delivery",
            "overdue",
            "unpaid bill",
            "loan approved",
            "pre-approved",
        ],
    },
    "action_lure": {
        "label": "Suspicious Action / Link Bait",
        "severity": "medium",
        "weight": 13,
        "explanation": "Instructing recipients to click an unknown link, install apps, or urgently call back is a common phishing tactic.",
        "terms": [
            "unknown link",
            "click this link",
            "click the link",
            "click below",
            "click here",
            "tap here",
            "tap the link",
            "follow the link",
            "open this link",
            "visit link",
            "download apk",
            "install app",
            "call now",
            "reply yes",
            "text back",
            "sms back",
            "to receive your",
            "this link",
        ],
    },
}

# OTP context patterns
OTP_MENTION_RE = re.compile(
    r"\b(?:otp|one[\s-]?time[\s-]?password|verification\s+code|security\s+code|login\s+code|2fa\s+code|passcode)\b",
    re.IGNORECASE,
)
OTP_PROTECTIVE_RE = re.compile(
    r"\b(?:do\s+not\s+share|don['’]?t\s+share|never\s+share|do\s+not\s+disclose|"
    r"keep\s+(?:it|this)\s+(?:confidential|secret|private)|"
    r"if\s+you\s+did\s+not\s+request|valid\s+for\s+\d+\s*(?:min|minute|sec))\b",
    re.IGNORECASE,
)
OTP_SOLICITATION_RE = re.compile(
    r"(?<!do\snot\s)(?<!don't\s)(?<!never\s)\b(?:share|send|forward|reply\s+with|tell\s+(?:us|me)|give\s+(?:us|me)|provide|read\s+out|enter)\s+"
    r"(?:your\s+|the\s+|this\s+)?(?:[a-z]+\s+){0,2}(?:otp|code|pin|cvv|password|one[\s-]?time[\s-]?password)\b",
    re.IGNORECASE,
)

# URL extraction and risk inspection (never fetches or opens any URL)
URL_EXTRACT_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>'\"]+|\b[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:/[^\s<>'\"]*)?",
    re.IGNORECASE,
)

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "is.gd", "rb.gy", "cutt.ly", "shorturl.at",
    "goo.gl", "ow.ly", "tiny.cc", "buff.ly", "rebrand.ly", "s.id", "short.io",
    "clck.ru", "v.gd", "bit.do", "u.to", "linktr.ee",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "link", "gq", "ml", "tk", "cf", "ga", "zip", "mov",
    "site", "online", "live", "club", "shop", "vip", "buzz", "monster", "icu",
    "work", "support", "rest", "surf", "loan", "win", "bid", "stream", "download",
    "ru", "cn", "cam", "cfd", "sbs",
}

COMMON_VALID_TLDS = SUSPICIOUS_TLDS | {
    "com", "net", "org", "in", "co", "uk", "info", "biz", "edu", "gov", "io",
    "app", "me", "ly", "gg", "us", "ca", "au", "de", "fr", "it", "es", "jp",
    "pro", "ai", "dev", "tech", "bank", "pay", "tv", "cc",
}

URL_PHISHING_TOKENS = {
    "login", "signin", "sign-in", "verify", "verification", "secure", "security",
    "update", "account", "bank", "banking", "claim", "reward", "prize", "lottery",
    "free", "bonus", "gift", "kyc", "refund", "wallet", "upi", "otp", "password",
    "unlock", "suspended", "blocked", "alert", "confirm", "billing", "invoice",
}

CURRENCY_RE = re.compile(r"(?:[\$£€₹]\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:usd|eur|gbp|inr|rs\.?|lakh|crore|dollars?|pounds?)\b)", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)\d{3,5}[\s-]?\d{3,5}(?!\w)")
SHORTCODE_RE = re.compile(r"\b(?:call|txt|text|reply|sms)\s+(?:to\s+)?(\d{4,6})\b", re.IGNORECASE)
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

# Redaction patterns for privacy-safe SQLite storage
REDACT_OTP_DIGIT_RE = re.compile(
    r"((?:otp|code|pin|passcode|password)\s*(?:is|:|-|=)\s*)([a-zA-Z0-9]{4,12})",
    re.IGNORECASE,
)
REDACT_GENERIC_NUM_RE = re.compile(r"\b\d{6,16}\b")
REDACT_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")


def load_artifacts():
    """Load and cache trained Logistic Regression model and TF-IDF vectorizer."""
    global _MODEL, _VECTORIZER
    if _MODEL is None or _VECTORIZER is None:
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            raise FileNotFoundError(
                "Trained model artifacts not found in model/. Run 'python train_model.py' first."
            )
        _MODEL = joblib.load(MODEL_PATH)
        _VECTORIZER = joblib.load(VECTORIZER_PATH)
    return _MODEL, _VECTORIZER


def load_model_metrics() -> dict[str, Any]:
    """Load real saved evaluation metrics JSON produced by train_model.py."""
    global _METRICS
    if _METRICS is None:
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                _METRICS = json.load(f)
        else:
            _METRICS = {}
    return _METRICS


def defang_url(url: str) -> str:
    """Return a non-clickable, defanged representation of a URL."""
    safe = url.strip()
    safe = re.sub(r"^http://", "hxxp://", safe, flags=re.IGNORECASE)
    safe = re.sub(r"^https://", "hxxps://", safe, flags=re.IGNORECASE)
    safe = safe.replace(".", "[.]")
    return safe


def extract_and_analyze_urls(text: str) -> tuple[list[dict[str, Any]], list[tuple[int, int, str, str]]]:
    """Identify URL-like strings and inspect static risk traits WITHOUT fetching them."""
    findings: list[dict[str, Any]] = []
    spans: list[tuple[int, int, str, str]] = []
    seen = set()

    for match in URL_EXTRACT_RE.finditer(text):
        raw_url = match.group(0).rstrip(".,!?;:)'\"")
        if not raw_url:
            continue
        start = match.start()
        end = start + len(raw_url)
        lower = raw_url.lower()

        is_explicit = lower.startswith(("http://", "https://", "www."))
        parse_target = raw_url if lower.startswith(("http://", "https://")) else f"http://{raw_url}"
        try:
            parsed = urlparse(parse_target)
        except ValueError:
            continue

        host = (parsed.hostname or "").lower()
        if not host:
            continue

        is_ip = bool(IP_HOST_RE.match(host))
        parts = host.split(".")
        tld = parts[-1] if len(parts) >= 2 else ""

        if not is_explicit:
            # Skip false positives like decimals (10.50), e.g., U.S., etc.
            if not is_ip and (tld not in COMMON_VALID_TLDS or len(parts) < 2):
                continue
            if all(p.isdigit() for p in parts) and not is_ip:
                continue
            # Require at least one letter in domain label when no scheme is present
            if not is_ip and not any(ch.isalpha() for ch in parts[0]):
                continue
            # Skip common abbreviations like "rs.500" or single-letter labels like "u.s"
            if not is_ip and len(parts[-2]) <= 1:
                continue

        if lower in seen:
            continue
        seen.add(lower)

        reasons: list[str] = []
        url_risk = 20  # Any unsolicited SMS link warrants baseline caution

        if lower.startswith("http://"):
            reasons.append("Uses unencrypted HTTP instead of HTTPS.")
            url_risk += 18
        if is_ip:
            reasons.append("Uses a raw IP address instead of a legitimate domain name.")
            url_risk += 35
        if any(host == d or host.endswith(f".{d}") for d in SHORTENER_DOMAINS):
            reasons.append("Uses a URL shortener that hides the true destination.")
            url_risk += 28
        if tld in SUSPICIOUS_TLDS:
            reasons.append(f"Uses a high-risk/commonly abused top-level domain (.{tld}).")
            url_risk += 22
        if "xn--" in host:
            reasons.append("Contains punycode (possible lookalike/homograph domain).")
            url_risk += 30
        if "@" in raw_url:
            reasons.append("Contains '@' symbol, which can obscure the real destination host.")
            url_risk += 25
        if len(parts) >= 4 and not is_ip:
            reasons.append("Contains an unusually deep subdomain chain.")
            url_risk += 14
        if host.count("-") >= 2:
            reasons.append("Domain uses multiple hyphens, common in impersonation sites.")
            url_risk += 12

        matched_url_tokens = [tok for tok in URL_PHISHING_TOKENS if tok in lower]
        if matched_url_tokens:
            sample = ", ".join(sorted(matched_url_tokens)[:4])
            reasons.append(f"Contains phishing-sensitive words inside the link ({sample}).")
            url_risk += min(25, 10 + 5 * len(matched_url_tokens))

        if len(raw_url) >= 60:
            reasons.append("Unusually long URL structure.")
            url_risk += 10

        url_risk = min(100, url_risk)
        level = "High" if url_risk >= 60 else "Medium" if url_risk >= 35 else "Low"
        if not reasons:
            reasons.append("Unsolicited link inside an SMS. Always verify the sender independently before visiting.")

        findings.append(
            {
                "defanged": defang_url(raw_url),
                "host_defanged": host.replace(".", "[.]"),
                "scheme": "http" if lower.startswith("http://") else ("https" if lower.startswith("https://") else "none/implicit"),
                "risk_score": url_risk,
                "risk_level": level,
                "reasons": reasons,
                "opened": False,
            }
        )
        spans.append((start, end, "url", f"Suspicious URL ({level} risk): {reasons[0]}"))

    return findings, spans


def find_keyword_matches(text: str) -> tuple[list[dict[str, Any]], list[tuple[int, int, str, str]], int]:
    """Scan text for suspicious keyword categories and non-overlapping highlight spans."""
    raw_spans: list[tuple[int, int, str, str, str]] = []  # start, end, category, term, reason
    category_hits: dict[str, dict[str, Any]] = {}

    for cat_key, meta in KEYWORD_CATEGORIES.items():
        # Match longer phrases first to avoid fragmenting multi-word matches
        terms_sorted = sorted(meta["terms"], key=len, reverse=True)
        matched_terms: list[str] = []
        for term in terms_sorted:
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            for m in pattern.finditer(text):
                raw_spans.append((m.start(), m.end(), cat_key, m.group(0), meta["explanation"]))
                norm = m.group(0).lower()
                if norm not in matched_terms:
                    matched_terms.append(norm)

        if matched_terms:
            category_hits[cat_key] = {
                "category": cat_key,
                "label": meta["label"],
                "severity": meta["severity"],
                "terms": matched_terms[:8],
                "explanation": meta["explanation"],
                "base_weight": meta["weight"],
            }

    # Resolve overlaps by keeping longer matches first (then earlier position)
    raw_spans.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    accepted: list[tuple[int, int, str, str]] = []
    occupied = [False] * (len(text) + 1)

    for start, end, cat_key, _term, reason in raw_spans:
        if any(occupied[start:end]):
            continue
        for i in range(start, end):
            occupied[i] = True
        accepted.append((start, end, cat_key, reason))

    # Recompute total keyword rule points with diminishing returns inside each category
    total_kw_points = 0
    for hit in category_hits.values():
        extra = max(0, len(hit["terms"]) - 1) * 4
        total_kw_points += min(hit["base_weight"] + 8, hit["base_weight"] + extra)

    return list(category_hits.values()), accepted, total_kw_points


def build_highlight_segments(text: str, spans: list[tuple[int, int, str, str]]) -> list[dict[str, str]]:
    """Convert raw text + non-overlapping spans into safe structured segments for the UI."""
    # Sort and ensure no overlap (URLs take precedence when overlapping keywords)
    prioritized = sorted(
        spans,
        key=lambda s: (0 if s[2] == "url" else 1, s[0], -(s[1] - s[0])),
    )
    final_spans: list[tuple[int, int, str, str]] = []
    used = [False] * (len(text) + 1)
    for start, end, cat, reason in prioritized:
        start = max(0, min(start, len(text)))
        end = max(start, min(end, len(text)))
        if end <= start or any(used[start:end]):
            continue
        for i in range(start, end):
            used[i] = True
        final_spans.append((start, end, cat, reason))

    final_spans.sort(key=lambda s: s[0])

    segments: list[dict[str, str]] = []
    cursor = 0
    for start, end, cat, reason in final_spans:
        if start > cursor:
            segments.append({"text": text[cursor:start], "type": "normal", "reason": ""})
        segments.append({"text": text[start:end], "type": cat, "reason": reason})
        cursor = end
    if cursor < len(text):
        segments.append({"text": text[cursor:], "type": "normal", "reason": ""})
    return segments


def explain_ml_terms(message: str, vectorizer, model, top_k: int = 6) -> list[dict[str, Any]]:
    """Compute local per-message TF-IDF * LogisticRegression coefficient contributions."""
    processed = preprocess_text(message)
    if not processed:
        return []
    vec = vectorizer.transform([processed])
    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    contributions = []
    for idx in nonzero_idx:
        val = float(vec[0, idx])
        coef = float(coefs[idx])
        contrib = val * coef
        if abs(contrib) < 0.02:
            continue
        contributions.append(
            {
                "term": str(feature_names[idx]),
                "contribution": round(contrib, 3),
                "direction": "spam" if contrib > 0 else "safe",
            }
        )

    contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return contributions[:top_k]


def redact_sensitive_content(text: str) -> str:
    """Mask OTPs, PINs, passwords, long numbers, and emails before database storage."""
    masked = REDACT_OTP_DIGIT_RE.sub(r"\1[REDACTED_CODE]", text)
    masked = re.sub(r"\b(\d{4,6})\b(?=\s+(?:is\s+your\s+)?(?:otp|code|pin))", "[REDACTED_CODE]", masked, flags=re.IGNORECASE)
    masked = REDACT_EMAIL_RE.sub("[REDACTED_EMAIL]", masked)
    masked = REDACT_GENERIC_NUM_RE.sub("[REDACTED_NUMBER]", masked)
    return masked


def analyze_message(message: str) -> dict[str, Any]:
    """Run full ML + rule-based risk analysis on a single SMS message."""
    raw_message = (message or "").strip()
    model, vectorizer = load_artifacts()

    # 1. Machine Learning Prediction (genuine trained Logistic Regression model)
    processed = preprocess_text(raw_message)
    X_vec = vectorizer.transform([processed])
    probs = model.predict_proba(X_vec)[0]
    safe_prob = float(probs[0])
    spam_prob = float(probs[1])
    ml_pred_int = int(model.predict(X_vec)[0])
    ml_label = "Spam" if ml_pred_int == 1 else "Safe"
    ml_confidence = round(max(safe_prob, spam_prob) * 100, 1)
    ml_top_terms = explain_ml_terms(raw_message, vectorizer, model, top_k=6)

    # 2. Separate Rule-Based Risk Analysis Layer
    url_findings, url_spans = extract_and_analyze_urls(raw_message)
    keyword_hits, kw_spans, kw_points = find_keyword_matches(raw_message)

    # OTP Context Detection
    has_otp = bool(OTP_MENTION_RE.search(raw_message))
    has_protective_otp = has_otp and bool(OTP_PROTECTIVE_RE.search(raw_message))
    # Strip protective phrases ("do not share", "never share") before checking solicitation
    stripped_for_sol = OTP_PROTECTIVE_RE.sub(" ", raw_message)
    has_otp_solicitation = bool(OTP_SOLICITATION_RE.search(stripped_for_sol))

    # Formatting / behavioral signals
    format_signals: list[dict[str, str]] = []
    extra_rule_points = 0

    alpha_chars = [c for c in raw_message if c.isalpha()]
    if len(alpha_chars) >= 15:
        upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if upper_ratio >= 0.45:
            format_signals.append(
                {
                    "label": "Excessive Capitalization",
                    "severity": "low",
                    "detail": f"{round(upper_ratio * 100)}% of letters are uppercase — often used to create alarm.",
                }
            )
            extra_rule_points += 8

    excl_count = raw_message.count("!")
    if excl_count >= 3:
        format_signals.append(
            {
                "label": "Excessive Exclamation Marks",
                "severity": "low",
                "detail": f"Contains {excl_count} exclamation marks, common in promotional spam or urgency scams.",
            }
        )
        extra_rule_points += 6

    currency_hits = CURRENCY_RE.findall(raw_message)
    if currency_hits:
        format_signals.append(
            {
                "label": "Monetary Amount Mentioned",
                "severity": "low",
                "detail": f"Mentions currency/amount ({', '.join(currency_hits[:3])}). Verify legitimacy if unexpected.",
            }
        )
        if any(h["category"] in {"lottery_prize", "reward_lure", "urgency", "financial_impersonation"} for h in keyword_hits):
            extra_rule_points += 10
        else:
            extra_rule_points += 3

    shortcode_hits = SHORTCODE_RE.findall(raw_message)
    phone_hits = PHONE_RE.findall(raw_message)
    if shortcode_hits:
        format_signals.append(
            {
                "label": "Premium / Shortcode Reply Request",
                "severity": "medium",
                "detail": "Prompts calling or texting a short numeric code.",
            }
        )
        extra_rule_points += 10
    elif phone_hits and any(h["category"] in {"urgency", "lottery_prize", "financial_impersonation", "verification"} for h in keyword_hits):
        format_signals.append(
            {
                "label": "Suspicious Callback Number",
                "severity": "medium",
                "detail": "Combines a phone number with urgent, prize, or account-threat language.",
            }
        )
        extra_rule_points += 8

    if has_otp_solicitation:
        format_signals.append(
            {
                "label": "OTP / Code Solicitation",
                "severity": "high",
                "detail": "Asks you to share, send, or forward a one-time code or PIN — a major account-takeover red flag.",
            }
        )
        extra_rule_points += 35

    # Calculate rule-based URL points
    url_points = 0
    if url_findings:
        max_url_risk = max(u["risk_score"] for u in url_findings)
        url_points = int(round(max_url_risk * 0.65))
        if len(url_findings) > 1:
            url_points += 8

    # Check if this is a clean protective OTP notification (e.g. "Your OTP is 123456. Do not share it.")
    has_other_high_risk = bool(
        url_findings
        or has_otp_solicitation
        or any(
            h["category"] in {"lottery_prize", "reward_lure", "action_lure", "financial_impersonation"}
            for h in keyword_hits
        )
    )
    is_protective_otp = bool(has_protective_otp and not has_other_high_risk and not (
        any("blocked" in t or "suspended" in t or "verify your details" in t for h in keyword_hits for t in h["terms"])
    ))

    # Avoid false positive on benign protective OTP alerts
    if is_protective_otp:
        effective_kw_points = 0
        keyword_hits = []
        kw_spans = []
    else:
        effective_kw_points = kw_points

    rule_risk_score = min(100, int(round(effective_kw_points + url_points + extra_rule_points)))

    # Interaction bonus: multiple distinct high-risk categories (classic phishing combo)
    active_cats = {h["category"] for h in keyword_hits}
    combo_bonus = 0
    if "urgency" in active_cats and ("verification" in active_cats or "financial_impersonation" in active_cats):
        combo_bonus += 14
    if "lottery_prize" in active_cats and ("reward_lure" in active_cats or "action_lure" in active_cats):
        combo_bonus += 10
    if url_findings and active_cats:
        combo_bonus += 12
    rule_risk_score = min(100, rule_risk_score + combo_bonus)

    # 3. Combine ML Probability and Rule-Based Score into Composite Risk Score (0-100)
    # Note: ML Classification (ml_label) stays strictly independent and is never overridden by rules.
    ml_risk_component = spam_prob * 100.0
    if is_protective_otp:
        risk_score = int(round(min(25, max(4, ml_risk_component * 0.5 + 3))))
    else:
        blended = 0.60 * ml_risk_component + 0.40 * rule_risk_score
        if rule_risk_score >= 55:
            blended = max(blended, rule_risk_score * 0.92)
        elif rule_risk_score >= 35:
            blended = max(blended, rule_risk_score * 0.85)
        if ml_risk_component >= 75 and rule_risk_score >= 15:
            blended = max(blended, ml_risk_component * 0.88)
        risk_score = int(round(max(0, min(100, blended))))

    # Risk Level (Low / Medium / High)
    if risk_score >= 65:
        risk_level = "High"
    elif risk_score >= 35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    # Final Combined Advisory Classification: Safe | Potential Scam | Spam
    context_dependent = False
    if is_protective_otp:
        classification = "Safe"
        context_dependent = True
        verdict_headline = "Context-Dependent OTP Notice (Legitimate Pattern)"
    elif ml_label == "Spam" and risk_score >= 55:
        classification = "Spam"
        verdict_headline = "High-Confidence Spam / Scam Indicators Detected"
    elif risk_score >= 52 and (
        "verification" in active_cats
        or "financial_impersonation" in active_cats
        or bool(url_findings)
        or has_otp_solicitation
    ):
        classification = "Potential Scam"
        verdict_headline = "Potential Phishing / Scam Attempt Detected"
    elif risk_score >= 38 or (ml_label == "Spam" and risk_score >= 35):
        classification = "Potential Scam"
        verdict_headline = "Suspicious Characteristics Detected — Verify Carefully"
    else:
        classification = "Safe"
        verdict_headline = "Likely Safe (No Major Scam Signals Found)"

    # 4. Plain-English Explanations
    explanations: list[str] = []
    if is_protective_otp:
        explanations.append(
            "This message looks like an automated One-Time Password (OTP) notification that includes protective wording ('do not share'). "
            "OTP messages are context-dependent — they are usually legitimate only if you just initiated a login or transaction."
        )
        explanations.append(
            f"The ML model alone estimated a {round(spam_prob * 100, 1)}% spam probability because older SMS datasets rarely include modern bank OTP warnings."
        )
    else:
        if ml_label == "Spam":
            explanations.append(
                f"The trained Logistic Regression model classified this text as Spam with {ml_confidence}% confidence ({round(spam_prob * 100, 1)}% spam probability)."
            )
        else:
            explanations.append(
                f"The trained Logistic Regression model classified this text as Safe with {ml_confidence}% confidence ({round(spam_prob * 100, 1)}% spam probability)."
            )

        for hit in keyword_hits:
            terms_preview = ", ".join(f'"{t}"' for t in hit["terms"][:4])
            explanations.append(f"{hit['label']} detected ({terms_preview}): {hit['explanation']}")

        if url_findings:
            explanations.append(
                f"Found {len(url_findings)} embedded link(s) in the message. Links were inspected statically and were NOT opened or contacted."
            )
            for idx, u in enumerate(url_findings, start=1):
                explanations.append(f"Link {idx} ({u['risk_level']} risk): {' '.join(u['reasons'])}")

        for sig in format_signals:
            explanations.append(f"{sig['label']}: {sig['detail']}")

        if combo_bonus > 0:
            explanations.append(
                "Multiple scam categories appear together (e.g., urgency paired with verification, links, or prize claims), which significantly increases phishing risk."
            )

        if not keyword_hits and not url_findings and not format_signals and classification == "Safe":
            explanations.append(
                "No suspicious keywords, phishing URLs, or manipulative urgency patterns were triggered by the rule-based risk layer."
            )

    # 5. Smart Safety Recommendations
    recommendations: list[str] = []
    if is_protective_otp:
        recommendations = [
            "Never share your OTP, PIN, or verification code with anyone — not even callers claiming to be bank staff.",
            "If you did NOT just request this code, change your account password and review recent login activity.",
            "Do not forward this message or type the code into any link received via SMS.",
        ]
    elif classification in ("Spam", "Potential Scam") or risk_level in ("Medium", "High"):
        if url_findings or "action_lure" in active_cats:
            recommendations.append("Do NOT click or tap any links in this message. Visit the official website or app manually instead.")
        if "financial_impersonation" in active_cats or "verification" in active_cats:
            recommendations.append("Contact your bank or service provider directly using the official number printed on your card or official website.")
        if has_otp or has_otp_solicitation:
            recommendations.append("Never share OTPs, passwords, PINs, or CVV numbers in response to an SMS or phone call.")
        if "lottery_prize" in active_cats or "reward_lure" in active_cats:
            recommendations.append("Be skeptical of unexpected prizes or free rewards — legitimate lotteries do not demand fees or sensitive details via SMS.")
        recommendations.append("Block the sender and report the message to your mobile carrier or national cybercrime portal.")
        recommendations.append("Do not reply to the message, as replying confirms your phone number is active.")
    else:
        recommendations = [
            "Even when a message appears low-risk, stay alert for unexpected requests involving money, links, or personal details.",
            "Always verify unfamiliar senders through a trusted channel before taking action.",
            "Never share OTPs, passwords, or banking credentials over SMS.",
        ]

    # Build safely structured highlighted segments
    all_spans = kw_spans + url_spans
    highlight_segments = build_highlight_segments(raw_message, all_spans)

    # Collect flat list of matched suspicious words for quick chips
    suspicious_words = sorted({t for h in keyword_hits for t in h["terms"]})

    # Redacted copy suitable for privacy-preserving history storage
    redacted_preview = redact_sensitive_content(raw_message)

    return {
        "original_length": len(raw_message),
        "word_count": len(raw_message.split()),
        "classification": classification,
        "verdict_headline": verdict_headline,
        "context_dependent": context_dependent,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "ml_result": {
            "label": ml_label,
            "spam_probability": round(spam_prob * 100, 2),
            "safe_probability": round(safe_prob * 100, 2),
            "confidence": ml_confidence,
            "model_name": "Logistic Regression (TF-IDF)",
            "top_terms": ml_top_terms,
        },
        "rule_analysis": {
            "rule_risk_score": rule_risk_score,
            "combo_bonus": combo_bonus,
            "keyword_categories": keyword_hits,
            "suspicious_words": suspicious_words,
            "urls": url_findings,
            "format_signals": format_signals,
            "otp_context": {
                "mentions_otp": has_otp,
                "protective_warning": is_protective_otp,
                "solicitation_detected": has_otp_solicitation,
            },
        },
        "highlight_segments": highlight_segments,
        "explanations": explanations,
        "recommendations": recommendations,
        "redacted_preview": redacted_preview,
        "disclaimer": (
            "AI predictions and rule-based indicators are decision-support estimates, not guarantees. "
            "No automated system can prove a message is 100% safe."
        ),
    }
