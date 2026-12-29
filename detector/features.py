"""Email URL, keyword, sender, and textual feature extraction."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

URL_REGEX = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
IP_HOST_REGEX = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

URL_SHORTENERS: frozenset[str] = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy",
})

SUSPICIOUS_TLDS: tuple[str, ...] = (
    ".xyz", ".tk", ".top", ".click", ".ru", ".ml", ".ga", ".cf", ".gq", ".buzz", ".work",
)

URGENT_KEYWORDS: tuple[str, ...] = (
    "urgent", "immediately", "suspended", "locked", "expires", "expire", "final notice",
    "action required", "act fast", "within 24 hours", "within 12 hours", "right away",
    "mandatory", "compromised", "deactivation", "overdue", "restricted", "blocked",
    "warning", "limited", "alert", "frozen", "revoked", "hurry",
)

CREDENTIAL_KEYWORDS: tuple[str, ...] = (
    "password", "credentials", "verify", "confirm", "login", "log in", "sign in",
    "ssn", "social security", "otp", "passcode", "2fa", "seed phrase", "recovery phrase",
    "pin", "api key", "backup code", "re-enter", "authenticate", "identity",
)

FINANCIAL_KEYWORDS: tuple[str, ...] = (
    "bank", "credit card", "debit card", "cvv", "wire transfer", "gift card",
    "refund", "invoice", "payment", "bitcoin", "crypto", "ethereum", "eth",
    "lottery", "winner", "prize", "free", "loan", "giveaway", "bonus", "routing number",
)

BRAND_SPOOF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"paypa1|paypa-l|paypal-(?!\.com)"),
    re.compile(r"micros0ft|rnicrosoft"),
    re.compile(r"arnazon|amaz0n"),
    re.compile(r"netfl1x|netf1ix"),
    re.compile(r"app1e|appl3"),
    re.compile(r"faceb00k|f4cebook"),
    re.compile(r"linked1n|l1nkedin"),
    re.compile(r"spot1fy"),
    re.compile(r"cit1bank|wellsfarg0"),
    re.compile(r"docus1gn|ad0be"),
)

GENERIC_GREETINGS: tuple[str, ...] = (
    "dear customer", "dear valued user", "dear user", "dear member",
    "dear client", "hello employee", "dear creator", "dear apple user",
)

FEATURE_NAMES: list[str] = [
    "url_count",
    "http_insecure_url_count",
    "ip_url_count",
    "shortener_url_count",
    "suspicious_tld_count",
    "at_in_url_count",
    "hyphen_domain_count",
    "max_url_length",
    "urgent_keyword_count",
    "credential_keyword_count",
    "financial_keyword_count",
    "exclamation_count",
    "uppercase_ratio",
    "digit_ratio",
    "body_length",
    "word_count",
    "sender_suspicious_tld",
    "sender_brand_spoof",
    "has_generic_greeting",
]


def _extract_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:") for u in URL_REGEX.findall(text)]


def _count_phrases(lower_text: str, phrases: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    for phrase in phrases:
        if phrase in lower_text:
            hits.append(phrase)
    return hits


def analyze_email_indicators(subject: str, sender: str, body: str) -> dict[str, Any]:
    """Return both numeric ML features and human-readable phishing indicators."""
    full_text = f"{subject}\n{body}"
    lower_text = full_text.lower()
    lower_sender = (sender or "").lower()

    urls = _extract_urls(full_text)
    http_insecure = 0
    ip_urls = 0
    shortener_urls = 0
    suspicious_tld_urls = 0
    at_in_urls = 0
    hyphen_domains = 0
    max_url_len = 0
    flagged_urls: list[str] = []

    for url in urls:
        max_url_len = max(max_url_len, len(url))
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        reasons: list[str] = []

        if parsed.scheme.lower() == "http":
            http_insecure += 1
            reasons.append("insecure HTTP")
        if IP_HOST_REGEX.match(host):
            ip_urls += 1
            reasons.append("raw IP address")
        if host in URL_SHORTENERS:
            shortener_urls += 1
            reasons.append("URL shortener")
        if any(host.endswith(tld) for tld in SUSPICIOUS_TLDS):
            suspicious_tld_urls += 1
            reasons.append("suspicious TLD")
        if "@" in url:
            at_in_urls += 1
            reasons.append("contains '@'")
        if host.count("-") >= 2:
            hyphen_domains += 1
            reasons.append("multi-hyphen domain")

        if reasons:
            flagged_urls.append(f"{url} ({', '.join(reasons)})")

    urgent_hits = _count_phrases(lower_text, URGENT_KEYWORDS)
    cred_hits = _count_phrases(lower_text, CREDENTIAL_KEYWORDS)
    fin_hits = _count_phrases(lower_text, FINANCIAL_KEYWORDS)

    sender_domain = lower_sender.split("@", 1)[1] if "@" in lower_sender else lower_sender
    sender_susp_tld = int(any(sender_domain.endswith(tld) for tld in SUSPICIOUS_TLDS))
    sender_spoof = int(
        any(p.search(lower_sender) for p in BRAND_SPOOF_PATTERNS)
        or any(p.search(lower_text) for p in BRAND_SPOOF_PATTERNS)
    )
    has_generic = int(any(g in lower_text for g in GENERIC_GREETINGS))

    body_len = len(body)
    alpha_chars = [c for c in full_text if c.isalpha()]
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / max(1, len(alpha_chars))
    digit_ratio = sum(1 for c in full_text if c.isdigit()) / max(1, len(full_text))

    features: dict[str, float] = {
        "url_count": float(len(urls)),
        "http_insecure_url_count": float(http_insecure),
        "ip_url_count": float(ip_urls),
        "shortener_url_count": float(shortener_urls),
        "suspicious_tld_count": float(suspicious_tld_urls),
        "at_in_url_count": float(at_in_urls),
        "hyphen_domain_count": float(hyphen_domains),
        "max_url_length": float(max_url_len),
        "urgent_keyword_count": float(len(urgent_hits)),
        "credential_keyword_count": float(len(cred_hits)),
        "financial_keyword_count": float(len(fin_hits)),
        "exclamation_count": float(full_text.count("!")),
        "uppercase_ratio": round(upper_ratio, 4),
        "digit_ratio": round(digit_ratio, 4),
        "body_length": float(body_len),
        "word_count": float(len(full_text.split())),
        "sender_suspicious_tld": float(sender_susp_tld),
        "sender_brand_spoof": float(sender_spoof),
        "has_generic_greeting": float(has_generic),
    }

    return {
        "features": features,
        "urls": urls,
        "flagged_urls": flagged_urls,
        "urgent_keywords": urgent_hits,
        "credential_keywords": cred_hits,
        "financial_keywords": fin_hits,
        "sender_suspicious_tld": bool(sender_susp_tld),
        "sender_brand_spoof": bool(sender_spoof),
        "has_generic_greeting": bool(has_generic),
    }


def extract_email_features(subject: str, sender: str, body: str) -> dict[str, float]:
    """Extract only the flat numeric feature dict for ML model input."""
    return analyze_email_indicators(subject, sender, body)["features"]
