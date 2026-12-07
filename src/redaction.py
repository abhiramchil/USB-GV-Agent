"""Redact credentials and sensitive values from text before it leaves the machine.

Replacements are typed placeholders such as ``[REDACTED:API_KEY]`` so a reader (or an LLM) can still see
that a literal value was present, and what kind, without seeing the value itself. References to a secret
that carry no value (``os.environ["OPENAI_API_KEY"]``, ``${TOKEN}``) are intentionally left alone: they
show how a secret is handled and contain nothing sensitive.

Redaction is best-effort pattern matching. It reduces risk but cannot guarantee that every secret in
arbitrary text is caught, so callers should still treat the result as potentially sensitive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable

PLACEHOLDER = "[REDACTED:{kind}]"


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _placeholder(kind: str) -> str:
    return PLACEHOLDER.format(kind=kind)


# Provider-style key shapes: (kind, pattern). The whole match is replaced.
_TOKEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL)),
    ("API_KEY", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{8,}")),
    ("API_KEY", re.compile(r"\bAIza[0-9A-Za-z_\-]{10,}")),
    ("API_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("API_KEY", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("API_KEY", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("API_KEY", re.compile(r"\bpcsk_[A-Za-z0-9_\-]{10,}")),
    ("TOKEN", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")),
]
_BEARER = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._~+/\-]{16,}=*)")
# scheme://user:password@host  -> keep scheme and user, drop the password
_URL_PASSWORD = re.compile(r"(?P<scheme>\b[a-zA-Z][a-zA-Z0-9+.\-]*://)(?P<user>[^\s:/@]+):(?P<password>[^\s@/]+)@")
# name = "value" assignments where the name suggests a secret
_ASSIGNMENT = re.compile(
    r"""(?ix)
    (?P<name>[\w.\-]*(?:api[_\-]?key|secret|token|passwd|password|pwd|private[_\-]?key|access[_\-]?key|credential)[\w.\-]*)
    (?P<close>["']?)
    (?P<sep>\s*[:=]\s*)
    (?P<quote>["']?)
    (?P<value>[^\s"',;)}\]]{6,})
    """
)
_ENV_REFERENCE_PREFIXES = ("os.", "process.", "env.", "env[", "getenv", "environ", "config.", "settings.", "secrets.", "vault", "${", "$(", "$", "{", "<", "%", "[redacted", "[REDACTED")
_PLACEHOLDER_VALUES = {"your-api-key", "your_api_key", "changeme", "change-me", "example", "none", "null", "true", "false", "xxxxxx", "******"}
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b(?:\d[ \-]?){13,19}\b")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+\b")


def _luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for index, char in enumerate(digits):
        number = int(char)
        if index % 2 == parity:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def redact_text(text: str) -> RedactionResult:
    """Return ``text`` with credentials and sensitive values replaced by typed placeholders."""
    counts: dict[str, int] = {}

    def bump(kind: str, amount: int = 1) -> None:
        counts[kind] = counts.get(kind, 0) + amount

    result = text or ""

    for kind, pattern in _TOKEN_PATTERNS:
        result, n = pattern.subn(_placeholder(kind), result)
        if n:
            bump(kind, n)

    result, n = _BEARER.subn(lambda m: m.group(1) + _placeholder("TOKEN"), result)
    if n:
        bump("TOKEN", n)

    def url_password(match: re.Match[str]) -> str:
        bump("PASSWORD")
        return f"{match['scheme']}{match['user']}:{_placeholder('PASSWORD')}@"

    result = _URL_PASSWORD.sub(url_password, result)

    def assignment(match: re.Match[str]) -> str:
        value = match["value"]
        lowered = value.lower()
        if lowered.startswith(_ENV_REFERENCE_PREFIXES) or "(" in value or lowered in _PLACEHOLDER_VALUES:
            return match.group(0)  # a reference or placeholder, not a literal secret
        bump("SECRET")
        return f"{match['name']}{match['close']}{match['sep']}{match['quote']}{_placeholder('SECRET')}"

    result = _ASSIGNMENT.sub(assignment, result)

    result, n = _SSN.subn(_placeholder("SSN"), result)
    if n:
        bump("SSN", n)

    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"[ \-]", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            bump("CARD_NUMBER")
            return _placeholder("CARD_NUMBER")
        return match.group(0)

    result = _CARD.sub(card, result)

    result, n = _EMAIL.subn(_placeholder("EMAIL"), result)
    if n:
        bump("EMAIL", n)
    return RedactionResult(text=result, counts=counts)


def redact_value(value: object, sink: dict[str, int]) -> object:
    """Redact every string inside a JSON-like value, accumulating counts into ``sink``."""
    transform: Callable[[object], object]

    def transform(item: object) -> object:
        if isinstance(item, str):
            outcome = redact_text(item)
            for kind, amount in outcome.counts.items():
                sink[kind] = sink.get(kind, 0) + amount
            return outcome.text
        if isinstance(item, dict):
            return {key: transform(inner) for key, inner in item.items()}
        if isinstance(item, (list, tuple)):
            return [transform(inner) for inner in item]
        return item

    return transform(value)
