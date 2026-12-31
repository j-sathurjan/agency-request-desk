"""First privacy layer: mask structured personal details inside our own code, with no outside service.

Names and addresses have no fixed pattern, so the Bedrock guardrail masks those as the second
layer. The same patterns also check what the foundation model writes back.
"""

import re

PATTERNS = [
    ("SECRET", re.compile(r"(?i)\b(?:password|passcode|pin|otp|api key|token)\s*(?:is|:|=)\s*(\S+)")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("NIC", re.compile(r"\b(?:\d{9}[VvXx]|(?:19|20)\d{10})\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+\d{1,3}|00\d{2}|0)[ -]?\d{2}[ -]?\d{3}[ -]?\d{3,4}\b")),
    ("ACCOUNT", re.compile(r"(?i)\b(?:account|a/c)(?: number| no\.?)?\s*(?:is|:)?\s*(\d[\d -]{6,18}\d)\b")),
    ("NAME", re.compile(r"\b(?:[Mm]y name is|[Rr]egards,?|[Ss]incerely,?)\s+((?:[A-Z][a-z]+)(?: [A-Z][a-z]+){0,2})")),
]


def _is_card(text):
    """Card numbers pass the Luhn checksum. Order numbers and phone numbers rarely do."""
    digits = [int(c) for c in text if c.isdigit()]
    doubled = [d * 2 - 9 if d > 4 else d * 2 for d in digits[-2::-2]]
    return (sum(digits[-1::-2]) + sum(doubled)) % 10 == 0


def mask(text):
    """Return the text with personal details replaced, and how many of each kind were found."""
    found = {}
    for kind, pattern in PATTERNS:
        def replace(match, kind=kind):
            value = match.group(1) if match.re.groups else match.group()
            if value.startswith("{") or (kind == "CARD" and not _is_card(value)):
                return match.group()
            found[kind] = found.get(kind, 0) + 1
            return match.group().replace(value, "{" + kind + "}")
        text = pattern.sub(replace, text)
    return text, found


def contains_personal_details(text):
    return sorted(mask(text)[1])
