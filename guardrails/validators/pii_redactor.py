"""PII detection and redaction validator."""

from __future__ import annotations

import re
from typing import Callable

from guardrails._text import normalize_with_map
from guardrails.pipeline import BaseValidator


def _luhn_valid(number: str) -> bool:
    """Return True if the digits of *number* pass the Luhn checksum.

    Real credit-card numbers satisfy the Luhn (mod 10) check by construction,
    so requiring it lets us drop 16-digit strings that only look like a card
    (order ids, tracking numbers, concatenated timestamps) without ever
    dropping a genuine card. Non-digit separators are ignored before the check.
    """
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if len(digits) < 2:
        return False
    total = 0
    # Double every second digit counting from the right, per the Luhn rule.
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _valid_ssn(number: str) -> bool:
    """Return True if *number* is a structurally possible US SSN.

    The SSA never issues an area (first three digits) of 000 or 666, a group
    (middle two) of 00, or a serial (last four) of 0000. A real SSN clears all
    three, so rejecting a match that does not never drops a genuine SSN, the
    same guarantee the Luhn check gives for cards. Without it the SSN rule masks
    any 9-digit group in the shape, so a padded order number ending 0000 or a
    code starting 000 was redacted as [SSN]. Separators are ignored.
    """
    digits = re.sub(r"\D", "", number)
    if len(digits) != 9:
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    return area not in {"000", "666"} and group != "00" and serial != "0000"


class PIIRedactor(BaseValidator):
    """Detects and masks personally identifiable information."""

    # EMAIL carries explicit length bounds (64 and 253, the RFC 5321 limits).
    # Unbounded, a long run of local-part characters with no "@" after it
    # backtracks from every start position and scanning turns quadratic.
    # PHONE anchors with a lookbehind rather than a leading \b. A number can
    # open with "+" or "(", both non-word characters, so a leading \b lands
    # after them and the optional "+1" or "(" fell outside the match: a real
    # phone was redacted to "+[PHONE]" or "([PHONE]", leaking the prefix.
    PATTERNS = {
        "EMAIL": r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b",
        "PHONE": r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "SSN": r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b",
        # Not every card is 16 digits in 4-4-4-4: Amex is 15 (4-6-5) and Diners
        # 14 (4-6-4), and the old pattern left both unmasked. Luhn (CONFIRMERS
        # below) still drops anything that only looks like a card, so matching
        # the wider set of shapes does not loosen what gets redacted.
        "CREDIT_CARD": (
            r"\b(?:\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}"
            r"|\d{4}[-.\s]?\d{6}[-.\s]?\d{5}"
            r"|\d{4}[-.\s]?\d{6}[-.\s]?\d{4})\b"
        ),
        "NAME": None,  # Handled separately with NER if available
    }

    # Optional per-label confirmation checks applied to each raw regex match.
    # A label with no entry is always accepted; a confirm that returns False
    # drops the match. This is how a 16-digit string that fails the Luhn check
    # is kept out of both the redaction and the detect() findings.
    CONFIRMERS: dict[str, Callable[[str], bool]] = {
        "CREDIT_CARD": _luhn_valid,
        "SSN": _valid_ssn,
    }

    def __init__(self, patterns: dict[str, str] | None = None, mask_char: str = "[{label}]"):
        self.patterns = patterns or {k: v for k, v in self.PATTERNS.items() if v is not None}
        self.mask_char = mask_char

    def validate(self, text: str) -> str:
        """Scan text for PII patterns and replace each finding with its label.

        Redaction is driven by the same span search as :meth:`detect`, so the
        two can never disagree, and any overlapping matches are collapsed to a
        single span: a credit-card number is masked once as ``[CREDIT_CARD]``
        rather than partly re-masked by a shorter overlapping rule.
        """
        findings = self.detect(text)
        if not findings:
            return text

        out: list[str] = []
        cursor = 0
        for finding in findings:
            start, end = finding["start"], finding["end"]
            out.append(text[cursor:start])
            out.append(self.mask_char.format(label=finding["type"]))
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    def detect(self, text: str) -> list[dict]:
        """Return non-overlapping PII findings in reading order.

        Each pattern is searched independently; matches that fail their label's
        confirmation check (for example the Luhn test for credit cards) are
        dropped. The survivors are then reduced to a non-overlapping set with a
        leftmost-longest rule and returned sorted by position, which keeps the
        result usable both for masking and for building an audit log.
        """
        # Match against a folded copy, the same fold the injection, toxicity,
        # and secrets detectors apply: invisible characters dropped and NFKC
        # over the rest. Scanning the raw text missed a value split by a
        # zero-width character and, because the patterns are literal, an email
        # written with a fullwidth "@" or a fullwidth local part. The index map
        # carries each match back to its span in the original text, which
        # validate() masks, so the obfuscating characters are masked with the
        # value rather than left behind.
        cleaned, orig_pos = normalize_with_map(text)
        candidates: list[dict] = []
        for label, pattern in self.patterns.items():
            confirm = self.CONFIRMERS.get(label)
            for match in re.finditer(pattern, cleaned):
                if confirm is not None and not confirm(match.group()):
                    continue
                candidates.append(
                    {
                        "type": label,
                        "value": match.group(),
                        "start": orig_pos[match.start()],
                        "end": orig_pos[match.end() - 1] + 1,
                    }
                )

        # Leftmost-longest wins: sort by start, then by longer span first, and
        # keep a match only if it starts at or after the end of the last kept
        # one. This stops a shorter rule (e.g. SSN) from carving up a longer
        # match (e.g. a credit-card number) that happens to overlap it.
        candidates.sort(key=lambda f: (f["start"], -(f["end"] - f["start"])))
        findings: list[dict] = []
        last_end = -1
        for candidate in candidates:
            if candidate["start"] >= last_end:
                findings.append(candidate)
                last_end = candidate["end"]
        return findings
