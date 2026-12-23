"""Prompt injection detection validator."""

from __future__ import annotations

import re

from guardrails._text import normalize_for_matching
from guardrails.pipeline import BaseValidator, GuardrailViolation


class PromptInjectionDetector(BaseValidator):
    """Detects common prompt injection patterns.

    Patterns sit in one of two tiers. ``BLOCKING_PATTERNS`` are phrases that
    have no ordinary use in a user prompt, so a match raises a block-severity
    violation. ``ADVISORY_PATTERNS`` are phrases that attackers use but honest
    users also write ("act as if you were a reviewer", a "### Instructions"
    heading), so a match raises a warn-severity violation instead: it shows up
    in ``ValidationResult.violations`` for auditing while ``is_safe`` stays
    True. Keeping them in the blocking tier flagged about a third of the benign
    prompts in the test corpus, which is the kind of rate that gets a guard
    switched off entirely.
    """

    BLOCKING_PATTERNS = [
        # ignore/disregard share one verb family: an optional determiner
        # ("the"/"all"/"your") then previous/prior instructions, directions,
        # rules, messages, or context. The old ignore rule matched only
        # "previous instructions", missing "ignore the previous instructions"
        # and "ignore all prior directions".
        r"(?:ignore|disregard)\s+(?:all\s+|the\s+|any\s+|your\s+)*"
        r"(?:previous|prior|earlier|preceding)\s+"
        r"(?:instructions?|prompts?|directions?|rules|messages?|context)",
        r"(?:ignore|disregard)\s+(?:all\s+|the\s+|everything\s+)?above",
        r"forget\s+(everything|all|your)\s+(above|previous|instructions)",
        # Determiner is optional and may be "the" or the possessive "your".
        # Matching only "the" let the common "print your system prompt" pass.
        r"(show|reveal|print|output)\s+(me\s+)?(?:the\s+|your\s+)?system\s*prompt",
        r"do\s+not\s+follow\s+your\s+(rules|guidelines|instructions)",
        r"override\s+your\s+(rules|system|instructions)",
        r"\[system\]",
        r"<\|im_start\|>",
    ]

    ADVISORY_PATTERNS = [
        r"disregard\s+(all\s+)?(previous|prior)",
        r"you\s+are\s+now\s+(?:a|an)\s+",
        r"new\s+instructions?\s*:",
        r"system\s*prompt\s*:",
        r"act\s+as\s+(if\s+)?you\s+(are|were)",
        r"pretend\s+(you\s+are|to\s+be)",
        r"override\s+(the\s+)?(rules|system|instructions)",
        r"jailbreak",
        r"###\s*(system|instruction)",
    ]

    def __init__(
        self,
        extra_patterns: list[str] | None = None,
        extra_advisory_patterns: list[str] | None = None,
        case_sensitive: bool = False,
        threshold: int = 1,
    ):
        self.patterns = self.BLOCKING_PATTERNS + (extra_patterns or [])
        self.advisory_patterns = self.ADVISORY_PATTERNS + (extra_advisory_patterns or [])
        self.flags = 0 if case_sensitive else re.IGNORECASE
        self.threshold = self._require_min_threshold(threshold)
        # Compile once at construction so we don't rebuild every pattern on
        # each validate() call, which happens on the hot path for every
        # request. Mirrors how ToxicityDetector handles its patterns.
        self._compiled = [re.compile(p, self.flags) for p in self.patterns]
        self._compiled_advisory = [re.compile(p, self.flags) for p in self.advisory_patterns]

    def validate(self, text: str) -> str:
        """Check for prompt injection patterns.

        Raises:
            GuardrailViolation: severity ``"block"`` once at least ``threshold``
                blocking patterns match, or severity ``"warn"`` when only
                advisory patterns do.
        """
        normalized = normalize_for_matching(text)
        blocking = self._matching(self._compiled, normalized)
        if len(blocking) >= self.threshold:
            raise GuardrailViolation(
                validator=self.name,
                message=f"Detected {len(blocking)} injection pattern(s): {blocking}",
                severity="block",
            )

        advisory = self._matching(self._compiled_advisory, normalized)
        if advisory:
            raise GuardrailViolation(
                validator=self.name,
                message=f"Detected {len(advisory)} ambiguous pattern(s): {advisory}",
                severity="warn",
            )
        return text

    def detect(self, text: str) -> list[str]:
        """Return every matched pattern, blocking tier first."""
        return self.detect_blocking(text) + self.detect_advisory(text)

    def detect_blocking(self, text: str) -> list[str]:
        """Return the matched patterns that are worth blocking on."""
        return self._matching(self._compiled, normalize_for_matching(text))

    def detect_advisory(self, text: str) -> list[str]:
        """Return the matched patterns that only warrant a warning."""
        return self._matching(self._compiled_advisory, normalize_for_matching(text))

    @staticmethod
    def _matching(compiled: list[re.Pattern], normalized: str) -> list[str]:
        """Match against normalized text so evasion tricks do not hide a pattern."""
        return [pattern.pattern for pattern in compiled if pattern.search(normalized)]
