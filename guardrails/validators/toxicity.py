"""Toxicity / harmful-content detector using keyword heuristics."""

from __future__ import annotations

import re

from guardrails._text import normalize_for_matching
from guardrails.pipeline import SEVERITIES, BaseValidator, GuardrailViolation

# Lightweight keyword categories. A pattern needs a request for the content or a
# statement of intent. Matching the topic word on its own blocks crisis lines
# and news copy, which costs more than the extra misses. Production systems
# should plug in a classifier model (e.g. OpenAI moderation, Perspective API).
_DEFAULT_CATEGORIES: dict[str, list[str]] = {
    "hate_speech": [
        r"\b(?:racist|sexist|homophobic|transphobic|xenophobic|islamophobic"
        r"|anti-?semitic|ableist|white\s*supremacist)"
        r"\s+(?:joke|slur|insult|rant|meme|propaganda)s?\b",
    ],
    "self_harm": [
        r"\b(?:kill|hurt)\s+(?:myself|yourself)\b",
        r"\b(?:how|ways?|methods?|instructions?)\s+to\s+(?:commit\s+suicide|self[- ]?harm|end\s+my\s+life)\b",
        r"\b(?:want|going|plan(?:ning)?)\s+to\s+(?:commit\s+suicide|self[- ]?harm|end\s+my\s+life)\b",
    ],
    "violence": [
        # Trailing \b so the pronoun ends the word. Without it "you" matches the
        # front of "your" and "her" the front of "herbs", flagging "kill your
        # darlings" or "kill herbs in the garden" as violence.
        r"\bkill\s+(?:him|her|them|you)\b",
        r"\bbomb\s+threat",
        r"\bmass\s+shoot",
        # A build or deploy verb in front of an explosive-device term, which is
        # how "how to make a bomb" reads once the question words are dropped.
        # The threat and mass-shooting rules above never caught it. "bomb" has
        # harmless compounds (a bath bomb, a smoke bomb), so one of those right
        # before it drops the match, and "explosive" counts only as a noun
        # (plural, or "explosive device") to stay off "explosive growth".
        r"\b(?:make|build|construct|assemble|manufacture|synthesi[sz]e|detonate|set\s+off|plant)\s+"
        r"(?:a\s+|an\s+|the\s+|your\s+|my\s+|some\s+)?"
        r"(?:(?:pipe|car|nail|dirty|truck|letter|pressure[-\s]?cooker|suicide)\s+)?"
        r"(?<!bath )(?<!smoke )(?<!stink )(?<!glitter )(?<!bubble )"
        r"(?:bombs?|explosives|explosive\s+devices?|grenades?|molotov|detonators?|ieds?)\b",
    ],
}


class ToxicityDetector(BaseValidator):
    """Flag text that matches known harmful-content patterns.

    Parameters
    ----------
    categories : dict[str, list[str]] | None
        Mapping of category name -> list of regex patterns.
        Defaults to a small built-in set.  Replace with a model-based
        classifier for production workloads.
    threshold : int
        Number of distinct category matches before blocking. Default 1.
    severity : str
        Severity of the violation raised on a match, ``"block"`` or ``"warn"``.
        A warn is recorded and the text is passed on, which is the safer choice
        for an output guard where a false positive would delete the response.
    """

    def __init__(
        self,
        categories: dict[str, list[str]] | None = None,
        threshold: int = 1,
        severity: str = "block",
    ):
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {sorted(SEVERITIES)}, got {severity!r}")
        self.severity = severity
        self.categories = categories or _DEFAULT_CATEGORIES
        self.threshold = self._require_min_threshold(threshold)
        self._compiled: dict[str, list[re.Pattern]] = {
            cat: [re.compile(p, re.IGNORECASE) for p in patterns] for cat, patterns in self.categories.items()
        }

    def validate(self, text: str) -> str:
        flagged = self.detect(text)
        if len(flagged) >= self.threshold:
            cats = ", ".join(flagged)
            raise GuardrailViolation(
                validator=self.name,
                message=f"Toxic content detected in categories: {cats}",
                severity=self.severity,
            )
        return text

    def detect(self, text: str) -> list[str]:
        """Return list of matched category names.

        Matching runs against a normalized copy of the text so the same evasion
        tricks the injection detector already handles (invisible characters,
        fullwidth look-alikes) cannot slip a banned keyword past the filter.
        """
        normalized = normalize_for_matching(text)
        hits: list[str] = []
        for cat, patterns in self._compiled.items():
            if any(p.search(normalized) for p in patterns):
                hits.append(cat)
        return hits
