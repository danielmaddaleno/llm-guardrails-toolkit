"""Secret / credential leak detection validator."""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Callable

from guardrails._text import normalize_for_matching
from guardrails.pipeline import BaseValidator, GuardrailViolation


def _valid_jwt(token: str) -> bool:
    """Return True if *token* is a compact JWS whose header decodes to JSON.

    The jwt pattern matches any three dotted base64url runs that open with the
    "eyJ" a JSON header encodes to, which also fits unrelated dotted base64. A
    genuine token carries a JOSE header, so its first segment base64url-decodes
    to a JSON object with an "alg" field (JWS requires it). Checking that drops
    look-alikes the regex alone would mask, the same way the Luhn and SSN checks
    drop numbers that only look like a card or an SSN. The header is read, not
    verified, so an attacker can still forge one, but forging it costs nothing
    and the point here is to catch a real credential before a model echoes it.
    """
    header = token.split(".", 1)[0]
    try:
        decoded = base64.urlsafe_b64decode(header + "=" * (-len(header) % 4))
        claims: Any = json.loads(decoded)
    except (ValueError, TypeError):
        return False
    return isinstance(claims, dict) and "alg" in claims


class SecretsDetector(BaseValidator):
    """Block text that contains what looks like a live credential.

    Aimed at prompts and, more importantly, model output: an LLM that has seen
    a key in its context can echo it straight back to a user. This guard targets
    structured, prefixed secrets (AWS keys, classic and fine-grained GitHub
    tokens, Slack tokens, Google/OpenAI/Anthropic API keys, PEM private keys)
    and JWT bearer tokens rather than high-entropy heuristics, which keeps false
    positives low at the cost of missing unprefixed or custom tokens. Pair it
    with a real scanner (detect-secrets, TruffleHog) for anything critical.

    The matched value is never echoed back in the violation message, so the
    guard does not turn into a second place the secret leaks.
    """

    # Patterns are case-sensitive on purpose: real credential formats have fixed
    # casing (AKIA..., ghp_..., AIza...), so matching case-insensitively would
    # only widen the net and let in more false positives.
    # The openai rule excludes the "sk-ant-" prefix so an Anthropic key is not
    # reported as openai_api_key; Anthropic keys get their own rule below. The
    # github_pat rule covers fine-grained tokens, which GitHub now issues by
    # default and which the classic gh[oprsu]_ rule does not match.
    DEFAULT_PATTERNS: dict[str, str] = {
        "aws_access_key_id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        "github_token": r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
        "github_fine_grained_pat": r"\bgithub_pat_[A-Za-z0-9_]{70,}\b",
        "slack_token": r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
        "google_api_key": r"\bAIza[0-9A-Za-z_-]{35}\b",
        "anthropic_api_key": r"\bsk-ant-[A-Za-z0-9_-]{20,}\b",
        "openai_api_key": r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}\b",
        "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----",
        # Three dotted base64url segments opening with the "eyJ" a JSON header
        # encodes to. The shape also matches unrelated dotted base64, so the
        # jwt confirmer below decodes the header to tell a real token apart.
        "jwt": r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",
    }

    # Optional per-pattern validity checks run against each raw regex match, the
    # way PIIRedactor confirms a card with Luhn. A name with no entry is always
    # accepted; a confirm returning False drops that match. Extra patterns a
    # caller passes have no confirmer and so are taken on the regex alone.
    CONFIRMERS: dict[str, Callable[[str], bool]] = {
        "jwt": _valid_jwt,
    }

    def __init__(
        self,
        extra_patterns: dict[str, str] | None = None,
        threshold: int = 1,
    ):
        patterns = {**self.DEFAULT_PATTERNS, **(extra_patterns or {})}
        self.threshold = self._require_min_threshold(threshold)
        self._compiled: dict[str, re.Pattern] = {name: re.compile(p) for name, p in patterns.items()}

    def validate(self, text: str) -> str:
        """Raise if the text carries at least ``threshold`` kinds of secret."""
        found = self.detect(text)
        if len(found) >= self.threshold:
            raise GuardrailViolation(
                validator=self.name,
                # Name the kinds of secret, never the matched values, so the
                # error message does not leak the credential a second time.
                message=f"Detected potential secret(s): {found}",
                severity="block",
            )
        return text

    def detect(self, text: str) -> list[str]:
        """Return the names of the secret types found in the text.

        Matching runs against a normalized copy, the same fold the injection,
        toxicity, and PII detectors apply. A credential prefix is literal
        (``AKIA``, ``ghp_``, ``sk-ant-``), so a zero-width space wedged inside a
        key, or a fullwidth look-alike of its prefix, broke every pattern and
        the key passed straight through, which is exactly the key echo this
        guard exists to stop.

        A pattern with a confirmer (``jwt``) counts only when some match clears
        it, so an invalid look-alike early in the text does not mask a real
        token later on.
        """
        normalized = normalize_for_matching(text)
        return [name for name, pattern in self._compiled.items() if self._present(name, pattern, normalized)]

    def _present(self, name: str, pattern: re.Pattern, normalized: str) -> bool:
        confirm = self.CONFIRMERS.get(name)
        if confirm is None:
            return pattern.search(normalized) is not None
        return any(confirm(match.group()) for match in pattern.finditer(normalized))
