"""Unit tests for the secrets / credential detector."""

import base64
import json

import pytest

from guardrails.pipeline import GuardrailsPipeline, GuardrailViolation
from guardrails.validators.secrets import SecretsDetector


@pytest.fixture
def detector():
    return SecretsDetector()


def _b64url(obj):
    raw = json.dumps(obj, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _make_jwt(header=None, payload=None):
    header = header if header is not None else {"alg": "HS256", "typ": "JWT"}
    payload = payload if payload is not None else {"sub": "1234567890", "name": "John Doe"}
    signature = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    return f"{_b64url(header)}.{_b64url(payload)}.{signature}"


class TestSecretsDetector:
    def test_flags_aws_access_key(self, detector):
        # The canonical AWS example key: AKIA + 16 uppercase/digit chars.
        text = "export AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"
        assert "aws_access_key_id" in detector.detect(text)

    def test_flags_github_token(self, detector):
        token = "ghp_" + "a" * 36
        assert "github_token" in detector.detect(f"token: {token}")

    def test_flags_github_fine_grained_pat(self, detector):
        # Fine-grained PATs are github_pat_ followed by an underscore-separated
        # run of base62, the format GitHub now issues by default. The classic
        # gh[oprsu]_ rule never matched these, so they used to slip through.
        token = "github_pat_11ABCDE0A0aBcDeFgHiJ_" + "b" * 59
        assert "github_fine_grained_pat" in detector.detect(f"token: {token}")

    def test_anthropic_key_is_not_reported_as_openai(self, detector):
        # sk-ant- keys start with "sk-", so the openai rule used to claim them
        # and the audit log named the wrong provider. They get their own label
        # now, and the openai rule no longer fires on them.
        token = "sk-ant-api03-" + "x" * 40
        found = detector.detect(f"key={token}")
        assert "anthropic_api_key" in found
        assert "openai_api_key" not in found

    def test_openai_key_still_detected_after_excluding_anthropic(self, detector):
        for token in ("sk-" + "y" * 24, "sk-proj-" + "z" * 24):
            found = detector.detect(f"key={token}")
            assert "openai_api_key" in found
            assert "anthropic_api_key" not in found

    def test_flags_private_key_header(self, detector):
        text = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA..."
        assert "private_key" in detector.detect(text)

    def test_validate_blocks_without_echoing_the_secret(self, detector):
        secret = "AKIAIOSFODNN7EXAMPLE"
        with pytest.raises(GuardrailViolation) as exc:
            detector.validate(f"here is the key {secret}")
        # The violation names the type but must not repeat the secret value,
        # otherwise the guard becomes a second leak.
        assert secret not in str(exc.value)
        assert "aws_access_key_id" in str(exc.value)

    def test_clean_text_passes_through(self, detector):
        text = "The quarterly report is ready for review."
        assert detector.detect(text) == []
        assert detector.validate(text) == text

    def test_word_in_prose_is_not_a_false_positive(self, detector):
        # "sk-" only starts a match on a word boundary, so ordinary hyphenated
        # words like "task-management" must not trip the openai_api_key rule.
        assert detector.detect("this is the task-management-overview doc") == []

    def test_extra_patterns_are_merged(self):
        detector = SecretsDetector(extra_patterns={"internal_token": r"\bTKN-[0-9]{6}\b"})
        found = detector.detect("use TKN-123456 to authenticate")
        assert "internal_token" in found

    def test_zero_width_char_inside_key_is_still_detected(self, detector):
        # A zero-width space wedged between two characters of the key leaves it
        # reading normally to a human but breaks the literal AKIA... pattern.
        # The detector folds Cf characters away first, so the key is still found.
        evaded = "export AWS_ACCESS_KEY_ID=AKIA​IOSFODNN7EXAMPLE"
        assert "aws_access_key_id" in detector.detect(evaded)

    def test_fullwidth_prefix_is_still_detected(self, detector):
        # Fullwidth look-alikes of the "sk-" prefix dodge the ASCII pattern until
        # NFKC collapses them back to their plain form.
        token = "ｓｋ-ant-api03-" + "x" * 40
        assert "anthropic_api_key" in detector.detect(f"key={token}")

    def test_validate_blocks_an_evaded_key(self, detector):
        evaded = "here is the key AKIA​IOSFODNN7EXAMPLE"
        with pytest.raises(GuardrailViolation):
            detector.validate(evaded)

    def test_rejects_non_positive_threshold(self):
        # A threshold below 1 would make validate() block even clean text, since
        # an empty detection list still satisfies len(found) >= 0.
        with pytest.raises(ValueError):
            SecretsDetector(threshold=0)
        with pytest.raises(ValueError):
            SecretsDetector(threshold=-1)

    def test_flags_jwt_bearer_token(self, detector):
        # A JWT sitting in an Authorization header is the common way a session
        # credential rides along in text a model later echoes back.
        text = f"Authorization: Bearer {_make_jwt()}"
        assert "jwt" in detector.detect(text)

    def test_jwt_validate_blocks_without_echoing_the_token(self, detector):
        token = _make_jwt()
        with pytest.raises(GuardrailViolation) as exc:
            detector.validate(f"here is the session token {token}")
        assert token not in str(exc.value)
        assert "jwt" in str(exc.value)

    def test_dotted_base64_that_is_not_a_jwt_is_not_flagged(self, detector):
        # Three dotted base64url runs opening with "eyJ" fit the shape, but the
        # header does not decode to a JSON object with an "alg" field, so the
        # confirmer drops it instead of masking arbitrary data as a token.
        assert "jwt" not in detector.detect("eyJxxxx.payloadpart.signaturepart")

    def test_jwt_with_non_json_header_is_not_flagged(self, detector):
        # "eyJ" is only the start of base64url JSON; a segment that base64url
        # decodes to bytes that are not JSON must not count as a token.
        fake = "eyJab.cdefg.hijkl"
        assert "jwt" not in detector.detect(f"value {fake}")

    def test_invalid_jwt_lookalike_does_not_mask_a_real_one(self, detector):
        # The first eyJ-shaped run fails the confirmer; a real token later in
        # the text must still be found, so the check runs over every match.
        text = f"decoy eyJnope.aaaa.bbbb then {_make_jwt()}"
        assert "jwt" in detector.detect(text)

    def test_jwt_alg_none_header_is_flagged(self, detector):
        # An unsigned token still carries an "alg" claim ("none"), so it is a
        # credential-shaped value worth catching even with an empty signature.
        token = _make_jwt(header={"alg": "none"}) + "x"
        assert "jwt" in detector.detect(f"token {token}")

    def test_zero_width_char_inside_jwt_is_still_detected(self, detector):
        # The same invisible-character fold that protects the prefixed patterns
        # also lets a split JWT header through to the confirmer.
        token = _make_jwt()
        evaded = token[:6] + "\u200b" + token[6:]
        assert "jwt" in detector.detect(f"Bearer {evaded}")


class TestSecretRedaction:
    """redact=True masks each secret in place instead of blocking the text."""

    def test_defaults_to_blocking_not_redacting(self):
        # The guard stays a hard block unless redaction is asked for, so an
        # existing pipeline keeps dropping text that carries a key.
        assert SecretsDetector().redact is False

    def test_redacts_aws_key_and_keeps_the_rest(self):
        detector = SecretsDetector(redact=True)
        result = detector.validate("the deploy key is AKIAIOSFODNN7EXAMPLE, use it")
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert "[REDACTED_SECRET]" in result
        assert result == "the deploy key is [REDACTED_SECRET], use it"

    def test_label_template_names_the_secret_kind(self):
        detector = SecretsDetector(redact=True, mask="[{label}]")
        result = detector.validate("key AKIAIOSFODNN7EXAMPLE here")
        assert result == "key [aws_access_key_id] here"

    def test_redacts_several_distinct_secrets(self):
        detector = SecretsDetector(redact=True)
        token = "ghp_" + "a" * 36
        result = detector.validate(f"aws AKIAIOSFODNN7EXAMPLE and gh {token}")
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert token not in result
        assert result.count("[REDACTED_SECRET]") == 2

    def test_redacts_a_jwt_confirmed_by_its_header(self):
        detector = SecretsDetector(redact=True)
        token = _make_jwt()
        result = detector.validate(f"session {token} attached")
        assert token not in result
        assert result == "session [REDACTED_SECRET] attached"

    def test_dotted_base64_that_is_not_a_jwt_is_left_alone(self):
        # The confirmer still gates redaction, so arbitrary dotted base64 that
        # only looks like a token is not masked.
        detector = SecretsDetector(redact=True)
        text = "value eyJxxxx.payloadpart.signaturepart stays"
        assert detector.validate(text) == text

    def test_clean_text_passes_through_unchanged(self):
        detector = SecretsDetector(redact=True)
        text = "The quarterly report is ready for review."
        assert detector.validate(text) == text

    def test_redaction_never_raises_even_over_threshold(self):
        # threshold governs blocking; in redact mode every secret is masked
        # regardless, so a high threshold does not leave one in the text.
        detector = SecretsDetector(redact=True, threshold=5)
        result = detector.validate("only AKIAIOSFODNN7EXAMPLE here")
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert "[REDACTED_SECRET]" in result

    def test_evaded_key_is_masked_over_its_original_span(self):
        # A zero-width space splits the key for a literal match; folding finds
        # it, and the span maps back so the wedge is masked with the value
        # rather than left dangling next to the mask.
        detector = SecretsDetector(redact=True)
        evaded = "key AKIA\u200bIOSFODNN7EXAMPLE now"
        result = detector.validate(evaded)
        assert "\u200b" not in result
        assert "IOSFODNN7EXAMPLE" not in result
        assert result == "key [REDACTED_SECRET] now"

    def test_works_as_an_output_guard_in_a_pipeline(self):
        # The point of redaction: an output guard hands back a usable answer
        # with the key scrubbed instead of blocking the whole response.
        pipeline = GuardrailsPipeline(output_guards=[SecretsDetector(redact=True)])
        out = pipeline.validate_output("your key is AKIAIOSFODNN7EXAMPLE, keep it safe")
        assert "AKIAIOSFODNN7EXAMPLE" not in out
        assert "[REDACTED_SECRET]" in out

        result = pipeline.validate_output_full("your key is AKIAIOSFODNN7EXAMPLE, keep it safe")
        assert result.is_safe
        assert "AKIAIOSFODNN7EXAMPLE" not in result.processed_text
