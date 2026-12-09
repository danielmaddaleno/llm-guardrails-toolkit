"""Unit tests for the token budget validator."""

import pytest

from guardrails.pipeline import GuardrailViolation
from guardrails.validators.token_budget import TokenBudget


class TestTokenBudgetConstructor:
    def test_rejects_negative_max_tokens(self):
        with pytest.raises(ValueError):
            TokenBudget(max_tokens=-1)

    def test_rejects_non_positive_chars_per_token(self):
        with pytest.raises(ValueError):
            TokenBudget(chars_per_token=0)
        with pytest.raises(ValueError):
            TokenBudget(chars_per_token=-4.0)

    def test_zero_max_tokens_is_allowed(self):
        # A budget of zero is a valid (if strict) limit: empty text still fits,
        # any real content does not.
        budget = TokenBudget(max_tokens=0)
        assert budget.validate("") == ""
        with pytest.raises(GuardrailViolation):
            budget.validate("a")


class TestTokenBudgetValidate:
    def test_text_within_budget_passes_through_unchanged(self):
        budget = TokenBudget(max_tokens=10, chars_per_token=4.0)
        text = "short enough"
        assert budget.validate(text) == text

    def test_text_over_budget_is_blocked(self):
        budget = TokenBudget(max_tokens=5, chars_per_token=4.0)
        with pytest.raises(GuardrailViolation):
            budget.validate("A" * 100)

    def test_exact_limit_passes_but_one_over_blocks(self):
        # 20 chars / 4 per token = 5 tokens, exactly the limit, so it passes.
        budget = TokenBudget(max_tokens=5, chars_per_token=4.0)
        assert budget.validate("A" * 20) == "A" * 20
        # 21 chars = 5.25 tokens, which rounds up to 6 and trips the guard.
        with pytest.raises(GuardrailViolation):
            budget.validate("A" * 21)


class TestTokenBudgetEstimate:
    def test_empty_text_is_zero_tokens(self):
        assert TokenBudget().estimate_tokens("") == 0

    def test_fractional_estimate_rounds_up(self):
        # A single character is well under one token's worth of characters but
        # must still count as one: rounding down would let the running total
        # undercount and slip past a hard budget.
        budget = TokenBudget(chars_per_token=4.0)
        assert budget.estimate_tokens("a") == 1
        assert budget.estimate_tokens("a" * 5) == 2

    def test_non_ascii_counts_at_least_one_token_each(self):
        # A non-ASCII code point is multiple UTF-8 bytes and rarely tokenizes to
        # fewer than one token, so the chars_per_token divide must not apply to
        # it. Each counts as at least one token whatever chars_per_token is.
        # The fixtures are built from code points so the source stays ASCII.
        han = "".join(chr(c) for c in (0x4E2D, 0x6587, 0x5B57, 0x7B26))
        budget = TokenBudget(chars_per_token=4.0)
        assert budget.estimate_tokens(han) == 4
        # ASCII in the same string still counts at the character rate.
        assert budget.estimate_tokens("hi " + han[:2]) == budget.estimate_tokens("hi ") + 2

    def test_dense_script_is_not_undercounted_past_the_budget(self):
        # Under a flat chars_per_token divide, 40 CJK characters estimate to 10
        # tokens and clear a 12-token budget, though a real tokenizer scores them
        # far higher. Counting each as a token blocks them as it should.
        budget = TokenBudget(max_tokens=12, chars_per_token=4.0)
        with pytest.raises(GuardrailViolation):
            budget.validate(chr(0x8BED) * 40)
