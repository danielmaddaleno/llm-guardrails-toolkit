"""Unit tests for PII redaction validator."""

import time

import pytest

from guardrails.validators.pii_redactor import PIIRedactor


@pytest.fixture
def redactor():
    return PIIRedactor()


class TestPIIRedactor:
    def test_redacts_email(self, redactor):
        text = "Contact me at john.doe@example.com please."
        result = redactor.validate(text)
        assert "john.doe@example.com" not in result
        assert "[EMAIL]" in result

    def test_redacts_phone(self, redactor):
        text = "Call me at 555-123-4567."
        result = redactor.validate(text)
        assert "555-123-4567" not in result
        assert "[PHONE]" in result

    def test_redacts_ssn(self, redactor):
        text = "My SSN is 123-45-6789."
        result = redactor.validate(text)
        assert "123-45-6789" not in result
        assert "[SSN]" in result

    def test_redacts_credit_card(self, redactor):
        text = "Card number: 4111-1111-1111-1111"
        result = redactor.validate(text)
        assert "4111-1111-1111-1111" not in result
        assert "[CREDIT_CARD]" in result

    def test_redacts_international_phone_without_leaving_the_plus(self, redactor):
        # The "+" of a "+1" country code is a non-word character, so a leading
        # \b anchored the match after it and the "+" survived as "+[PHONE]".
        # The whole number, prefix included, must be masked.
        for text in ("Call +1 555-123-4567 now", "+1 (555) 123-4567", "+15551234567"):
            result = redactor.validate(text)
            assert "[PHONE]" in result
            assert "+" not in result
            assert "4567" not in result

    def test_redacts_phone_with_leading_paren(self, redactor):
        # Same cause as the "+" case: the opening "(" sat before the old \b and
        # was left behind as "([PHONE]".
        result = redactor.validate("reach me at (555) 123-4567")
        assert result == "reach me at [PHONE]"

    def test_plain_phone_formats_are_unchanged_by_the_anchor(self, redactor):
        for text in ("555-123-4567", "call 555.123.4567 ok", "1 555 123 4567"):
            assert "[PHONE]" in redactor.validate(text)
        # A digit run too long to be a phone still must not partial-match.
        assert redactor.validate("order 12345551234567 shipped") == "order 12345551234567 shipped"

    def test_no_pii_passthrough(self, redactor):
        text = "This is a perfectly safe sentence."
        result = redactor.validate(text)
        assert result == text

    def test_multiple_pii(self, redactor, text_with_pii):
        result = redactor.validate(text_with_pii)
        assert "[EMAIL]" in result
        assert "[PHONE]" in result
        assert "[SSN]" in result
        assert "john.doe@example.com" not in result

    def test_detect_returns_types(self, redactor):
        text = "john@test.com and 111-22-3333"
        detected = redactor.detect(text)
        types = {d["type"] for d in detected}
        assert "EMAIL" in types
        assert "SSN" in types

    def test_detect_orders_by_position(self, redactor):
        # The SSN appears before the email in the text, but EMAIL is scanned
        # first, so without sorting the email would come back first. detect()
        # should return findings in the order they appear in the text.
        text = "SSN 111-22-3333, reach me at john@test.com"
        detected = redactor.detect(text)
        starts = [d["start"] for d in detected]
        assert starts == sorted(starts)
        assert [d["type"] for d in detected] == ["SSN", "EMAIL"]

    def test_credit_card_failing_luhn_is_not_redacted(self, redactor):
        # 4111-1111-1111-1111 is a valid Luhn card; flipping the last digit
        # breaks the checksum, so this 16-digit string is not a real card and
        # must survive untouched instead of being masked as [CREDIT_CARD].
        text = "Reference number 4111-1111-1111-1112 for the order."
        assert redactor.validate(text) == text
        assert not any(d["type"] == "CREDIT_CARD" for d in redactor.detect(text))

    def test_valid_luhn_card_is_still_detected(self, redactor):
        detected = redactor.detect("pay with 4111 1111 1111 1111 today")
        assert [d["type"] for d in detected] == ["CREDIT_CARD"]

    @pytest.mark.parametrize("card", ["3782 822463 10005", "378282246310005", "371449635398431"])
    def test_amex_15_digit_card_is_redacted(self, redactor, card):
        # Amex numbers are 15 digits grouped 4-6-5, so the 4-4-4-4-only rule
        # masked none of them even though they pass Luhn. Grouped or not, the
        # whole number must be masked.
        result = redactor.validate(f"charge {card} today")
        assert result == "charge [CREDIT_CARD] today"

    def test_diners_14_digit_card_is_redacted(self, redactor):
        # A 14-digit Diners number (grouped 4-6-4) previously had its middle
        # ten digits caught by the phone rule, leaking the first four as
        # "3056 [PHONE]"; it must mask as a single card instead.
        assert redactor.validate("bill 3056 930902 5904 now") == "bill [CREDIT_CARD] now"

    def test_15_digit_non_card_failing_luhn_is_not_redacted(self, redactor):
        # Widening the shape must not mask any 15-digit run: one that fails the
        # checksum (last digit of a valid Amex flipped) is not a card.
        text = "ticket 378282246310006 reissued"
        assert redactor.validate(text) == text
        assert not any(d["type"] == "CREDIT_CARD" for d in redactor.detect(text))

    @pytest.mark.parametrize(
        "number",
        ["000-12-3456", "666-45-6789", "123-00-6789", "123-45-0000", "523450000"],
    )
    def test_structurally_invalid_ssn_is_not_redacted(self, redactor, number):
        # These clear the regex shape but the SSA never issues an area of 000 or
        # 666, a group of 00, or a serial of 0000, so each is a 9-digit value
        # that only looks like an SSN (a padded order number, a product code)
        # and must survive instead of being masked as [SSN].
        text = f"reference {number} on file"
        assert redactor.validate(text) == text
        assert not any(d["type"] == "SSN" for d in redactor.detect(text))

    @pytest.mark.parametrize("number", ["123-45-6789", "001-01-0001", "772-23-1234"])
    def test_structurally_valid_ssn_is_still_redacted(self, redactor, number):
        # Widening the confirmation must not drop a real SSN: any number that
        # clears the area/group/serial rules still masks.
        assert redactor.validate(f"ssn {number} here") == "ssn [SSN] here"

    def test_overlapping_matches_collapse_to_leftmost_longest(self):
        # Two custom rules that both match the same digits: the longer span
        # should win and the shorter overlapping ones should be dropped, so a
        # value is never partly re-masked by a second rule.
        redactor = PIIRedactor(patterns={"LONG": r"\d{6}", "SHORT": r"\d{3}"})
        findings = redactor.detect("id 123456 end")
        assert len(findings) == 1
        assert findings[0]["type"] == "LONG"
        assert redactor.validate("id 123456 end") == "id [LONG] end"


class TestInvisibleCharacterEvasion:
    """PII split by a zero-width or bidi character still has to be masked.

    The injection and toxicity detectors fold these characters away before
    matching; the redactor used to scan the raw text, so a card or SSN with an
    invisible character wedged between its digits slipped through unmasked.
    """

    # Written as code points so the source stays readable: a zero-width space,
    # a left-to-right mark, and a word joiner.
    WEDGES = [chr(0x200B), chr(0x200E), chr(0x2060)]

    @pytest.mark.parametrize("wedge", WEDGES)
    def test_ssn_split_by_an_invisible_char_is_redacted(self, redactor, wedge):
        result = redactor.validate(f"ssn 123-45-67{wedge}89 on file")
        assert result == "ssn [SSN] on file"

    @pytest.mark.parametrize("wedge", WEDGES)
    def test_credit_card_split_by_an_invisible_char_is_redacted(self, redactor, wedge):
        # A valid Luhn card stays valid once the wedge is folded out, so the
        # checksum confirmation still passes and the card is masked.
        result = redactor.validate(f"card 4111 1111 1111{wedge} 1111 ok")
        assert result == "card [CREDIT_CARD] ok"

    @pytest.mark.parametrize("wedge", WEDGES)
    def test_email_split_by_an_invisible_char_is_redacted(self, redactor, wedge):
        # The leading "jo" used to survive as "jo[EMAIL]" because the match
        # started only after the wedge broke the local part.
        result = redactor.validate(f"write jo{wedge}hn@example.com now")
        assert result == "write [EMAIL] now"

    def test_wedge_inside_the_value_is_masked_with_it(self, redactor):
        # The invisible character sits between masked digits, so it is consumed
        # by the mask rather than left dangling next to it.
        assert chr(0x200B) not in redactor.validate(f"123-45-67{chr(0x200B)}89")

    def test_invisible_char_outside_any_pii_is_left_in_place(self, redactor):
        # A wedge that is not inside a value must not be swallowed: only the
        # span of a real match is replaced.
        assert redactor.validate(f"safe{chr(0x200B)} text") == f"safe{chr(0x200B)} text"

    def test_a_non_card_stays_untouched_even_when_split(self, redactor):
        # Folding the wedge must not turn a Luhn-failing 16-digit string into a
        # masked card; it still fails the checksum and survives verbatim.
        text = f"ref 4111-1111-1111-111{chr(0x200B)}2 here"
        assert redactor.validate(text) == text

    def test_email_with_a_homoglyph_in_the_local_part_is_redacted(self, redactor):
        # "john" written with a Greek omicron for the o. The fold maps it to
        # ASCII so the email matches, and the span maps back to the original,
        # so the homoglyph is masked with the value rather than left dangling.
        result = redactor.validate(f"write j{chr(0x03BF)}hn@example.com now")
        assert result == "write [EMAIL] now"
        assert chr(0x03BF) not in result


class TestEmailScanCost:
    """The email rule must stay linear on hostile input."""

    def test_long_run_without_an_at_sign_is_scanned_quickly(self, redactor):
        # "a.a.a..." is all local-part characters and contains no "@", the shape
        # that used to make the scan quadratic. 200 KB took about 48 seconds
        # before the length bounds went in.
        payload = "a." * 100_000
        start = time.perf_counter()
        assert redactor.detect(payload) == []
        assert time.perf_counter() - start < 1.0

    def test_long_domain_run_is_scanned_quickly(self, redactor):
        payload = "x@" + "b." * 100_000
        start = time.perf_counter()
        redactor.detect(payload)
        assert time.perf_counter() - start < 1.0

    def test_bounds_do_not_change_what_counts_as_an_email(self, redactor):
        for address in ("a@b.co", "first+tag@sub.domain.co.uk", "user_name@mail-server.io"):
            assert redactor.validate(f"write to {address} today") == "write to [EMAIL] today"
        for not_an_email in ("a@b", "@example.com", "user@localhost"):
            assert redactor.validate(not_an_email) == not_an_email


class TestFullwidthEvasion:
    """Compatibility look-alikes must not hide PII from the mask.

    The injection, toxicity, and secrets detectors fold NFKC before matching;
    the redactor used to only strip invisible characters, so an email written
    with a fullwidth "@" (or an entirely fullwidth local part) read as an email
    to a human but slipped past the literal "@" the pattern looks for.
    """

    @staticmethod
    def _fullwidth(s: str) -> str:
        # ASCII "!".."~" map onto the Halfwidth and Fullwidth Forms block at a
        # fixed 0xFEE0 offset; anything outside that range (a space) is left be.
        return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in s)

    def test_fullwidth_at_sign_in_an_email_is_redacted(self, redactor):
        result = redactor.validate("mail john.doe" + chr(0xFF20) + "example.com now")
        assert result == "mail [EMAIL] now"

    def test_fully_fullwidth_email_is_redacted(self, redactor):
        email = self._fullwidth("john.doe@example.com")
        assert email != "john.doe@example.com"
        result = redactor.validate(f"mail {email} now")
        assert result == "mail [EMAIL] now"
        # the whole fullwidth span is masked, not just an ASCII part of it
        assert chr(0xFF20) not in result

    def test_fullwidth_span_is_masked_without_leaving_look_alikes(self, redactor):
        # Mapping each match back to its original span has to cover every
        # fullwidth code point, so none survives next to the mask.
        email = self._fullwidth("a@b.co")
        assert redactor.validate(f"to {email}!") == "to [EMAIL]!"

    def test_plain_fullwidth_text_is_left_in_place(self, redactor):
        # Folding is for detection only: text with no PII comes back verbatim,
        # fullwidth characters and all.
        text = self._fullwidth("hello world")
        assert redactor.validate(text) == text
