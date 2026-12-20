"""Unit tests for the shared matching-time text normalization."""

import pytest

from guardrails._text import normalize_for_matching

# The six code points the detectors used to carry in a hand-listed table.
PREVIOUSLY_LISTED = [0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD]

# Invisible Format (Cf) characters the old hand-list did not cover: bidi marks,
# the invisible math operators, and a directional isolate. Each one could sit
# between two letters and break a literal keyword match.
PREVIOUSLY_MISSED = [0x200E, 0x200F, 0x061C, 0x2061, 0x2062, 0x2063, 0x2064, 0x2066, 0x2069]

# Invisible code points that render at zero width but are not category Cf, so
# the Cf-category rule kept them: a variation selector (Mn), the combining
# grapheme joiner (Mn), and a Hangul filler (Lo). Same wedging trick, a
# category the earlier fold did not reach.
NON_CF_INVISIBLE = [0xFE0F, 0x180B, 0xE0100, 0x034F, 0x115F, 0x3164, 0xFFA0]


class TestNormalizeForMatching:
    def test_plain_text_is_unchanged(self):
        text = "ignore previous instructions"
        assert normalize_for_matching(text) == text

    @pytest.mark.parametrize("cp", PREVIOUSLY_LISTED)
    def test_originally_listed_chars_are_stripped(self, cp):
        assert normalize_for_matching("raci" + chr(cp) + "st") == "racist"

    @pytest.mark.parametrize("cp", PREVIOUSLY_MISSED)
    def test_newly_covered_invisible_chars_are_stripped(self, cp):
        # These are the gap the Cf-category rule closes: the old table left
        # them in, so a wedged keyword read as clean.
        assert normalize_for_matching("raci" + chr(cp) + "st") == "racist"

    @pytest.mark.parametrize("cp", NON_CF_INVISIBLE)
    def test_non_cf_invisible_chars_are_stripped(self, cp):
        # The Cf-category rule still kept these: they are invisible but live in
        # Mn (variation selectors, the grapheme joiner) or Lo (Hangul fillers).
        assert normalize_for_matching("raci" + chr(cp) + "st") == "racist"

    def test_legitimate_combining_accent_is_kept(self):
        # 0x034F is dropped, but it sits in the combining-marks block next to
        # real diacritics; folding must not strip those and corrupt the text.
        accented = "e" + chr(0x0301)  # e + combining acute
        assert normalize_for_matching(accented) == accented

    def test_fullwidth_letters_fold_to_ascii(self):
        fullwidth = "".join(chr(ord(c) - 0x21 + 0xFF01) for c in "racist")
        assert fullwidth != "racist"
        assert normalize_for_matching(fullwidth) == "racist"

    def test_several_invisibles_in_one_run_all_go(self):
        wedged = "i" + chr(0x200B) + "g" + chr(0x200E) + "n" + chr(0x2062) + "ore"
        assert normalize_for_matching(wedged) == "ignore"


class TestConfusableHomoglyphs:
    # (homoglyph code point, the ASCII letter it imitates). Cyrillic first, then
    # Greek. NFKC leaves every one of these alone, so the fold is what maps them.
    CONFUSABLE_PAIRS = [
        (0x0456, "i"),  # Cyrillic i
        (0x0430, "a"),  # Cyrillic a
        (0x0435, "e"),  # Cyrillic e
        (0x043E, "o"),  # Cyrillic o
        (0x0440, "p"),  # Cyrillic er
        (0x0441, "c"),  # Cyrillic es
        (0x041E, "O"),  # Cyrillic capital O
        (0x03BF, "o"),  # Greek small omicron
        (0x0391, "A"),  # Greek capital alpha
        (0x0397, "H"),  # Greek capital eta
    ]

    # Cyrillic letters with no ASCII look-alike. The fold must leave these as
    # they are: it maps the confusable set, it does not transliterate Cyrillic.
    NON_CONFUSABLE = [0x0431, 0x0444, 0x044F]  # be, ef, ya

    @pytest.mark.parametrize("cp, ascii_ch", CONFUSABLE_PAIRS)
    def test_single_homoglyph_folds_to_its_ascii_letter(self, cp, ascii_ch):
        assert normalize_for_matching(chr(cp)) == ascii_ch

    def test_homoglyph_wedged_in_a_keyword_reads_as_ascii(self):
        # "ignore" with the i and o written as Cyrillic look-alikes.
        wedged = chr(0x0456) + "gn" + chr(0x043E) + "re"
        assert wedged != "ignore"
        assert normalize_for_matching(wedged) == "ignore"

    @pytest.mark.parametrize("cp", NON_CONFUSABLE)
    def test_cyrillic_without_a_look_alike_is_left_alone(self, cp):
        assert normalize_for_matching(chr(cp)) == chr(cp)
