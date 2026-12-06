"""Text normalization shared by the pattern and keyword detectors."""

from __future__ import annotations

import unicodedata

# Invisible code points that Unicode marks Default_Ignorable but that are not
# category Cf, so the Cf check below keeps them. They render at zero width just
# like the Format characters, so an attacker can wedge one inside a keyword to
# break a literal match while it stays invisible to a reader: variation
# selectors (including the Mongolian and supplementary ranges), the combining
# grapheme joiner, and the Hangul fillers (category Lo, but blank on screen).
_INVISIBLE_IGNORABLE: frozenset[int] = frozenset(
    {0x034F, 0x115F, 0x1160, 0x3164, 0xFFA0}
    | set(range(0xFE00, 0xFE10))
    | set(range(0x180B, 0x180E))
    | set(range(0xE0100, 0xE01F0))
)


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Fold obfuscation tricks away, keeping a map back to the original text.

    Two folds, both aimed at an attacker who hides a value from a literal match
    while it still reads normally to a human:

    * Invisible, zero-width code points are dropped: the Unicode Format (Cf)
      control codes (a zero-width space in "ig...nore", a left-to-right mark
      between two digits of a card) together with the Default_Ignorable code
      points outside that category (``_INVISIBLE_IGNORABLE``: variation
      selectors, the combining grapheme joiner, the Hangul fillers), which
      render just as blank but a category check alone would let through.
    * Every surviving character is folded with NFKC, so a compatibility form
      (a fullwidth Latin letter, a fullwidth "@") collapses to the ASCII the
      patterns are written against.

    Returns the folded text and a list whose i-th entry is the index in *text*
    of the character the i-th folded character came from. NFKC is applied one
    character at a time so each folded character keeps a single source index: a
    detector that masks in place, as the PII redactor does, runs its regex on
    the folded text and maps each match span back through this list, so a value
    split by an invisible character or written in fullwidth digits is still
    masked over its original span.
    """
    folded: list[str] = []
    index_map: list[int] = []
    for index, ch in enumerate(text):
        # ASCII is NFKC-stable and never a Format character, so the common path
        # skips both table lookups. This runs per character on every request.
        if ch.isascii():
            folded.append(ch)
            index_map.append(index)
            continue
        if unicodedata.category(ch) == "Cf" or ord(ch) in _INVISIBLE_IGNORABLE:
            continue
        for sub in unicodedata.normalize("NFKC", ch):
            folded.append(sub)
            index_map.append(index)
    return "".join(folded), index_map


def normalize_for_matching(text: str) -> str:
    """Fold obfuscation tricks away before a detector matches against text.

    Applies the same fold as :func:`normalize_with_map` (drop invisible
    characters, then NFKC), for detectors that match the whole string and never
    map a result back to a span. They have no use for the index map, so it is
    dropped here; the original text is still passed on unchanged.
    """
    return normalize_with_map(text)[0]
