"""Text normalization shared by the pattern and keyword detectors."""

from __future__ import annotations

import unicodedata


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Fold obfuscation tricks away, keeping a map back to the original text.

    Two folds, both aimed at an attacker who hides a value from a literal match
    while it still reads normally to a human:

    * Unicode Format (Cf) characters -- the zero-width and bidirectional control
      codes wedged inside a value (a zero-width space in "ig...nore", a
      left-to-right mark between two digits of a card) -- are dropped.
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
        if unicodedata.category(ch) == "Cf":
            continue
        for sub in unicodedata.normalize("NFKC", ch):
            folded.append(sub)
            index_map.append(index)
    return "".join(folded), index_map


def normalize_for_matching(text: str) -> str:
    """Fold obfuscation tricks away before a detector matches against text.

    Applies the same fold as :func:`normalize_with_map` (drop Cf characters,
    then NFKC), for detectors that match the whole string and never map a
    result back to a span. They have no use for the index map, so it is
    dropped here; the original text is still passed on unchanged.
    """
    return normalize_with_map(text)[0]
