"""Text normalization and span redaction shared by the detectors."""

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

# Non-ASCII letters that render the same as an ASCII letter, so a keyword can be
# spelled with them to dodge a literal match while it still reads as English
# ("raci" + Cyrillic er looks like "racist"). NFKC keeps them, since a Cyrillic
# "a" is its own letter, not a compatibility form of the Latin one, so the fold
# below maps the common Cyrillic and Greek look-alikes to their ASCII letter.
# This is the Unicode confusables idea (UTS #39), narrowed to the pairs an
# attacker reaches for, not every confusable in the standard.
_CONFUSABLES: dict[str, str] = {
    chr(cp): ascii_ch
    for cp, ascii_ch in {
        # Cyrillic lowercase
        0x0430: "a",
        0x0435: "e",
        0x043E: "o",
        0x0440: "p",
        0x0441: "c",
        0x0443: "y",
        0x0445: "x",
        0x0455: "s",
        0x0456: "i",
        0x0458: "j",
        0x04BB: "h",
        # Cyrillic uppercase
        0x0410: "A",
        0x0412: "B",
        0x0415: "E",
        0x041A: "K",
        0x041C: "M",
        0x041D: "H",
        0x041E: "O",
        0x0420: "P",
        0x0421: "C",
        0x0422: "T",
        0x0423: "Y",
        0x0425: "X",
        0x0405: "S",
        0x0406: "I",
        0x0408: "J",
        # Greek uppercase
        0x0391: "A",
        0x0392: "B",
        0x0395: "E",
        0x0396: "Z",
        0x0397: "H",
        0x0399: "I",
        0x039A: "K",
        0x039C: "M",
        0x039D: "N",
        0x039F: "O",
        0x03A1: "P",
        0x03A4: "T",
        0x03A5: "Y",
        0x03A7: "X",
        # Greek lowercase omicron
        0x03BF: "o",
    }.items()
}


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Fold obfuscation tricks away, keeping a map back to the original text.

    Three folds, all aimed at an attacker who hides a value from a literal match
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
    * Confusable homoglyphs (``_CONFUSABLES``) map to the ASCII letter they
      imitate, so a keyword typed with a Cyrillic or Greek look-alike still
      matches. NFKC leaves these alone, so without the step a Cyrillic "o"
      wedged into a banned word reads as clean.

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
            folded.append(_CONFUSABLES.get(sub, sub))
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


def keep_leftmost_longest(spans: list[dict]) -> list[dict]:
    """Reduce overlapping spans to a non-overlapping set, sorted by position.

    Each span is a mapping with integer ``start`` and ``end`` keys. When two
    overlap, the one that starts earlier wins, and on a tie the longer span
    does, so a short rule never carves up a longer match it sits inside (an SSN
    rule splitting a credit-card number, say). The result is ordered by
    ``start``, ready to stitch into text.
    """
    ordered = sorted(spans, key=lambda s: (s["start"], -(s["end"] - s["start"])))
    kept: list[dict] = []
    last_end = -1
    for span in ordered:
        if span["start"] >= last_end:
            kept.append(span)
            last_end = span["end"]
    return kept


def mask_spans(text: str, spans: list[dict], template: str) -> str:
    """Replace each span in *text* with its label, leaving the rest untouched.

    ``spans`` must be non-overlapping and ordered by ``start`` (run them through
    :func:`keep_leftmost_longest` first). Each span carries a ``type`` that fills
    the ``{label}`` field of *template*; a template with no field is used as a
    fixed mask. Spans index the original *text*, so a value an attacker split
    with an invisible character is covered together with the character that hid
    it, rather than leaving the character dangling next to the mask.
    """
    out: list[str] = []
    cursor = 0
    for span in spans:
        start, end = span["start"], span["end"]
        out.append(text[cursor:start])
        out.append(template.format(label=span["type"]))
        cursor = end
    out.append(text[cursor:])
    return "".join(out)
