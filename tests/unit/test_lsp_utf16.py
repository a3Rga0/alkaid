"""Unit tests for UTF-16 code unit column arithmetic.

The protocol counts columns in UTF-16 code units; Python strings count
characters. For BMP text (every Chinese character in common use) the two
agree; for supplementary-plane text (emoji, rare Han, math alphanumerics)
one Python character is two code units, and an arithmetic that ignores
that silently misplaces every column after the first emoji on a line.
These tests pin exact values on both kinds and the two-direction
round-trip on every boundary.
"""

from __future__ import annotations

import pytest

from alkaid.lsp.manager import char_index_to_utf16, utf16_to_char_index

BMP_TEXT = "汉字abc"
ASTRAL_TEXT = "a😀b"
ALL_ASTRAL = "𝕒👍𝕓😀"


def test_bmp_offsets_are_identity() -> None:
    # BMP characters are one code unit each: offsets equal indexes.
    # "汉字abc" is five characters, so boundaries are 0..5.
    assert [char_index_to_utf16(BMP_TEXT, i) for i in range(len(BMP_TEXT) + 1)] == [
        0,
        1,
        2,
        3,
        4,
        5,
    ]


def test_supplementary_characters_count_two_units() -> None:
    # 'a' (1) + emoji (2) + 'b' (1): three characters, four code units.
    assert len(ASTRAL_TEXT) == 3
    assert [char_index_to_utf16(ASTRAL_TEXT, i) for i in range(4)] == [0, 1, 3, 4]


def test_all_astral_offsets_double() -> None:
    expected = [0, 2, 4, 6, 8]
    assert [char_index_to_utf16(ALL_ASTRAL, i) for i in range(len(ALL_ASTRAL) + 1)] == (
        expected
    )


def test_utf16_to_char_index_known_values() -> None:
    assert utf16_to_char_index(ASTRAL_TEXT, 0) == 0
    assert utf16_to_char_index(ASTRAL_TEXT, 1) == 1
    assert utf16_to_char_index(ASTRAL_TEXT, 3) == 2
    assert utf16_to_char_index(ASTRAL_TEXT, 4) == 3
    assert utf16_to_char_index(ALL_ASTRAL, 6) == 3


def test_mid_surrogate_offset_lands_on_next_boundary() -> None:
    # Offset 2 sits inside the emoji's surrogate pair; the only sane
    # answer is the boundary the pair ends on: index 2, the 'b'.
    assert utf16_to_char_index(ASTRAL_TEXT, 2) == 2


def test_roundtrip_every_boundary_both_directions() -> None:
    for text in (BMP_TEXT, ASTRAL_TEXT, ALL_ASTRAL, "", "🎉🎊汉", "éx"):
        for i in range(len(text) + 1):
            offset = char_index_to_utf16(text, i)
            assert utf16_to_char_index(text, offset) == i, (text, i)


def test_offset_past_end_clamps() -> None:
    assert utf16_to_char_index("abc", 99) == 3
    assert utf16_to_char_index("", 0) == 0


def test_out_of_range_rejected() -> None:
    with pytest.raises(ValueError):
        char_index_to_utf16("abc", 4)
    with pytest.raises(ValueError):
        char_index_to_utf16("abc", -1)
    with pytest.raises(ValueError):
        utf16_to_char_index("abc", -1)
