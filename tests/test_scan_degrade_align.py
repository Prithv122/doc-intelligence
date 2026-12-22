import cv2
import numpy as np
import pytest

from docintel.contracts import TextLine
from docintel.scan.align import align, map_back
from docintel.scan.degrade import LEVELS, degrade, page_seed, transform


def page() -> np.ndarray:
    image = np.full((1650, 1275), 255, np.uint8)
    image[800:830, 200:900] = 0
    return image


def test_s0_is_identity():
    np.testing.assert_array_equal(degrade(page(), LEVELS["s0"], 1), page())


def test_damage_is_deterministic_and_scales():
    level = LEVELS["s2"]
    first = degrade(page(), level, 7)
    np.testing.assert_array_equal(first, degrade(page(), level, 7))
    assert first.shape == (825, 638) and first.dtype == np.uint8
    assert not np.array_equal(first, degrade(page(), level, 8))


def test_seed_is_stable_and_distinct():
    assert page_seed("a", 0, "s1") == page_seed("a", 0, "s1")
    assert len({page_seed("a", 0, "s1"), page_seed("a", 1, "s1"), page_seed("a", 0, "s2")}) == 3


def test_rotation_sign_varies_with_seed():
    signs = {np.sign(transform((1650, 1275), LEVELS["s3"], s)[1, 0]) for s in range(20)}
    assert signs == {-1.0, 1.0}


def test_transform_matches_the_pixels():
    level = LEVELS["s3"]
    image = degrade(page(), level, 3)
    matrix = transform(page().shape, level, 3)
    ys, xs = np.nonzero(image < 90)
    expected = matrix @ np.array([550.0, 815.0, 1.0])
    assert np.allclose([xs.mean(), ys.mean()], expected, atol=2)


def forward(box, matrix):
    """The axis-aligned box a detector would give for `box` on the damaged page."""
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]]) @ matrix.T
    return (*corners.min(axis=0), *corners.max(axis=0))


RENDERED = [
    TextLine("alpha beta gamma delta", 2, (100, 100, 1100, 126), 0, 22),
    TextLine("second line of words", 2, (100, 132, 1000, 158), 23, 43),
    TextLine("third one", 2, (100, 164, 400, 190), 44, 53),
    TextLine("fourth", 2, (100, 220, 200, 246), 55, 61),
]
MATRIX = transform((1650, 1275), LEVELS["s3"], 3)


def seen(text, box):
    return TextLine(text, 0, forward(box, MATRIX))


def spans(lines):
    return [(line.text, line.source_start, line.source_end) for line in lines]


def test_map_back_undoes_rotation_and_scale():
    box = (100, 132, 1000, 158)
    # Whole-pixel page sizes stretch a page very slightly. A line is 26 pixels tall.
    assert np.allclose(map_back(forward(box, MATRIX), MATRIX), box, atol=0.05)


def test_align_rotated_page_keeps_every_span_and_sets_page():
    recognised = [seen(line.text, line.box) for line in reversed(RENDERED)]
    out = align(recognised, RENDERED, MATRIX, page=2)
    assert spans(out) == spans(RENDERED)
    assert {line.page for line in out} == {2}


def test_split_boxes_share_the_line_span_in_x_order():
    recognised = [
        seen("gamma delta", (620, 101, 1100, 127)),
        seen("alpha beta", (100, 99, 580, 125)),
    ]
    assert spans(align(recognised, RENDERED, MATRIX, page=2)) == [
        ("alpha beta", 0, 22),
        ("gamma delta", 0, 22),
    ]


def test_merged_box_takes_both_spans():
    out = align([seen("merged", (100, 100, 1100, 158))], RENDERED, MATRIX, page=2)
    assert spans(out) == [("merged", 0, 43)]


def test_padded_box_does_not_spill_into_neighbours():
    out = align([seen("x", (95, 127, 1005, 163))], RENDERED, MATRIX, page=2)
    assert spans(out) == [("x", 23, 43)]


def test_spurious_box_is_unmatched_and_missing_line_is_absent():
    recognised = [seen("third one", RENDERED[2].box), seen("speck", (600, 900, 640, 920))]
    out = align(recognised, RENDERED, MATRIX, page=2)
    assert spans(out) == [("third one", 44, 53), ("speck", -1, -1)]


@pytest.mark.parametrize("name", ["s0", "s1", "s2", "s3"])
def test_levels_are_named(name):
    assert LEVELS[name].name == name
    assert cv2.__version__
