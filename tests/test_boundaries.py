import pytest

from logit_monitor.boundaries import Boundary, find_boundaries, subsample


def kinds(text):
    return [(b.pos, b.kind) for b in find_boundaries(text)]


def test_empty_text_has_only_the_start():
    assert find_boundaries("") == [Boundary(0, "start")]


def test_punctuation_followed_by_more_text_on_the_line():
    text = "First one. Second one! Third?"
    assert kinds(text) == [(0, "start"), (10, "punct"), (22, "punct")]
    for b in find_boundaries(text)[1:]:
        assert text[b.pos] == " "


def test_each_new_line_is_a_boundary():
    text = "Line one\nLine two\n\n  Line three"
    assert kinds(text) == [
        (0, "start"),
        (text.index("Line two"), "newline"),
        (text.index("Line three"), "newline"),
    ]


def test_period_before_a_newline_gives_one_boundary_not_two():
    text = "A b c.\nD e f."
    assert kinds(text) == [(0, "start"), (7, "newline")]


def test_trailing_newline_is_a_boundary_at_the_end():
    text = "All done.\n"
    assert kinds(text) == [(0, "start"), (len(text), "newline")]


def test_abbreviations_are_not_sentence_ends():
    text = "Use e.g. a hammer. Then stop."
    assert kinds(text) == [(0, "start"), (text.index(" Then"), "punct")]


def test_list_markers_are_not_sentence_ends():
    text = "1. First item\n2. Second item"
    assert kinds(text) == [(0, "start"), (text.index("2."), "newline")]


def test_decimals_are_not_sentence_ends():
    assert kinds("Pi is 3.14 roughly") == [(0, "start")]


def test_closing_quote_stays_with_its_sentence():
    text = 'He said "stop." Then left.'
    assert kinds(text) == [(0, "start"), (text.index(" Then"), "punct")]


def test_lead_is_a_space_only_after_punctuation():
    assert Boundary(5, "punct").lead == " "
    assert Boundary(0, "start").lead == ""
    assert Boundary(9, "newline").lead == ""


def test_subsample_keeps_both_ends_and_the_requested_count():
    items = list(range(100))
    picked = subsample(items, 10)
    assert len(picked) == 10
    assert picked[0] == 0 and picked[-1] == 99
    assert picked == sorted(picked)
    assert subsample(items, 500) == items
    assert subsample(items, 1) == [0]
    with pytest.raises(ValueError):
        subsample(items, 0)


def test_max_boundaries_caps_the_count_and_keeps_the_start():
    text = "One. " * 50 + "End"
    capped = find_boundaries(text, max_boundaries=8)
    assert len(capped) == 8
    assert capped[0] == Boundary(0, "start")
