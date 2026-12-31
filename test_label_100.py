import pytest

from label_100 import make, read_answers

ROWS = [{"key": f"algebra-000{n}/1", "problem": "Find $x$.", "steps": ["Let $x$ be 1. ", "Then $x = 2$. ", "Later."], "wrong": n} for n in (1, 2)]


def test_the_page_stops_at_the_wrong_step_and_gives_nothing_away():
    page = make(ROWS, "v1")
    assert r"Then \\(x = 2\\)." in page
    assert "Later." not in page and "algebra-000" not in page and "__" not in page


def test_answers_go_back_to_the_right_steps():
    assert read_answers("LABELS v1 1:1 2:4", ROWS) == {"algebra-0001/1": "calculation error", "algebra-0002/1": "misread the problem"}
    assert read_answers("LABELS v1 1:- 2:6", ROWS) == {"algebra-0002/1": "other"}


def test_a_cut_off_paste_is_refused():
    with pytest.raises(AssertionError):
        read_answers("LABELS v1 1:1", ROWS)
