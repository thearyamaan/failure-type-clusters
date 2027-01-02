import json

import numpy as np
import pytest

import check_labels
from check_labels import kappa, match
from label import DEFINITIONS

NAMES = list(DEFINITIONS)


def test_kappa_and_its_range():
    assert kappa(NAMES * 10, NAMES * 10, times=50) == (1, 1, 1)
    score, low, high = kappa(NAMES * 20, (NAMES[:3] + NAMES[4:] + NAMES[3:4]) * 20, times=200)
    assert low < score < high and score == pytest.approx((0.5 - 1 / 6) / (1 - 1 / 6))


def test_our_labels_are_scored_like_the_groups():
    steps = [f"p-{i}" for i in range(60)]
    assert match(NAMES * 10, NAMES * 10, steps) == (1, 1, 1)
    score, low, high = match(NAMES * 10, np.random.default_rng(0).permutation(NAMES * 10), steps)
    assert low < score < high and abs(score) < 0.1


@pytest.mark.filterwarnings("ignore:invalid value")  # two steps are too few for a range
def test_their_answers_stay_closed_until_mine_are_done(tmp_path, monkeypatch, capsys):
    rows = [{"key": f"p-{i}/1"} for i in range(3)]
    steps, answers = tmp_path / "steps.jsonl", tmp_path / "answers.txt"
    steps.write_text("".join(json.dumps(row) + "\n" for row in rows))
    answers.write_text("LABELS v1 1:1 2:4 3:-")
    monkeypatch.setattr(check_labels, "STEPS", steps)
    monkeypatch.setattr(check_labels, "SAVED", tmp_path / "second.csv")
    monkeypatch.setattr(check_labels, "load_labels", lambda: {"p-0/1": {"label": NAMES[0]}})
    with pytest.raises(SystemExit, match="1 are left"):
        check_labels.main(answers)
    assert not (tmp_path / "second.csv").exists() and capsys.readouterr().out == ""
    monkeypatch.setattr(check_labels, "load_labels", lambda: {"p-0/1": {"label": NAMES[0]}, "p-1/1": {"label": NAMES[3]}})
    check_labels.main(answers)
    assert "2 steps, the same label on 100%, kappa 1.00" in capsys.readouterr().out
