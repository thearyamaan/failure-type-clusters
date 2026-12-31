"""A pretend language model stands in for the real one, and the steps are made up."""

import random
import re

from label import DEFINITIONS
from name_groups import JUDGE, NAME, OUT, READ, average, draw, judge, try_names

WORDS = ["fraction", "root", "slope", "logarithm"]
GROUPS = [i % 4 for i in range(120)]
TEXTS = [f"A step about a {WORDS[g]}, number {i}." for i, g in enumerate(GROUPS)]


def pretend(prompt, shape):
    """Names a group after its most common word, and picks the steps with that word."""
    steps = re.findall(r"Step \d+:\n(.*)", prompt)
    if "name" in shape["properties"]:
        words = [step.split("about a ")[1].split(",")[0] for step in steps]
        word = max(sorted(set(words)), key=words.count)
        return {"name": word, "description": f"Steps about a {word}."}
    word = re.search(r"Name: (.*)", prompt)[1]
    return {"steps": sorted(range(1, len(steps) + 1), key=lambda i: word not in steps[i - 1])[:5]}


def test_good_names_beat_random_groups():
    real, _ = average(try_names(TEXTS, GROUPS, 1, pretend, title="A"))
    mixed, _ = average(try_names(TEXTS, random.Random(1).sample(GROUPS, 120), 1, pretend, title="A, at random"))
    assert real == 1 and mixed < 0.75


def test_the_judge_never_gets_a_step_the_namer_read():
    for which in range(4):
        read, tests = draw(GROUPS, which, random.Random(which))
        assert len(read) == READ and all(GROUPS[i] == which for i in read)
        for steps, belongs in tests:
            assert not set(steps) & set(read) and sum(belongs) == len(steps) - OUT
            assert [GROUPS[i] == which for i in steps] == belongs


def test_a_small_group_is_left_out_and_said_so():
    records = try_names(TEXTS, [0] * 106 + [1] * 14, 1, pretend, title="A")
    assert records["A/1"] == {"size": 14, "name": None} and records["A/0"]["name"]


def test_the_questions_never_mention_my_labels():
    for name in DEFINITIONS:
        assert name == "other" or (name not in NAME.lower() and name not in JUDGE.lower())


def test_odd_answers_from_the_judge_are_cut_down():
    assert judge({"name": "x", "description": "y"}, ["a"] * 10, 5, lambda *_: {"steps": [3, 3, 0, 99, 1, 2, 4, 5, 6]}) == [2, 0, 1, 3, 4]


def test_a_stopped_run_carries_on():
    saved, asked = {}, []

    def counting(prompt, shape):
        asked.append(prompt)
        return pretend(prompt, shape)
    try_names(TEXTS, GROUPS, 1, counting, saved=saved, title="A")
    first = len(asked)
    del saved["A/2"]
    try_names(TEXTS, GROUPS, 1, counting, saved=saved, title="A")
    assert first == 20 and len(asked) == 25 and len(saved) == 4
