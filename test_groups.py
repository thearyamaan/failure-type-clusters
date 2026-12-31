"""Everything here uses made-up numbers. No real step is grouped."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from groups import by_chance, draws, four_ways, group, rand_index, ranges
from states import make_spaces, same_place, step_ranges


def made_up(n=300, size=64, seed=0):
    """Mistakes of 6 kinds in 6 topics. The topic is large in both steps; the kind of mistake only shows in the wrong step."""
    rng = np.random.default_rng(seed)
    kind, topic = rng.integers(0, 6, n), rng.integers(0, 6, n)
    topics, kinds, habits = rng.normal(size=(6, size)) * 10, rng.normal(size=(6, size)) * 3, rng.normal(size=(6, size)) * 8
    habit = rng.integers(0, 6, n)  # an ordinary change that has nothing to do with the mistake
    before = topics[topic] + rng.normal(size=(n, size)) * 0.5
    wrong = before + kinds[kind] + habits[habit] + rng.normal(size=(n, size)) * 0.5
    usual = habits[habit] + rng.normal(size=(n, size)) * 0.5
    states = {"before": before, "wrong": wrong, "usual": usual}
    return {name: np.repeat(x[:, None], 4, axis=1) for name, x in states.items()}, kind, topic, habit


def test_each_way_finds_what_it_should():
    states, kind, topic, habit = made_up()
    grouped = {way: group(vectors) for way, vectors in four_ways(make_spaces(states), ["x = 1", "y + 2"] * 150).items()}
    assert rand_index(kind, grouped["C"]) > 0.9           # topic and habit both taken away
    assert rand_index(habit, grouped["B"]) > 0.5          # topic taken away, the habit still in the way
    assert rand_index(kind, grouped["A"]) < 0.3
    assert abs(rand_index(kind, grouped["D"])) < 0.05     # the text says nothing here


def test_taking_the_same_thing_from_every_step_changes_nothing():
    states = made_up()[0]
    same = {**states, "usual": np.ones_like(states["usual"]) * 5}
    ways = four_ways(make_spaces(same), ["x = 1", "y + 2"] * 150)
    assert adjusted_rand_score(group(ways["B"]), group(ways["C"])) == pytest.approx(1)


def test_the_score_is_the_usual_adjusted_rand_index():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = rng.integers(0, 6, 80), rng.integers(0, 4, 80)
        assert rand_index(a, b) == pytest.approx(adjusted_rand_score(a, b))
    assert rand_index([0, 0, 1, 1], [1, 1, 0, 0]) == 1


def test_a_step_drawn_twice_is_not_compared_with_itself():
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 6, 300), rng.integers(0, 6, 300)
    weights = list(draws(range(300), 400))
    plain = np.mean([adjusted_rand_score(np.repeat(a, w), np.repeat(b, w)) for w in weights])
    ours = np.mean([rand_index(a, b, w) for w in weights])
    assert abs(ours - rand_index(a, b)) < 0.002 < plain - rand_index(a, b)


def test_shuffled_labels_score_about_zero():
    rng = np.random.default_rng(3)
    average, high = by_chance(rng.integers(0, 6, 300), rng.integers(0, 6, 300))
    assert abs(average) < 0.002 and 0 < high < 0.05


def test_the_range_holds_the_true_score_about_95_times_in_100():
    rng = np.random.default_rng(4)

    def sample(n):  # the group follows the kind of mistake 45% of the time
        kind = rng.integers(0, 6, n)
        return kind, np.where(rng.random(n) < 0.45, kind, rng.integers(0, 6, n))
    truth = rand_index(*sample(200_000))
    inside = 0
    for _ in range(100):
        kind, groups = sample(300)
        (low, high), = ranges(kind, {"A": groups}, range(300), times=200)[0].values()
        inside += low <= truth <= high
    assert 88 <= inside <= 100


def test_two_mistakes_on_one_problem_are_drawn_together():
    for weights in draws(["p", "q", "p", "r"], 50):
        assert weights[0] == weights[2] and weights.sum() >= 3


def test_steps_are_found_in_the_text_without_their_blank_lines():
    steps = ["First.\n\n", "  Then x = 2.\n\n", "Done."]
    text, places = step_ranges("PROMPT ", steps)
    assert text == "PROMPT " + "".join(steps)
    assert [text[a:b] for a, b in places] == ["First.", "Then x = 2.", "Done."]


def test_the_ordinary_change_comes_from_the_same_place():
    correct = ["a\n\nb\n\nc", "only one step", "a\n\nb"] + ["a\n\nb\n\nc\n\nd"] * 10
    found = same_place(correct, 3)
    assert [place for _, place in found] == [3, 2] + [3] * 6
