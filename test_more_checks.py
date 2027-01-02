import numpy as np
import pytest

from groups import rand_index
from more_checks import lead, score_pairs


def test_counting_every_pair_gives_the_ordinary_score():
    rng = np.random.default_rng(1)
    labels, groups = rng.integers(0, 4, 80), rng.integers(0, 3, 80)
    assert score_pairs(labels, groups, np.ones((80, 80), bool)) == pytest.approx(rand_index(labels, groups))


def test_pairs_left_out_do_not_count():
    labels, groups = np.array([0, 0, 1, 1, 0, 1]), np.array([0, 0, 1, 1, 1, 0])
    first_four = np.zeros((6, 6), bool)
    first_four[:4, :4] = True
    assert score_pairs(labels, groups, first_four) == pytest.approx(1)
    assert score_pairs(labels, groups, np.ones((6, 6), bool)) < 1


def test_the_lead_is_positive_when_only_one_way_follows_the_labels():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 3, 60)
    gap, low, high = lead(labels, labels, rng.integers(0, 3, 60), np.arange(60))
    assert 0 < low < gap < high
