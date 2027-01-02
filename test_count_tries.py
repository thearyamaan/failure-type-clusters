import pandas as pd

from count_tries import TRIES, count, endings


def test_how_a_try_ended():
    marked = pd.DataFrame({"problem_id": "p", "try": range(5), "finished": [True, True, True, False, False],
                           "answer": ["4", "5", "", "", "4"], "correct": [True, False, False, False, True], "solution": "..."})
    assert endings(marked)["ended"].tolist() == ["right", "wrong", "no answer", "cut off", "right"]
    assert "solution" not in endings(marked)


def test_only_problems_it_usually_solves_are_counted():
    often = [("p", "right")] * 8 + [("p", "wrong")] * 7 + [("p", "cut off")]
    rarely = [("q", "right")] * 7 + [("q", "wrong")] * 9
    share, wrong = count(pd.DataFrame(often + rarely, columns=["problem_id", "ended"]))
    assert share == 15 / 32 and wrong == 7


def test_the_numbers_in_the_paper():
    tries = pd.read_csv(TRIES)
    share, wrong = count(tries)
    assert (len(tries), f"{share:.0%}", wrong) == (16000, "69%", 1514)
