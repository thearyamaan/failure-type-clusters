import json
import threading
import urllib.error
import urllib.request

import pytest

from choose_steps import choose
from label_300 import first_unfinished, load_labels, make_page, make_server, pick_again, save_label


def row(n, wrong=2):
    return {"key": f"algebra-{n:04d}/1", "problem": "Find $x$.", "steps": ["Let $x$ be 1. ", "Then $x = 2$. ", "Later."], "wrong": wrong}


ROWS = [row(n) for n in range(120)]


def test_the_second_persons_steps_come_first_and_300_have_a_step_before():
    second = [row(n, wrong=1 if n < 26 else 3) for n in range(100)]
    settled = second + [row(n, wrong=1 if n % 4 == 0 else 2) for n in range(100, 500)]
    chosen = choose(second, settled)
    assert chosen[:100] == second
    assert sum(step["wrong"] > 1 for step in chosen) == 300
    assert all(step["wrong"] > 1 for step in chosen[100:])
    assert len({step["key"] for step in chosen}) == len(chosen) == 326
    assert choose(second, settled[:250]) == chosen[:len(choose(second, settled[:250]))]  # later answers only add steps at the end


def test_the_page_stops_at_the_wrong_step():
    page = make_page(ROWS, 1, {})
    assert r"Then \\(x = 2\\)." in page and "Later." not in page and "__STATE__" not in page


def test_labels_are_saved_at_once_and_can_be_changed(tmp_path):
    path = tmp_path / "labels" / "x.csv"
    save_label(ROWS[0]["key"], "other", path)
    save_label(ROWS[1]["key"], "calculation error", path)
    save_label(ROWS[0]["key"], "misread the problem", path)
    assert {key: line["label"] for key, line in load_labels(path).items()} == {
        ROWS[0]["key"]: "misread the problem", ROWS[1]["key"]: "calculation error"}


def test_it_opens_at_the_first_unfinished_sitting():
    done = {step["key"]: {} for step in ROWS[:50]}
    assert first_unfinished(ROWS, {}) == 1
    assert first_unfinished(ROWS, done) == 2
    assert first_unfinished(ROWS, {step["key"]: {} for step in ROWS}) == 3


def test_the_server_saves_only_real_answers(tmp_path):
    path = tmp_path / "x.csv"
    server = make_server(ROWS, path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def send(answer, kind="application/json"):
        return urllib.request.urlopen(urllib.request.Request(url + "/save", json.dumps(answer).encode(), {"Content-Type": kind})).read()
    try:
        assert send({"key": ROWS[60]["key"], "label": "other"}) == b"saved"
        for answer, kind in (({"key": "x", "label": "other"}, "application/json"), ({"key": ROWS[1]["key"], "label": "x"}, "application/json"),
                             ({"key": ROWS[1]["key"], "label": "other"}, "text/plain")):
            with pytest.raises(urllib.error.HTTPError):
                send(answer, kind)
        assert list(load_labels(path)) == [ROWS[60]["key"]]
        assert '"label": "other"' in urllib.request.urlopen(url + "/2").read().decode()
    finally:
        server.shutdown()


def test_thirty_steps_come_back_only_after_all_are_labelled():
    rows = [row(n) for n in range(300)]
    labels = {step["key"]: {"label": "other"} for step in rows}
    chosen = pick_again(rows, labels)
    assert len({step["key"] for step in chosen}) == 30 and chosen == pick_again(rows, labels)
    assert '"label": "other"' not in make_page(chosen, 1, {})  # the first label isn't on the page
    with pytest.raises(SystemExit):
        pick_again(rows[:299], labels)  # the list isn't complete
    del labels[rows[0]["key"]]
    with pytest.raises(SystemExit):
        pick_again(rows, labels)
