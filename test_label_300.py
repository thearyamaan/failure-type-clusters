import json
import socket
import sys
import threading
import urllib.error
import urllib.request

import pytest

import label_300
from choose_steps import choose
from label_300 import final_labels, first_unfinished, load_labels, make_page, make_server, pick_again, save_label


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


def test_redoing_the_last_sitting_starts_blank_and_keeps_the_first_answers(tmp_path, monkeypatch):
    rows = [row(n) for n in range(326)]
    steps, first, redo = tmp_path / "steps.jsonl", tmp_path / "first.csv", tmp_path / "redo.csv"
    steps.write_text("\n".join(map(json.dumps, rows)))
    first.write_text("key,label,labelled_at\n" + "".join(f"{step['key']},other,2027-01-01T18:00:00\n" for step in rows))
    before, seen = first.read_text(), {}

    class Stop:
        def __init__(self, rows, path):
            seen.update(rows=rows, path=path)

        def serve_forever(self):
            raise KeyboardInterrupt
    for name, value in {"STEPS": steps, "LABELS": first, "REDO": redo, "make_server": Stop}.items():
        monkeypatch.setattr(label_300, name, value)
    monkeypatch.setattr(label_300.load_labels, "__defaults__", (first,))
    monkeypatch.setattr(sys, "argv", ["label_300.py", "redo"])
    label_300.main()
    assert seen["rows"] == rows[300:] and seen["path"] == redo
    assert first.read_text() == before


def test_an_idle_connection_does_not_block_the_page(tmp_path):
    server = make_server(ROWS, tmp_path / "labels.csv", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(server.server_address):
            page = urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/1", timeout=5)
            assert page.status == 200
    finally:
        server.shutdown()


def test_the_last_sittings_second_answers_replace_its_first_ones(tmp_path):
    rows, first, redo = [row(n) for n in range(326)], tmp_path / "first.csv", tmp_path / "redo.csv"
    first.write_text("key,label,labelled_at\n" + "".join(f"{step['key']},other,x\n" for step in rows))
    redo.write_text("key,label,labelled_at\n" + "".join(f"{step['key']},calculation error,x\n" for step in rows[300:325]))
    with pytest.raises(SystemExit, match="1 steps"):
        final_labels(rows, first, redo)
    with redo.open("a") as file:
        file.write(f"{rows[325]['key']},calculation error,x\n")
    labels = [line["label"] for line in final_labels(rows, first, redo).values()]
    assert labels == ["other"] * 300 + ["calculation error"] * 26
