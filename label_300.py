"""Name the mistake in every first wrong step, in the browser, 50 at a time.

    python label_300.py       opens the first sitting that isn't finished
    python label_300.py 3     opens the third sitting
    python label_300.py again    30 of the labelled steps once more, to see how often I agree with myself
    python label_300.py redo     the last sitting from the start, because I agreed with myself on fewer than 24 of those 30

Every answer is saved straight to a file in labels/, so you can stop and carry on later. The repeats go in files
of their own, and the page never shows the first answers.
The page never loads the second person's labels or any groups.
"""

import csv
import json
import random
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from choose_steps import WITH_A_STEP_BEFORE
from label import DEFINITIONS
from label_100 import EXAMPLES
from maths_text import tidy

PORT = 8767
ROOT = Path(__file__).parent
STEPS = ROOT / "data" / "first_wrong_steps.jsonl"
LABELS = ROOT / "labels" / "round2_labels.csv"
AGAIN = ROOT / "labels" / "round2_labels_again.csv"
REDO = ROOT / "labels" / "round2_labels_redo.csv"
IN_ONE_SITTING = 50


def load_labels(path=LABELS):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as file:
        return {row["key"]: row for row in csv.DictReader(file)}


def save_label(key, label, path=LABELS):
    labels = load_labels(path)
    labels[key] = {"key": key, "label": label, "labelled_at": datetime.now().isoformat(timespec="seconds")}
    path.parent.mkdir(exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    with open(unfinished, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["key", "label", "labelled_at"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(labels.values())
    unfinished.replace(path)


def sittings(rows):
    return [rows[start:start + IN_ONE_SITTING] for start in range(0, len(rows), IN_ONE_SITTING)]


def first_unfinished(rows, labels):
    """Return the number of the first sitting with a step that has no label, or the last one if all are done."""
    parts = sittings(rows)
    return next((n for n, part in enumerate(parts, 1) if any(row["key"] not in labels for row in part)), len(parts))


def stop_if_unfinished(rows, labels):
    """Stop the program unless the list has its 300 steps with a step before them, and every step has a label."""
    have = sum(row["wrong"] > 1 for row in rows)
    if have < WITH_A_STEP_BEFORE:
        sys.exit(f"The list isn't complete yet: {have} of {WITH_A_STEP_BEFORE} steps with a step before them.")
    left = sum(row["key"] not in labels for row in rows)
    if left:
        sys.exit(f"{left} of {len(rows)} steps still need a label.")


def final_labels(rows, first=LABELS, redo=REDO):
    """Return the labels to score against: my first ones, with the last sitting's second answers in place of its first."""
    labels, again = load_labels(first), load_labels(redo)
    stop_if_unfinished(rows, labels)
    left = sum(row["key"] not in again for row in sittings(rows)[-1])
    if left:
        sys.exit(f"{left} steps of the last sitting still have to be redone.")
    return {**labels, **again}


def pick_again(rows, labels, count=30, seed=42):
    """Return 30 steps to label a second time, at random. They're the same ones each time it's called."""
    stop_if_unfinished(rows, labels)
    return random.Random(seed).sample(rows, count)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>What kind of mistake?</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
 body{font:16px/1.55 system-ui,sans-serif;color:#1c1c1a;background:#faf9f6;margin:0}
 main{max-width:820px;margin:0 auto;padding:0 20px 60px}
 header{position:sticky;top:0;z-index:1;background:#faf9f6;border-bottom:1px solid #cfccc4;padding:10px 0;display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center;justify-content:space-between}
 #error{color:#a3271a;width:100%} #error:empty{display:none}
 nav{display:flex;flex-wrap:wrap;gap:4px 14px;margin:14px 0} nav a{color:#2a5bd7} nav b{color:#1c1c1a}
 table{border-collapse:collapse;font-size:15px;margin:14px 0}
 th,td{text-align:left;vertical-align:top;padding:7px 14px 7px 0;border-top:1px solid #cfccc4}
 th{white-space:nowrap} td:last-child{color:#55534d}
 section{border-top:1px solid #cfccc4;padding:18px 0 26px;scroll-margin-top:60px}
 h2{font-size:17px;margin:0 0 6px}
 h3{font-size:13px;font-weight:600;color:#66645e;margin:14px 0 4px}
 div.text{white-space:pre-wrap;overflow-wrap:anywhere;overflow-x:auto;overflow-y:hidden}
 .before{color:#55534d}
 .wrong{background:#fff;border:2px solid #c2452d;border-radius:8px;padding:10px 14px}
 .choices{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
 button{font:inherit;color:inherit;background:#fff;border:1px solid #cfccc4;border-radius:8px;cursor:pointer;padding:7px 13px}
 button:hover,button:focus-visible{border-color:#2a5bd7;outline:none}
 button[aria-pressed=true]{background:#2a5bd7;border-color:#2a5bd7;color:#fff}
 @media (max-width:640px){table,tbody,tr,th,td{display:block;border:0;padding:0 0 4px} tr{border-top:1px solid #cfccc4;padding:8px 0}}
</style></head><body><main>
<header><strong id="count"></strong><button id="next">Next one</button><span id="error" role="alert"></span></header>
<nav id="sittings"></nav>
<p>What kind of mistake is in the red box? Judge only that step, not what comes later. If the box is long, judge the first mistake in it. If two kinds fit, choose the one that happened first. If you're not sure, go with your best guess.</p>
<table id="kinds"><tbody></tbody></table>
<div id="list"></div>
</main>
<script>
const S = __STATE__;
const $ = id => document.getElementById(id), names = Object.keys(S.kinds);
const title = s => s[0].toUpperCase() + s.slice(1);
function add(parent, tag, text, cls){ const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; parent.append(e); return e; }
function math(el){ if (window.renderMathInElement) renderMathInElement(el, {throwOnError:false, delimiters:[
  {left:"\\[",right:"\\]",display:true},{left:"\\(",right:"\\)",display:false},
  ...["align","align*","aligned","equation","equation*","gather","gather*","cases","array"].map(e => ({left:`\\begin{${e}}`,right:`\\end{${e}}`,display:true})),
  {left:"\\boxed{",right:"}",display:false}]}); }
function refresh(){
  const done = S.items.filter(x => x.label).length, all = S.items.length;
  $("count").textContent = `Sitting ${S.sitting} of ${S.sittings.length}: ` + (done === all ? "all done. Take a break!" : `${done} of ${all} done`);
  $("next").hidden = done === all;
}
async function save(x, label, buttons){
  try {
    const r = await fetch("/save", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({key:x.key, label})});
    if (!r.ok) throw new Error(await r.text());
    x.label = label; $("error").textContent = "";
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", names[i] === label));
    refresh();
  } catch (e) { $("error").textContent = "Not saved. Is label_300.py still running? " + e.message; }
}
$("next").onclick = () => { const i = S.items.findIndex(x => !x.label); if (i >= 0) $("s" + i).scrollIntoView(); };
addEventListener("load", () => {
  S.sittings.forEach(([done, all], i) => { const e = add($("sittings"), i + 1 === S.sitting ? "b" : "a", `${i + 1}: ${done}/${all}`); if (e.tagName === "A") e.href = "/" + (i + 1); });
  names.forEach((k, j) => { const row = add($("kinds").tBodies[0], "tr"); add(row, "th", `${j + 1}. ${title(k)}`); add(row, "td", S.kinds[k][0]); add(row, "td", S.kinds[k][1] ? "Example: " + S.kinds[k][1] : ""); });
  S.items.forEach((x, i) => {
    const box = add($("list"), "section"); box.id = "s" + i; add(box, "h2", `Step ${S.first + i}`);
    add(box, "h3", "Problem"); math(add(box, "div", x.problem, "text"));
    if (x.before) { add(box, "h3", "Steps so far"); math(add(box, "div", x.before, "text before")); }
    add(box, "h3", "The step that went wrong"); math(add(box, "div", x.step, "text wrong"));
    const row = add(box, "div", "", "choices");
    const buttons = names.map((k, j) => { const b = add(row, "button", `${j + 1}. ${title(k)}`); b.setAttribute("aria-pressed", x.label === k); return b; });
    buttons.forEach((b, j) => b.onclick = () => save(x, names[j], buttons));
  });
  refresh();
});
</script></body></html>"""


def make_page(rows, number, labels):
    """Return the page for one sitting, with the labels it has so far."""
    parts = sittings(rows)
    items = [{"key": row["key"], "problem": tidy(row["problem"], problem=True),
              "before": tidy("".join(row["steps"][:row["wrong"] - 1]).strip()),
              "step": tidy(row["steps"][row["wrong"] - 1].strip()),
              "label": labels[row["key"]]["label"] if row["key"] in labels else None} for row in parts[number - 1]]
    state = {"items": items, "sitting": number, "first": (number - 1) * IN_ONE_SITTING + 1,
             "sittings": [[sum(row["key"] in labels for row in part), len(part)] for part in parts],
             "kinds": {name: [text, EXAMPLES[name]] for name, text in DEFINITIONS.items()}}
    return PAGE.replace("__STATE__", json.dumps(state).replace("<", "\\u003c"))


def make_server(rows, path=LABELS, port=PORT):
    keys = {row["key"] for row in rows}
    one_at_a_time = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="text/plain"):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            wanted = self.path.strip("/")
            if wanted not in {str(n) for n in range(1, len(sittings(rows)) + 1)}:
                return self.reply(404, "not found")
            self.reply(200, make_page(rows, int(wanted), load_labels(path)), "text/html")

        def do_POST(self):
            # Requiring JSON stops other websites open in the browser from posting here.
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply(400, "bad request")
            answer = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if answer.get("key") not in keys or answer.get("label") not in DEFINITIONS:
                return self.reply(400, "unknown step or label")
            with one_at_a_time:
                save_label(answer["key"], answer["label"], path)
            self.reply(200, "saved")

        def log_message(self, *args):
            pass

    # Browsers can hold a connection open without using it, which would block a server that takes one at a time.
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    rows = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    parts, labels, path = sittings(rows), load_labels(), LABELS
    if sys.argv[1:] == ["again"]:
        first, rows, path = labels, pick_again(rows, labels), AGAIN
        parts, labels, sys.argv = sittings(rows), load_labels(AGAIN), sys.argv[:1]
        done = [row["key"] for row in rows if row["key"] in labels]
        if len(done) == len(rows):
            sys.exit(f"You gave the same label to {sum(first[key]['label'] == labels[key]['label'] for key in done)} of {len(done)} steps.")
    elif sys.argv[1:] == ["redo"]:
        stop_if_unfinished(rows, labels)
        rows, labels, path, sys.argv = parts[-1], load_labels(REDO), REDO, sys.argv[:1]
        parts = sittings(rows)
    number = int(sys.argv[1]) if len(sys.argv) == 2 and sys.argv[1].isdigit() else first_unfinished(rows, labels)
    if len(sys.argv) > 2 or not 1 <= number <= len(parts):
        sys.exit(__doc__)
    server = make_server(rows, path)
    url = f"http://localhost:{PORT}/{number}"
    print(f"{sum(row['key'] in labels for row in rows)} of {len(rows)} steps labelled. Open {url} (Ctrl+C to stop)")
    if sys.stdout.isatty():
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your labels are saved.")


if __name__ == "__main__":
    main()
