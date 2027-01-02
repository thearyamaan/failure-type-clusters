"""Hand-label the 50 steps in the browser. Uses only the Python standard library.

    python label.py 1     first pass
    python label.py 2     second pass, in a different order, without seeing the first
    python label.py 3     third pass after a longer gap, again in a new order

Every answer is saved straight to labels/hand_labels.csv, so you can stop and resume.
"""
import csv
import json
import random
import sys
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PORT = 8765
ROOT = Path(__file__).parent
LABELS = ROOT / "labels" / "hand_labels.csv"
TIMES = ROOT / "labels" / "label_times.json"
STEPS = ROOT / "data" / "steps.csv"

# Same wording as the README.
DEFINITIONS = {
    "calculation error": "The method is right, but the arithmetic, algebra or counting is carried out wrongly.",
    "wrong formula or concept": "It uses a formula, theorem or definition that is false or does not apply here.",
    "invalid logical step": "The conclusion does not follow from what came before, though no formula or sum is wrong.",
    "misread the problem": "It contradicts, drops or swaps something the problem states or asks for.",
    "unjustified assumption": "It relies on something neither given nor proved, such as a guessed value or a special case.",
    "other": "None of the above fits, or the step looks correct to you.",
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_labels(rows):
    tmp = LABELS.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(LABELS)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Label steps</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
 body{font:16px/1.55 system-ui,sans-serif;color:#1c1c1a;background:#faf9f6;margin:0}
 main{max-width:860px;margin:0 auto;padding:0 20px 60px}
 header{position:sticky;top:0;z-index:1;background:#faf9f6;border-bottom:1px solid #cfccc4;padding:10px 0;display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center;justify-content:space-between}
 #error{color:#a3271a;width:100%}
 #error:empty{display:none}
 dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;font-size:14px}
 dt{font-weight:600} dd{margin:0;color:#55534d}
 section{border-top:1px solid #cfccc4;padding:18px 0 22px;scroll-margin-top:60px}
 h2{font-size:17px;margin:0 0 6px}
 h3{font-size:13px;font-weight:600;color:#66645e;margin:12px 0 3px}
 .text{white-space:pre-wrap;overflow-wrap:anywhere;overflow-x:auto;overflow-y:hidden;padding:4px 0}
 .before{color:#55534d}
 .wrong{background:#fff;border:2px solid #c2452d;border-radius:8px;padding:10px 14px}
 .choices{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
 button{font:inherit;font-size:15px;padding:6px 12px;border:1px solid #cfccc4;border-radius:8px;background:#fff;color:inherit;cursor:pointer}
 button:hover,button:focus-visible{border-color:#2a5bd7;outline:none}
 button[aria-pressed=true]{border-color:#2a5bd7;background:#2a5bd7;color:#fff}
 @media (max-width:600px){dl{grid-template-columns:1fr} dd{margin-bottom:6px}}
</style></head><body><main>
<header><strong id="count"></strong><button id="next">Next unlabelled</button><span id="error" role="alert"></span></header>
<p>For each step, choose the kind of mistake in the red box. If two fit, choose the mistake that happened first.</p>
<dl id="definitions"></dl>
<div id="list"></div>
</main>
<script>
const S = __STATE__;
const $ = id => document.getElementById(id);
const names = Object.keys(S.definitions);
function add(parent, tag, text, cls){ const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; parent.append(e); return e; }
function math(el){ if (window.renderMathInElement) renderMathInElement(el, {throwOnError:false, delimiters:[
  {left:"$$",right:"$$",display:true},{left:"\\[",right:"\\]",display:true},
  {left:"\\(",right:"\\)",display:false},{left:"$",right:"$",display:false}]}); }
function refresh(){
  const done = S.items.filter(x => x.label).length;
  $("count").textContent = `Pass ${S.pass}: ` + (done === S.items.length ? "all labelled" : `${done} of ${S.items.length} labelled`);
  $("next").hidden = done === S.items.length;
}
async function save(x, label, buttons){
  try {
    const r = await fetch("/save", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({step_id:x.id, label})});
    if (!r.ok) throw new Error(await r.text());
    x.label = label; $("error").textContent = "";
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", names[i] === label));
    refresh();
  } catch (e) { $("error").textContent = "Not saved. Is label.py still running? " + e.message; }
}
$("next").onclick = () => { const i = S.items.findIndex(x => !x.label); if (i >= 0) document.getElementById("s" + i).scrollIntoView(); };
addEventListener("load", () => {
  names.forEach((n, i) => { add($("definitions"), "dt", `${i + 1}. ${n}`); add($("definitions"), "dd", S.definitions[n]); });
  S.items.forEach((x, i) => {
    const box = add($("list"), "section"); box.id = "s" + i;
    add(box, "h2", `Step ${i + 1}`);
    add(box, "h3", "Problem"); math(add(box, "div", x.problem, "text"));
    if (x.before) { add(box, "h3", "Steps so far (correct)"); math(add(box, "div", x.before, "text before")); }
    add(box, "h3", "First wrong step"); math(add(box, "div", x.step, "text wrong"));
    const row = add(box, "div", "", "choices");
    const buttons = names.map((n, j) => { const b = add(row, "button", `${j + 1}. ${n}`); b.setAttribute("aria-pressed", x.label === n); return b; });
    buttons.forEach((b, j) => b.onclick = () => save(x, names[j], buttons));
  });
  refresh();
});
</script></body></html>"""


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2", "3"):
        sys.exit(__doc__)
    number = sys.argv[1]
    column = f"label_pass{number}"
    rows = read_csv(LABELS)
    times = json.loads(TIMES.read_text()) if TIMES.exists() else {}

    for earlier in range(1, int(number)):
        if not all(r[f"label_pass{earlier}"] for r in rows):
            sys.exit(f"Finish pass {earlier} before starting pass {number}.")
    for r in rows:
        r.setdefault(column, "")   # the sheet starts with two label columns; pass 3 adds its own

    context = {s["step_id"]: s for s in read_csv(STEPS)}
    # A different order in each pass, so position gives no hint about the earlier answer.
    order = rows[:]
    random.Random(int(number)).shuffle(order)
    by_id = {r["step_id"]: r for r in rows}

    def state():
        items = [{"id": r["step_id"], "step": r["step_text"], "label": r[column],
                  "problem": context[r["step_id"]]["problem"],
                  "before": context[r["step_id"]]["previous_steps"]} for r in order]
        return json.dumps({"pass": number, "items": items, "definitions": DEFINITIONS}).replace("<", "\\u003c")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/":
                return self.reply(404, "not found", "text/plain")
            self.reply(200, PAGE.replace("__STATE__", state()), "text/html")

        def do_POST(self):
            # Requiring JSON stops other websites open in the browser from posting here.
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply(400, "bad request", "text/plain")
            answer = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if answer.get("step_id") not in by_id or answer.get("label") not in DEFINITIONS:
                return self.reply(400, "unknown step or label", "text/plain")
            by_id[answer["step_id"]][column] = answer["label"]
            write_labels(rows)
            # When each pass began and ended, so ROUND_ONE.md can report the real gap between them.
            now = datetime.now().isoformat(timespec="seconds")
            times.setdefault(f"{column}_started", now)
            if all(r[column] for r in rows):
                times[column] = now
            TIMES.write_text(json.dumps(times, indent=2) + "\n")
            self.reply(200, "saved", "text/plain")

        def log_message(self, *args):
            pass

    url = f"http://localhost:{PORT}"
    print(f"Pass {number}: {sum(bool(r[column]) for r in rows)} of {len(rows)} labelled. Open {url} (Ctrl+C to stop)")
    if sys.stdout.isatty():
        webbrowser.open(url)
    try:
        HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your labels are saved.")


if __name__ == "__main__":
    main()
