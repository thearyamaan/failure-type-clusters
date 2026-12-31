"""Pick the first wrong step yourself, in the browser. Uses only the Python standard library.

    python pick_step.py 1     the first 25 solutions
    python pick_step.py 2     the other 25

Every solution ends in a wrong answer. The page never shows, or even loads, the finder's answers.
Each choice is saved straight to labels/first_wrong_steps.csv, so you can stop and carry on later.
"""

import csv
import json
import sys
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from maths_text import tidy

PORT = 8766
ROOT = Path(__file__).parent
SOLUTIONS = ROOT / "data" / "check_solutions.jsonl"
CHOICES = ROOT / "labels" / "first_wrong_steps.csv"
IN_ONE_SITTING = 25
CANT_TELL = 0  # saved when no single step is the first wrong one


def load_solutions(path=SOLUTIONS):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def load_choices(path=CHOICES):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as file:
        return {row["key"]: row for row in csv.DictReader(file)}


def save_choice(key, step, path=CHOICES):
    choices = load_choices(path)
    choices[key] = {"key": key, "step": step, "chosen_at": datetime.now().isoformat(timespec="seconds")}
    path.parent.mkdir(exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    with open(unfinished, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["key", "step", "chosen_at"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(choices.values())
    unfinished.replace(path)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>First wrong step</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
 body{font:16px/1.55 system-ui,sans-serif;color:#1c1c1a;background:#faf9f6;margin:0}
 main{max-width:820px;margin:0 auto;padding:0 20px 60px}
 header{position:sticky;top:0;z-index:1;background:#faf9f6;border-bottom:1px solid #cfccc4;padding:10px 0;display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center;justify-content:space-between}
 #error{color:#a3271a;width:100%}
 #error:empty{display:none}
 section{border-top:1px solid #cfccc4;padding:18px 0 26px;scroll-margin-top:60px}
 h2{font-size:17px;margin:0 0 6px}
 h3{font-size:13px;font-weight:600;color:#66645e;margin:14px 0 4px}
 .text{white-space:pre-wrap;overflow-wrap:anywhere;overflow-x:auto;overflow-y:hidden}
 button{font:inherit;color:inherit;background:#fff;border:1px solid #cfccc4;border-radius:8px;cursor:pointer;padding:6px 12px}
 button:hover,button:focus-visible{border-color:#2a5bd7;outline:none}
 .step{display:grid;grid-template-columns:28px 1fr;gap:8px;width:100%;text-align:left;margin:0 0 8px;padding:10px 14px}
 .step b{color:#66645e}
 button[aria-pressed=true]{border-color:#c2452d;box-shadow:0 0 0 1px #c2452d;background:#fdf3f0}
</style></head><body><main>
<header><strong id="count"></strong><button id="next">Next one</button><span id="error" role="alert"></span></header>
<p>Each solution ends in a wrong answer. Work through it and click the <b>first</b> step that is wrong, even if a later mistake is bigger. A step that is clumsy but true isn't wrong. You can change a choice by clicking another step.</p>
<div id="list"></div>
</main>
<script>
const S = __STATE__;
const $ = id => document.getElementById(id);
function add(parent, tag, text, cls){ const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; parent.append(e); return e; }
function math(el){ if (window.renderMathInElement) renderMathInElement(el, {throwOnError:false, ignoredTags:["script","style"], delimiters:[
  {left:"\\[",right:"\\]",display:true},{left:"\\(",right:"\\)",display:false},
  ...["align","align*","aligned","equation","equation*","gather","gather*","cases","array"].map(e => ({left:`\\begin{${e}}`,right:`\\end{${e}}`,display:true})),
  {left:"\\boxed{",right:"}",display:false}]}); }
function refresh(){
  const done = S.items.filter(x => x.choice !== null).length;
  $("count").textContent = done === S.items.length ? `All ${done} done` : `${done} of ${S.items.length} done`;
  $("next").hidden = done === S.items.length;
}
async function save(x, step, buttons){
  try {
    const r = await fetch("/save", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({key:x.key, step})});
    if (!r.ok) throw new Error(await r.text());
    x.choice = step; $("error").textContent = "";
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", (i + 1) % buttons.length === step));
    refresh();
  } catch (e) { $("error").textContent = "Not saved. Is pick_step.py still running? " + e.message; }
}
$("next").onclick = () => { const i = S.items.findIndex(x => x.choice === null); if (i >= 0) $("s" + i).scrollIntoView(); };
addEventListener("load", () => {
  S.items.forEach((x, i) => {
    const box = add($("list"), "section"); box.id = "s" + i;
    add(box, "h2", `Solution ${i + 1}`);
    add(box, "h3", "Problem"); math(add(box, "div", x.problem, "text"));
    add(box, "h3", "Right answer"); math(add(box, "div", `\\(${x.right_answer}\\)`, "text"));
    add(box, "h3", "Click the first wrong step");
    const buttons = x.steps.map((step, n) => { const b = add(box, "button", "", "step"); add(b, "b", String(n + 1)); math(add(b, "span", step.trim(), "text")); return b; });
    buttons.push(add(box, "button", "No single step is the first wrong one"));  // saved as step 0
    buttons.forEach((b, n) => { const step = (n + 1) % buttons.length; b.setAttribute("aria-pressed", x.choice === step); b.onclick = () => save(x, step, buttons); });
  });
  refresh();
});
</script></body></html>"""


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2"):
        sys.exit(__doc__)
    sitting = int(sys.argv[1])
    solutions = load_solutions()[(sitting - 1) * IN_ONE_SITTING:sitting * IN_ONE_SITTING]
    steps = {solution["key"]: len(solution["steps"]) for solution in solutions}

    def state():
        chosen = load_choices()
        items = [{**solution, "problem": tidy(solution["problem"], problem=True), "steps": [tidy(step) for step in solution["steps"]],
                  "choice": int(chosen[solution["key"]]["step"]) if solution["key"] in chosen else None}
                 for solution in solutions]
        return json.dumps({"items": items}).replace("<", "\\u003c")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="text/plain"):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/":
                return self.reply(404, "not found")
            self.reply(200, PAGE.replace("__STATE__", state()), "text/html")

        def do_POST(self):
            # Requiring JSON stops other websites open in the browser from posting here.
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply(400, "bad request")
            answer = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if type(answer.get("step")) is not int or not CANT_TELL <= answer["step"] <= steps.get(answer.get("key"), -1):
                return self.reply(400, "unknown solution or step")
            save_choice(answer["key"], answer["step"])
            self.reply(200, "saved")

        def log_message(self, *args):
            pass

    try:
        server = HTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:  # the page for the other sitting is still running
        server = HTTPServer(("127.0.0.1", PORT + 1), Handler)
    url = f"http://localhost:{server.server_port}"
    print(f"{len(solutions)} solutions. Open {url} (Ctrl+C to stop)")
    if sys.stdout.isatty():
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your choices are saved.")


if __name__ == "__main__":
    main()
