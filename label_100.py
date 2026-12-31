"""Make the page where a second person names the mistake in 100 wrong steps.

    python label_100.py     writes "Label 100 steps.html"

It reads data/second_labeller.jsonl, with a key, problem, steps and number of the wrong step on
each line. The page has no labels in it, and it works by itself: send the file, open it on a laptop.
"""

import json
from pathlib import Path

from label import DEFINITIONS
from maths_text import tidy

ROOT = Path(__file__).parent
STEPS = ROOT / "data" / "second_labeller.jsonl"
PAGE = ROOT / "Label 100 steps.html"

EXAMPLES = {
    "calculation error": "3x = 21, so x = 6.",
    "wrong formula or concept": "(x + 3)² = x² + 9.",
    "invalid logical step": "The product ab is even, so a and b are both even.",
    "misread the problem": "The problem asks for the sum of the roots. The step gives their product.",
    "unjustified assumption": "We aren't told how many students there are, so let's say 30.",
    "other": "",
}

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Label 100 steps</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
 body{font:16px/1.55 system-ui,sans-serif;color:#1c1c1a;background:#faf9f6;margin:0}
 main{max-width:820px;margin:0 auto;padding:0 20px 80px}
 header{position:sticky;top:0;z-index:1;background:#faf9f6;border-bottom:1px solid #cfccc4;padding:10px 0;display:flex;gap:12px;align-items:center;justify-content:space-between}
 h1{font-size:24px;margin:24px 0 6px} h2{font-size:17px;margin:0} h3{font-size:13px;color:#66645e;margin:14px 0 4px}
 table{border-collapse:collapse;font-size:15px;margin:14px 0}
 th,td{text-align:left;vertical-align:top;padding:7px 14px 7px 0;border-top:1px solid #cfccc4}
 th{white-space:nowrap}
 td:last-child{color:#55534d}
 section{border-top:1px solid #cfccc4;padding:20px 0 26px;scroll-margin-top:60px}
 .text{white-space:pre-wrap;overflow-wrap:anywhere;overflow-x:auto;overflow-y:hidden}
 .before{color:#55534d}
 .wrong{background:#fff;border:2px solid #c2452d;border-radius:8px;padding:10px 14px}
 .choices{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
 button{font:inherit;color:inherit;background:#fff;border:1px solid #cfccc4;border-radius:8px;cursor:pointer;padding:7px 13px}
 button:hover:enabled,button:focus-visible{border-color:#2a5bd7;outline:none}
 button[aria-pressed=true]{background:#2a5bd7;border-color:#2a5bd7;color:#fff}
 button:disabled{color:#a09d95;cursor:default}
 textarea{display:block;width:100%;box-sizing:border-box;height:110px;margin-top:12px;font:13px/1.5 ui-monospace,monospace;border:1px solid #cfccc4;border-radius:8px;padding:8px}
 @media (max-width:640px){table,tbody,tr,th,td{display:block;border:0;padding:0 0 4px} tr{border-top:1px solid #cfccc4;padding:8px 0}}
</style></head><body><main>
<header><strong id="count"></strong><button id="next">Next one</button></header>
<h1>What kind of mistake is it?</h1>
<p>A small AI model solved school algebra problems and got some wrong. For each one you'll see the problem, the steps so far, and the step that went wrong in a red box. Choose the kind of mistake the red step makes.</p>
<table id="kinds"><tbody></tbody></table>
<p>Judge only the step in the red box, not what comes later. Some red boxes are long, or hold the whole solution. Then judge the first mistake in the box. If two kinds fit, choose the one that happened first. If you're not sure, go with your best guess. Working on paper is fine, but please don't ask an AI or anyone else, and don't discuss any of them with me until you've finished.</p>
<p>Take a break every 25 or so. Your answers are kept in this browser, so you can close the page and come back to it on the same computer.</p>
<div id="list"></div>
<section><h2>When you've done them all</h2><p id="left"></p><button id="copy">Copy my answers</button><textarea id="answers" readonly hidden aria-label="Your answers"></textarea></section>
</main><script>
const S = __DATA__, KEY = "label-steps-__VERSION__", $ = id => document.getElementById(id), names = Object.keys(S.kinds);
let mine = {}; try { mine = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const title = s => s[0].toUpperCase() + s.slice(1);
function add(parent, tag, text, cls){ const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; parent.append(e); return e; }
function math(el){ if (window.renderMathInElement) renderMathInElement(el, {throwOnError:false, delimiters:[
  {left:"\\[",right:"\\]",display:true},{left:"\\(",right:"\\)",display:false},
  ...["align","align*","aligned","equation","equation*","gather","gather*","cases","array"].map(e => ({left:`\\begin{${e}}`,right:`\\end{${e}}`,display:true})),
  {left:"\\boxed{",right:"}",display:false}]}); }
function refresh(){
  const n = S.items.filter((_, i) => i in mine).length, all = S.items.length;
  $("count").textContent = `${n} of ${all} done`; $("next").hidden = n === all;
  $("left").textContent = n === all ? "All done, thank you! Press the button, then paste the result to me in a message." : `${all - n} left. You can also copy what you have so far.`;
}
names.forEach((k, j) => { const row = add($("kinds").tBodies[0], "tr"); add(row, "th", `${j + 1}. ${title(k)}`); add(row, "td", S.kinds[k][0]); add(row, "td", S.kinds[k][1] ? "Example: " + S.kinds[k][1] : ""); });
const texts = [];
S.items.forEach((x, i) => {
  const box = add($("list"), "section"); box.id = "s" + i; add(box, "h2", `Step ${i + 1}`);
  add(box, "h3", "Problem"); texts.push(add(box, "div", x.problem, "text"));
  if (x.before) { add(box, "h3", "Steps so far"); texts.push(add(box, "div", x.before, "text before")); }
  add(box, "h3", "The step that went wrong"); texts.push(add(box, "div", x.step, "text wrong"));
  const row = add(box, "div", "", "choices");
  const buttons = names.map((k, j) => { const b = add(row, "button", `${j + 1}. ${title(k)}`); b.onclick = () => { mine[i] = j; try { localStorage.setItem(KEY, JSON.stringify(mine)); } catch (e) {} press(); refresh(); }; return b; });
  const press = () => buttons.forEach((b, j) => b.setAttribute("aria-pressed", mine[i] === j)); press();
});
$("next").onclick = () => { const i = S.items.findIndex((_, k) => !(k in mine)); if (i >= 0) $("s" + i).scrollIntoView(); };
$("copy").onclick = async () => {
  const text = "LABELS __VERSION__ " + S.items.map((_, i) => `${i + 1}:${i in mine ? mine[i] + 1 : "-"}`).join(" ");
  $("answers").hidden = false; $("answers").value = text; $("answers").select();
  try { await navigator.clipboard.writeText(text); $("copy").textContent = "Copied"; } catch (e) { $("copy").textContent = document.execCommand("copy") ? "Copied" : "Select the text below and copy it"; }
};
addEventListener("load", () => texts.forEach(math));
refresh();
</script></body></html>
"""


def make(rows, version):
    """Return the page. `version` is in the copied answers, so they can't be matched to another draw."""
    items = [{"problem": tidy(row["problem"], problem=True), "before": tidy("".join(row["steps"][:row["wrong"] - 1]).strip()),
              "step": tidy(row["steps"][row["wrong"] - 1].strip())} for row in rows]
    kinds = {name: [text, EXAMPLES[name]] for name, text in DEFINITIONS.items()}
    data = json.dumps({"items": items, "kinds": kinds}).replace("<", "\\u003c")
    return HTML.replace("__VERSION__", version).replace("__DATA__", data).replace("Label 100 steps", f"Label {len(rows)} steps")


def read_answers(text, rows):
    """Turn the pasted answers into {key: kind of mistake}. Steps without an answer are left out."""
    names = list(DEFINITIONS)
    pairs = [part.split(":") for part in text.split() if ":" in part]
    assert [int(number) for number, _ in pairs] == list(range(1, len(rows) + 1)), "some answers are missing"
    return {rows[int(number) - 1]["key"]: names[int(kind) - 1] for number, kind in pairs if kind != "-"}


if __name__ == "__main__":
    steps = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    PAGE.write_text(make(steps, "v1"), encoding="utf-8")
    print(len(steps), "steps written to", PAGE.name)
