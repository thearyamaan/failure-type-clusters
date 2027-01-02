# Do wrong maths steps cluster by error type?

When a language model gets a maths problem wrong, do the numbers inside it show what kind of mistake it made? Only faintly. I sorted 300 of a model's own wrong steps by what was inside it, and the groups matched my labels better than groups made from the text alone. Both matches are weak: 0.10 and 0.03, where 0 is chance and 1 is perfect. Looking at the change from the step before, which I hoped would help, didn't (0.05).

**[Spot the mistake](https://thearyamaan.github.io/failure-type-clusters/)**: read ten wrong steps, choose what went wrong in each, and see how a model grouped them.

**[The paper](paper.pdf)**: round two in four pages.

![How well each of the four ways of sorting matches my labels, for both models, with 95% ranges](figures/four_ways.png)

| Sorted by | Qwen2.5-1.5B, which made the mistakes | Qwen2.5-3B, reading the same steps |
|---|---|---|
| A. The wrong step | **0.10** (0.06 to 0.14) | **0.08** (0.04 to 0.12) |
| B. The change from the step before | 0.05 (0.01 to 0.09) | 0.02 (−0.01 to 0.06) |
| C. That change, minus the ordinary change | 0.01 (−0.01 to 0.03) | 0.01 (−0.02 to 0.04) |
| D. The text alone | 0.03 (0.01 to 0.06) | 0.03 (0.01 to 0.06) |

The score is the adjusted Rand index, with its 95% range. A beats D by 0.07 (0.03 to 0.10) in the smaller model and by 0.05 (0.02 to 0.09) in the larger one. A beats B by 0.05 (0.00 to 0.09), only just, and by 0.06 (0.02 to 0.10).

## Round two: the model's own mistakes

[Round one](#round-one-a-pilot-with-50-labels) left three doubts: the model was reading other models' mistakes, the topic got in the way, and 50 labels were too few. So here Qwen2.5-1.5B-Instruct makes its own mistakes, on algebra only, and there are six times as many labels.

### Finding the first wrong step

The model tried 1,000 algebra problems from the MATH dataset, 16 times each, and was right in 69% of the tries. For a failed solution, `wrong_step.py` does two things:

1. **Compare.** The first step with a result that no correct solution to the same problem has is the suspect.
2. **Restart.** The model starts again 16 times from just before the suspect, and 16 times from just after it. If it usually recovers from before (at least 8 of 16) and almost never from after (at most 1), that step is where it went wrong. If not, the search moves earlier or later.

It gave a clear answer for 412 of the 648 solutions I tested. I use 300 that have a step before the mistake, from 266 problems.

- **Is the marking right?** I read 20 solutions and decided on each one before seeing its mark. We agreed on all 20.
- **Does it find the right step?** I chose the first wrong step in 50 solutions before seeing its answers. It matched **45 of 50** (95% range 79% to 96%). A step picked at random would match about 14.

### Labels

- **Mine.** I named the mistake in 326 steps, using the [six kinds](#the-six-kinds) from round one, before any groups were made. Of the 300 that are grouped, 151 are calculation errors, 46 wrong formulas, 45 invalid logical steps, 39 misreadings, 6 unjustified assumptions and 13 something else. The other 26 have no step before the mistake, so there is no change to look at.
- **A second person.** Ojesh Dwivedi labelled 100 steps without seeing my answers. We gave the same label to **80 of 100** (Cohen's kappa 0.72, range 0.61 to 0.83). Scored like the groups, our labels match at 0.59 (0.43 to 0.74).
- **Myself again.** The next day I labelled 30 of the steps again and gave the same label to **23 of 30** (kappa 0.63). I wanted at least 24, so I redid my last sitting, and 25 of its 26 labels stayed the same. The scores use the redone labels. With my first ones they're almost identical.
- **Times.** I worked the answers out first and entered them afterwards, so the times in the label files show when they were entered. Steps 152 to 323 went in together, as one list. The last 56 of those took me under ten minutes.

### Four ways to sort them

Everything here was [fixed before any step was labelled](https://github.com/thearyamaan/failure-type-clusters/commit/593c157): layer 21, because it scored highest in round one, and k-means with six groups, because there are six kinds of mistake.

- **A.** The hidden state, averaged over the wrong step.
- **B.** A minus the same thing for the step before.
- **C.** B minus the ordinary change, which is the average change at the same place in up to 8 correct solutions to that problem.
- **D.** The words and symbols of the step (TF-IDF), with no model.

The 95% ranges come from drawing whole problems again and again, because two mistakes on one problem aren't independent.

### What the groups hold

In the smaller model, the groups mostly separate slips in arithmetic from mistakes in reasoning. Four of its six groups are mainly calculation errors. One of the others holds 27 of the 45 invalid logical steps, and the last has 17 of the 46 wrong formulas and 12 of the 39 misreadings. I noticed this after the test.

### Could it be something else?

I thought of these checks after seeing the results. `python more_checks.py` repeats them.

- **The place in the solution.** Counting only pairs of steps at the same place, A still leads: 0.08 and 0.06 in the two models, against 0.04 for the text.
- **Two mistakes on one problem.** Leaving those pairs out changes nothing.
- **Luck in the starting point.** Over 20 other random starts, A averages 0.10 in the smaller model (0.07 to 0.15) and 0.09 in the larger one (0.02 to 0.14). The text averages 0.04. B averages only 0.02 in the smaller model (0.00 to 0.05), so its 0.05 was a little lucky.
- **My labels.** Against Ojesh's labels, on the 74 grouped steps that he labelled, A scores 0.06 in the smaller model and 0.01 in the larger one. The text scores 0.01.

So the lead over the text looks fairly solid in the smaller model and shaky in the larger one.

### Can a language model name the groups?

No. Gemini 3.5 Flash-Lite read 10 steps from a group and wrote a name and a description. Then it was asked, separately, which 5 of 10 new steps belonged to that group. With real groups it got **52%** right, and with groups made at random 51%. Guessing gets 50%, and the difference could be anywhere from −4 to 6 points.

Of the 23 names, 17 mention calculation or arithmetic. Half of all the steps are calculation errors, so that doesn't tell the groups apart.

### The guess

[My guess](GUESS.md), written before any labels, was "no clear difference" both times. That was wrong both times: the wrong step beat the text, and it beat the change.

| | A | B | C | D |
|---|---|---|---|---|
| Guess | 0.12 | 0.14 | 0.14 | 0.10 |
| Result | 0.10 | 0.05 | 0.01 | 0.03 |

I thought subtracting the step before would remove the topic and leave a small, noisy signal. It seems to remove most of the signal too.

### Limits

- 0.10 is a weak match. Knowing a step's group tells you little about its mistake.
- It covers one topic, one small model's mistakes, and two models from the same family.
- Two people agree on 80% of labels, and I agree with myself on 77%, so even a perfect method couldn't score 1. Of my 7 changed labels, 6 involve calculation errors, the largest kind.
- The finder couldn't settle 236 of the 648 solutions. Mistakes that are hard to pin down are missing.
- Gemini both named the groups and judged the names. Another model, or a person, might do better.

## Round one: a pilot with 50 labels

Round one used 600 first wrong steps from [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench), mostly written by other models. The clusters matched my labels better than chance (0.21 to 0.25, against about 0.06), but sorting the plain text did almost as well (0.20), and 50 labels were too few to tell the two apart. They looked more like kinds of maths than kinds of mistakes. In layer 7, 13 of the 17 calculation errors fell in an algebra-heavy cluster, and 11 of the 12 misreadings in a word-problem cluster.

The control worked better: a simple classifier told an error step from the correct step before it 69% to 72% of the time, against 64% for text or position alone.

### The six kinds

When two fit, I pick the mistake that happened first.

| Label | Definition |
|---|---|
| Calculation error | The method is right, but the arithmetic, algebra or counting is carried out wrongly. |
| Wrong formula or concept | It uses a formula, theorem or definition that is false or does not apply here. |
| Invalid logical step | The conclusion does not follow from what came before, though no formula or sum is wrong. |
| Misread the problem | It contradicts, drops or swaps something the problem states or asks for. |
| Unjustified assumption | It relies on something neither given nor proved, such as a guessed value or a special case. |
| Other | None of the above fits, or the step looks correct to me. |

<details><summary>Round one's method</summary>

- **Data:** [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (Apache 2.0), where experts marked the earliest wrong step in each solution. I use 600 first-wrong steps: all 207 from the `gsm8k` split and 393 sampled from `math`. As a control, I also keep the correct step just before each error, when there is one.
- **Model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), because it is open, fits a free Colab T4 in half precision, and can do school maths itself.
- **Layers:** 7, 14, 21 and 28 of 28 (early, middle, late, last).

1. Feed the model the problem and the steps up to the target step, then average the hidden states over that step's tokens. This gives one 1,536-number vector per step and layer.
2. Label 50 randomly drawn error steps by hand **before looking at any clusters**, then label them again twice, minutes later and the next morning, each time in a new order and without seeing my earlier answers. I worked some of the first pass out on paper before entering it, so the times in `labels/label_times.json` show when I entered labels, not how long I spent on them. An LLM labelled the same 50 separately while I was on my first pass. I saw its labels only after my second, then settled each disagreement, still before any clustering. Those settled labels are the ones I score against. The third pass came after the clustering, so I use it only to check how consistent I am.
3. Standardise the vectors, reduce them to 50 dimensions with PCA, and run k-means for k = 3 to 8. The k with the highest silhouette score is used.
4. Compare clusters with the hand labels using the adjusted Rand index (ARI: about 0 for chance, 1 for a perfect match) and normalised mutual information (NMI).
5. Repeat the clustering on the step's text alone (TF-IDF) as a baseline. Hidden states are only interesting if they beat it.
6. Check stability over 10 random seeds, and check that a logistic regression can tell error steps from correct ones.

</details>

<details><summary>Round one's results, figure and limits</summary>

<!-- results:start -->
| Clustered on | k | ARI with my labels | Chance level (95%) | NMI | Stability across seeds | Error-vs-correct probe |
|---|---|---|---|---|---|---|
| Layer 7 | 4 | 0.23 | 0.06 | 0.36 | 0.76 | 69.0% |
| Layer 14 | 4 | 0.21 | 0.05 | 0.32 | 0.72 | 72.0% |
| Layer 21 | 4 | 0.25 | 0.05 | 0.38 | 0.82 | 71.8% |
| Layer 28 | 4 | 0.24 | 0.06 | 0.35 | 0.74 | 71.1% |
| Text only (TF-IDF) | 3 | 0.20 | 0.06 | 0.31 | 0.49 | 63.7% |

- **Self-agreement on the hand labels (Cohen's kappa):** 0.84 for the third pass (same label on 88% of the 50 steps, begun 10.4 hours after the first pass ended); 1.00 for the second pass (same label on 100% of the 50 steps, begun 8 minutes after the first pass ended).
- **Probe reference points:** guessing scores 50%; step position and length alone score 63.6%.
- **Check against an LLM:** an LLM labelled the same 50 steps separately (kappa with my first pass 0.89). After comparing, I changed 4 of my 50 labels; the scores above use the final labels.
- The figure shows layer 7, the hidden layer with the highest silhouette score.

<details><summary>Extra checks: topic, and hidden states against text</summary>

- **Match with the source dataset (GSM8K or MATH), ARI:** Layer 7 0.41, Layer 14 0.37, Layer 21 0.38, Layer 28 0.37, Text only (TF-IDF) 0.05.
- **Inside each dataset, ARI (GSM8K / MATH):** Layer 7 0.03 / 0.48, Layer 14 0.06 / 0.39, Layer 21 0.03 / 0.53, Layer 28 0.03 / 0.46, Text only (TF-IDF) 0.07 / 0.43. Chance level when labels are shuffled only within a dataset: at most 0.09.
- **Hidden states minus text, ARI with my final labels (95% interval):** Layer 7 0.03 (-0.10 to 0.18), Layer 14 0.01 (-0.13 to 0.17), Layer 21 0.05 (-0.08 to 0.20), Layer 28 0.04 (-0.08 to 0.19).
- **Hidden states minus text, ARI with my original labels (95% interval):** Layer 7 0.13 (-0.01 to 0.28), Layer 14 0.09 (-0.06 to 0.28), Layer 21 0.14 (0.00 to 0.30), Layer 28 0.14 (-0.01 to 0.29).
- **ARI with my original labels:** Layer 7 0.31, Layer 14 0.28, Layer 21 0.33, Layer 28 0.32, Text only (TF-IDF) 0.19.
- **ARI with my third-pass labels:** Layer 7 0.28, Layer 14 0.31, Layer 21 0.29, Layer 28 0.29, Text only (TF-IDF) 0.20.

</details>
<!-- results:end -->

![UMAP of the 600 first-wrong steps, coloured by cluster, with hand labels as marker shapes](figures/umap_clusters.png)

UMAP is used only to draw this picture. The clustering happens in the 50 PCA dimensions.

The labels matter: with my original ones, before I changed four, hidden states led text by more (0.28 to 0.33, against 0.19). My third pass gives a similar lead (0.28 to 0.31, against 0.20). On that pass I also chose a different type for 6 of the 50 steps.

**Limits**

- The model mostly reads solutions written by **other** models, so this shows how it represents those steps, not why the original model failed.
- There are only 50 hand labels, all from one annotator, so the scores are noisy. The chance column shows how noisy.
- My second labelling pass came minutes after the first, so its perfect self-agreement mostly shows memory. The third, the next morning, is the fairer test, but one night is still a short gap, and by then I had seen the LLM's labels for the four steps I changed.

</details>

## How to run

**Round two**, from the files in this repository (Python 3.11 or newer):

```bash
pip install -r requirements.txt jupyter
python groups.py                              # the smaller model
python groups.py Qwen/Qwen2.5-3B-Instruct     # the larger one
python more_checks.py
python count_tries.py
python check_labels.py labels/second_answers.txt
python check_finder.py
pytest
```

Making the solutions, finding the wrong steps and saving the hidden states takes a GPU: `03_generate.ipynb`, `04_first_wrong_step.ipynb`, then `states.py`.

**Round one:** open [01_extract.ipynb](https://colab.research.google.com/github/thearyamaan/failure-type-clusters/blob/main/01_extract.ipynb) or [02_cluster.ipynb](https://colab.research.google.com/github/thearyamaan/failure-type-clusters/blob/main/02_cluster.ipynb), choose a T4 GPU runtime, and run all. The vectors are not in git because of their size, so `02_cluster.ipynb` runs the extraction first when they are missing. The numbers above come from a run on an Apple GPU; another GPU can shift them slightly.

| File | What it is |
|---|---|
| `paper.pdf` | The four-page paper |
| `GUESS.md` | My guess for round two, written before the test |
| `03_generate.ipynb`, `solutions.py` | The model solves the problems, and its answers are marked |
| `count_tries.py`, `data/tries.csv` | How each of the 16,000 tries ended |
| `04_first_wrong_step.ipynb`, `wrong_step.py` | Finds the first wrong step |
| `pick_step.py`, `labels/first_wrong_steps.csv` | The page I chose 50 first wrong steps on, and my choices |
| `check_finder.py`, `data/finder_answers.csv` | The finder's answers, compared with mine |
| `choose_steps.py`, `data/first_wrong_steps.jsonl` | Collects the 326 steps to label |
| `label_300.py`, `labels/round2_labels*.csv` | The page I label them on, and my labels: first, repeated and redone |
| `label_100.py`, `labels/second_labels.csv` | Ojesh's page and his labels |
| `check_labels.py` | How often the two of us agree |
| `states.py`, `data/spaces_*.npz` | The hidden states at each mistake, cut down to 50 numbers per step |
| `groups.py`, `data/scores_*.json` | Sorts the mistakes four ways and scores each way |
| `name_groups.py`, `data/names.json` | The names, and the test against random groups |
| `more_checks.py`, `figure.py` | The extra checks, and the figure at the top |
| `docs/index.html`, `make_page.py` | The Spot the mistake page, and the script that fills it in |
| `labels/reasons.csv`, `labels/round1_groups.csv` | My reasons for the ten steps on the page, and the group the model put each one in |
| `01_extract.ipynb`, `02_cluster.ipynb`, `label.py` | Round one: the vectors, the clusters, and the page I labelled on |
| `labels/hand_labels.csv`, `labels/reviewed_labels.csv` | Round one's 50 labels in three passes, and the final ones |

The hand labels are my own, and Ojesh Dwivedi's are his. In round one I changed four of mine after comparing them with an LLM's labels (`labels/reviewed_labels.csv`).
