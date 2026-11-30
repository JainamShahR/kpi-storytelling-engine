# Interview notes - KPI Storytelling Engine

How to explain this project: a spoken overview, the architecture, and short
answers to the questions an interviewer is likely to ask. Every number comes
from [`reports/evaluation_results.md`](../reports/evaluation_results.md) or
[`docs/phase_log.md`](phase_log.md).

---

## 1. Project overview (60-90 seconds, spoken)

> "Companies watch daily revenue, but when it moves someone has to answer by
> hand: is the change real, where did it happen, and why. I built a tool that
> answers all three.
>
> For every day it computes an expected value - the median of the same weekday
> over the last four weeks - and flags a day only if a robust z-score says it is
> unusual and the change is at least 5%, on the company total and 11 segments.
> Then it decomposes the change by region, product and channel, and retrieves
> business notes from the same days with TF-IDF. A local Qwen model through
> Ollama writes a short story from the computed facts only, and every number
> and citation it writes is checked by code - if a check fails, a deterministic
> template is shown instead. It runs as a Streamlit dashboard.
>
> I evaluated it on two years of synthetic data with 27 planted anomalies. It
> found 25 of 27; against a naive 'more than 10% versus last week' rule it cut
> false alarms from 69 to 42 at the same recall, raising F1 from 51% to 61%.
> The root cause was correct in all 15 decomposed cases, retrieval put the right
> note first in 11 of 16, and all 23 LLM stories passed the checks. I also
> tested three of my own improvement ideas: one raised precision from 50% to
> 56%, one had no effect, and one made retrieval worse, so I rejected it."

## 2. Architecture

```
Raw KPI data (CSV)
  -> preprocessing and validation        bad data stops the run, loudly
  -> expected value                       median of the last 4 same weekdays
  -> robust z-score detection             12 series, |z| >= 3 and change >= 5%
  -> dimensional decomposition            contribution of each category
  -> TF-IDF retrieval                     date filter first, then cosine ranking
  -> evidence confidence                  0.4 anomaly + 0.3 concentration + 0.3 evidence
  -> FACTS (display strings)              "8.97M", "27.1%", ...
  -> local LLM narrative + fact checks    accepted, or deterministic template
  -> Streamlit dashboard
Separately: evaluation against the planted answer key
```

**The key idea:** a strict split between a **deterministic layer** (everything
up to FACTS - testable, explainable) and a **generative layer** (only the
wording). The LLM never calculates a number, decides an anomaly or picks a
root cause.

---

## 3. Anomaly detection

**What is a seasonal-naive baseline?** The expected value is "what happened at
the same point of the previous cycle(s)". Here: the median of the same weekday
1-4 weeks earlier. "Naive" because nothing is fitted - it is a rule, not a
model.

**Why the median of 4 weeks?** Same weekday: weekends are about 10% higher, so a
Saturday must be compared with Saturdays. Median, not "last week": if last
Monday was an outage, this normal Monday would look like a spike - the *echo
problem*. Median, not mean: one -50% week drags a 4-week mean down by 12.5%;
the median ignores it.

**What is a z-score?** How many typical spreads a value is from normal:
(value - centre) / spread. |z| = 3 means about three standard deviations.

**Why a robust (median / MAD) z-score?** The 56-day window of past deviations
contains earlier anomalies, which inflate a standard deviation and hide the
next anomaly. Median and MAD (median absolute deviation) ignore a few
outliers. MAD x 1.4826 equals the standard deviation for normal data, so
|z| = 3 keeps its usual meaning.

**Why only past data?** Today must not influence its own yardstick - that would
be data leakage. A test changes a *later* value and checks that today's
z-score does not move.

**Why |z| >= 3 and a 5% minimum change?** |z| >= 3 is a conventional "unusual"
level (about 0.3% of days under normal noise) and is configurable. On a very
stable series a 1% move can have |z| > 3 - statistically unusual, commercially
irrelevant - so the 5% rule removes it. Results are called "anomalies under the
configured rule", not "statistically significant".

**False positives / negatives - how were they measured?** Against the planted
answer key, on 682 evaluated days. A true positive is an injected day flagged on
the company total or the injected segment; a false positive is a normal day
flagged on any of the 12 series.

| | Precision | Recall (days) | F1 | False positives | Anomalies found |
|---|---|---|---|---|---|
| Robust z-score | 50.0% | 77.8% | 60.9% | 42 | 25 / 27 |
| Naive rule (>10% vs last week) | 37.8% | 77.8% | 50.9% | 69 | 25 / 27 |

**How does it compare with the naive rule?** Same recall, 27 fewer false alarms.
The naive rule suffers from the echo problem and ignores how noisy each series
is.

**Why is precision only 50%?** Twelve series are monitored, and an alert on any
of them on a normal day counts as a false positive; 25 of the 42 fall on
weekends. Monitoring segments is necessary - a -10% Partner drop moves the total
by only about -2% - but it costs false alarms.

**Why recall 78% per day but 25 / 27 anomalies found?** A 3-day anomaly is often
caught on its first day, but by days 2-3 it starts to enter the baseline and
the z-window.

---

## 4. Root cause

**How is contribution calculated?** For each category: baseline = mean of the
same 4 reference days; absolute change = actual - baseline; contribution =
absolute change / total change x 100.

**Why isn't percentage change enough?** A small category can fall 60% and still
explain little. Example: Product D 5 -> 2 is -60% but -3 of a -20 total (15%);
Product A 40 -> 30 is -25% but -10 (50%). Contribution answers "where did the
money go?".

**Why don't contributions add across dimensions?** Region, product and channel
are three views of the *same* change - West's Product B sales are in "West" and
in "Product B". Within one dimension they add up to 100%.

**How are the major contributors identified?** The top contributor of a
dimension has the largest contribution in the direction of the change; the
overall top contributor is the dimension whose top category is most
concentrated. A region x product cross-check shows whether causes overlap.

**Why mean here but median in detection?** Means add up exactly, so
contributions sum to 100%; medians are robust but do not add up. Detection needs
robustness, decomposition needs additivity.

**What does a contribution above 100% mean?** Other categories moved the other
way and partly offset the change.

**Result:** correct top contributor in **15 / 15** decomposed cases; 3 of 18 found
anomalies were skipped because the company total moved less than 2%
(percentages would be unstable).

---

## 5. TF-IDF and RAG

**What is TF-IDF?** Term frequency x inverse document frequency: a word weighs a
lot in a note if it is frequent there but rare across all notes. Each note
becomes a vector of these weights.

**What is cosine similarity?** The cosine of the angle between two vectors: 1 =
same words in the same proportions, 0 = nothing in common.

**Why filter by date first?** TF-IDF only sees words. A perfect text match from
six months ago is irrelevant, so it is removed before ranking.

**Why TF-IDF instead of embeddings?** 143 short notes, already narrowed by date;
TF-IDF is fast, needs no model, and every score is explainable. The cost:
synonyms and word forms are missed ("declined" vs "decline").

**What is RAG?** Retrieval-Augmented Generation: retrieve relevant documents
first, then let the LLM write from them instead of from its memory.

**How was retrieval evaluated?** Hit@K - is the anomaly's note in the top K? -
using the note -> anomaly link that only the evaluation reads. **Hit@1 = Hit@3 =
11 / 16 (68.8%)**; "no evidence" correct for 4 / 6 anomalies without a note.

**Detail worth mentioning:** scikit-learn's default tokenizer drops one-letter
tokens and "a" is a stop word, so "Product A" and "Product B" both became
"product". They are rewritten as single tokens ("product_b").

---

## 6. LLM

**Why a local LLM?** Free, private (company numbers stay on the machine), works
offline, no API key to leak.

**What does the LLM do, and what does it NOT do?** It only words the explanation
from FACTS. It does not calculate statistics, decide anomalies or choose root
causes.

**How are hallucinations prevented?** Three layers:
1. the model receives only pre-computed, pre-formatted facts ("8.97M") and
   copies them;
2. a versioned prompt forbids new numbers and causes and requires citations -
   and decisions the model got wrong (when to say "cause unknown") were moved
   into code;
3. code checks every number (within 0.5%) and every `[N-xxx]` citation.

**What happens if the LLM is unavailable or fails the checks?** A deterministic
template built from the same facts is shown, and the reason is displayed:
disabled, not reachable, timeout, model missing, bad reply, number check failed
or citation check failed.

**Result:** 23 / 23 narratives passed both checks, 0% fallback, mean 45 s on a
CPU-only laptop. But the style rule "do not state the z-score" was ignored in
13 / 23 - prompt rules are soft; anything that must hold is enforced in code.

**A debugging story:** the first LLM calls timed out. Ollama's timing fields
showed the default `qwen3:4b` is a thinking-only model - 1,021 reasoning tokens
for "say hello". The instruct variant answered the real prompt in about 71 s.

---

## 7. Confidence score

**How is it calculated?**
`0.4 x min(|z| / 6, 1) + 0.3 x top contribution + 0.3 x min(best similarity / 0.5, 1)`.
Each component is capped at 1 and the weights sum to 1, so the score is in
[0, 1]. High >= 0.70, Medium >= 0.40, Low below.

**Why isn't it a probability?** It is a transparent heuristic, not calibrated
against outcomes. It is shown as "Medium (0.67)", never as "67%". Known
weaknesses: it can be High without evidence (extreme and concentrated changes),
and a wrongly retrieved note raises it.

---

## 8. Software engineering

**Why a modular architecture?** One module per pipeline step, each with its own
tests and a printed smoke check; `app.py` is UI only. The dashboard, the tests
and the evaluation all call the same `analyze_date`.

**Why pytest and mocking?** Tests must be fast, repeatable and run without
Ollama. The HTTP calls are replaced by fakes, so a test can force a timeout or
an invented number and check the fallback. 89 tests use small hand-made data
with known answers; the dashboard is tested headless with Streamlit's
`AppTest`.

**Why CI?** GitHub Actions runs every test on a clean machine on every push - no
secrets and no Ollama needed.

**Why a fallback?** The LLM is the one component allowed to fail; the product
must not. The template always passes the same checks.

**How would you deploy and scale this?** Run detection as a scheduled daily job
reading from the data warehouse and writing results to a table; series are
independent, so detection parallelises per segment; the dashboard reads
precomputed results; the LLM runs on a GPU server or a managed endpoint behind
the same checks. A free public demo would run in fallback mode.

**How did you validate your own improvement ideas?** Three experiments were
measured next to the spec methods: z-score on the relative deviation (precision
50% -> 56%, same recall - promising, but designed and measured on the same data,
so not adopted yet); a cleaner root-cause baseline (no effect); a query from
flagged segments (Hit@1 69% -> 50% - rejected).

---

## 9. Limitations - what the project does not solve

- Seasonal-naive baselines struggle with holidays and permanent level shifts.
- Monitoring many segments increases false alarms (precision 50%).
- Small anomalies in small segments are hard to detect (two ±10% misses).
- Contributions are single-dimension views and overlap.
- TF-IDF misses synonyms that embeddings would catch (5 of 16 notes missed).
- Business notes and data are synthetic, so real-world numbers would be lower.
- The confidence score is a heuristic, not a calibrated probability.
- The public demo cannot run the local LLM.
