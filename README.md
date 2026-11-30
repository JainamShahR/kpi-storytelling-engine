# KPI Storytelling Engine

**Is a change in daily revenue real? Where did it happen? Why did it happen?**
This project answers all three automatically - and then writes a short,
fact-checked explanation with a local LLM.

![tests](https://github.com/JainamShahR/kpi-storytelling-engine/actions/workflows/tests.yml/badge.svg)

| | |
|---|---|
| **Detects** | unusual days with a seasonal baseline and a robust z-score, on the company total and 11 segments |
| **Explains where** | splits the change into region, product and channel contributions |
| **Explains why** | retrieves business notes from the same days with TF-IDF |
| **Tells the story** | a local Qwen model (Ollama) writes it from the computed facts only; every number and citation is checked by code, with a deterministic fallback |
| **Is measured** | on synthetic data with 27 planted anomalies: **25 / 27 found, F1 61% vs 51% for a naive rule, correct root cause in 15 / 15 decomposed cases, right note first in 11 / 16, 23 / 23 LLM stories verified** ([full report](reports/evaluation_results.md)) |

> All data and business notes in this repository are **synthetic** (see
> [Data disclaimer](#13-data-disclaimer)).

---

## 1. Overview

Business teams watch KPI dashboards, but when a number moves, an analyst still
has to work out by hand:

1. **Is the change real** or just normal day-to-day noise?
2. **Where** did it happen - which region, product or channel?
3. **Why** did it happen - is there a known business event behind it?

The KPI Storytelling Engine automates that workflow for daily revenue. The
statistics decide (deterministic, testable); the LLM is used **only** to word
the findings, and its output is verified before anyone sees it.

## 2. Features

- **Seasonal-naive baseline** - expected value = median of the same weekday over
  the last 4 weeks.
- **Robust z-score detection** - median/MAD of the previous 56 days (no data
  leakage), plus a minimum 5% change; severity Moderate / High / Critical.
- **Dimensional decomposition** - contribution of each region, product and
  channel to the change, plus a region x product cross-check.
- **TF-IDF retrieval** - date-filtered business notes ranked by cosine
  similarity; an honest "no relevant evidence found" when nothing matches.
- **Evidence confidence** - a transparent 0-1 score shown as a level
  ("Medium (0.67)"), not as a probability.
- **Local LLM narrative (RAG)** - Ollama + Qwen, versioned prompt, facts-only.
- **Automatic fact checks** - every number and every `[N-xxx]` citation in the
  LLM text is verified; any failure falls back to a deterministic template and
  the reason is shown.
- **Streamlit dashboard** - charts, root cause, evidence and story in one page.
- **Evaluation harness** - precision / recall / F1 against the planted answer
  key, compared with a naive rule; Hit@K for retrieval; LLM check pass rates.
- **89 pytest tests** (LLM mocked, headless UI tests) and **GitHub Actions CI**.

## 3. Architecture

```mermaid
flowchart TD
    A[KPI data] --> B[Preprocessing and validation]
    B --> C[Seasonal-naive baseline]
    C --> D[Robust z-score detection]
    D --> E[Dimensional decomposition]
    E --> F[TF-IDF retrieval]
    D --> G[Evidence confidence]
    E --> G
    F --> G
    G --> H[Structured facts]
    H --> I[Local Qwen LLM]
    I --> J{Fact checks pass?}
    J -- Yes --> K[LLM narrative]
    J -- No --> L[Template fallback]
    H --> L
    K --> M[Streamlit dashboard]
    L --> M
```

**Deterministic layer:** preprocessing, baseline, z-score, anomaly flag,
severity, decomposition, retrieval, confidence. **Generative layer:** only the
wording of the narrative. The LLM never calculates a number or decides a cause.

## 4. Tech stack

Python 3.11 · pandas · NumPy · scikit-learn (TF-IDF, cosine similarity) ·
Ollama + Qwen3 (local LLM) · requests · Streamlit · Plotly · python-dotenv ·
pytest · GitHub Actions

No LangChain, no vector database, no cloud services - by design (see
[Design decisions](#10-design-decisions)).

## 5. Installation

Requires **Python 3.11+**. The LLM part also needs **Ollama**; everything else
works without it.

```bash
git clone https://github.com/JainamShahR/kpi-storytelling-engine.git
cd kpi-storytelling-engine

python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # optional: every setting has a default
```

**Local LLM (optional).** Install Ollama from [ollama.com](https://ollama.com),
start it, and pull a model. The app never downloads models itself.

```bash
ollama pull qwen3:8b                 # default in src/config.py
# On a laptop without a GPU, use the smaller INSTRUCT model instead, and set
# OLLAMA_MODEL=qwen3:4b-instruct and OLLAMA_TIMEOUT_SECONDS=180 in .env:
ollama pull qwen3:4b-instruct
```

> Avoid the plain `qwen3:4b` tag on CPU: it is a thinking-only model that
> ignores `"think": false` - it wrote 1,021 reasoning tokens (191 s) for
> "say hello" during development.

## 6. Running the project

```bash
python generate_data.py              # (re)create data/*.csv - already committed
streamlit run app.py                 # dashboard at http://localhost:8501
pytest                               # 89 tests, no Ollama needed
python run_evaluation.py             # evaluation report, ~10 s
python run_evaluation.py --with-llm  # + one checked LLM narrative per anomaly
```

Every module can also be run on its own for a printed check, e.g.
`python -m src.anomaly_detection`, `python -m src.retrieval`,
`python -m src.pipeline`.

**Deployment note:** free hosting such as Streamlit Community Cloud cannot run
Ollama. A public deployment would run in deterministic-fallback mode (the
dashboard shows this clearly); the full LLM mode runs locally.

## 7. Example output

**The demo case - 2025-09-07 to 09-09**, three overlapping problems planted on
purpose (West -50%, Product B -30%, Retail -20%). The screenshots show its
third day, 2025-09-09: revenue -24.4% (z = -13.9, Critical); West, Product B
and Retail lead their dimensions; two of the three matching notes are
retrieved; the local LLM story was accepted after 118 s.

![Dashboard overview](docs/images/dashboard_overview.png)
![Root cause and evidence](docs/images/dashboard_root_cause.png)
![Generated story](docs/images/dashboard_story.png)

LLM narrative for the first day, 2025-09-07 (qwen3:4b-instruct, from the
evaluation run, accepted by both checks):

> Revenue declined 27.1% to 8.97M, a critical anomaly flagged under the z-score
> rule, with 55% of the decline attributed to Retail channel, 54% to the West
> region, and 46% to Product B. A supplier production issue limits
> replenishment of Product B [N-121], and a logistics partner backlog in West
> results in partial orders for stores [N-119]. Fewer visitors in Retail stores
> are noted, with store managers citing a new competitor nearby [N-120].

Deterministic template for the same day (shown first, and whenever the LLM is
unavailable or fails a check):

> Revenue on 2025-09-07 (Sunday) was 8.97M, 27.1% below the 12.31M expected
> from the last four Sundays. This is a critical anomaly, far outside the
> normal day-to-day range, under the configured statistical rule. The largest
> share of the change comes from Retail (channel view, 55% of the change); in
> the other views, West (54%) and Product B (46%). Business notes from the same
> days (matched by keywords, not confirmed as the cause): [N-121] The supplier
> reported a production problem; ... [N-119] ... [N-120] ...

When no note matches, both versions say so: *"The cause is unknown: it is not
supported by the available business evidence."*

## 8. Evaluation

Measured by `python run_evaluation.py --with-llm` on 682 evaluated days with 27
planted anomalies (24 regular + 3 in the demo case). Full tables:
[`reports/evaluation_results.md`](reports/evaluation_results.md).

**Detection.** A *true positive* is an injected day flagged on the company total
or on the injected segment; a *false positive* is a normal day flagged on any of
the 12 series (every alert a user would see).

| Method | Precision | Recall (days) | F1 | False positives | Anomalies found |
|---|---|---|---|---|---|
| **Robust z-score (this project)** | **50.0%** | **77.8%** | **60.9%** | **42** | **25 / 27** |
| Naive rule: >10% vs same weekday last week | 37.8% | 77.8% | 50.9% | 69 | 25 / 27 |

At equal recall, the robust method raises 27 fewer false alarms. All 20%, 30%
and 50% anomalies are found; the two misses are ±10% changes in one region.

**Root cause** (first detected day of each regular anomaly): top contributor
correct in **15 / 15** decomposed single-segment cases (3 of 18 skipped because
the company total moved less than 2%); 2 / 4 region x product pairs found in
the cross-check.

**Retrieval** (TF-IDF, date-filtered): right note **first in 11 / 16**
(Hit@1 = Hit@3 = 68.8%); "no relevant evidence" correctly returned for 4 / 6
anomalies without a note; all 3 demo notes in the top 3.

**Narrative** (qwen3:4b-instruct on a CPU-only laptop, prompt v4): **23 / 23**
answers passed the number and citation checks, 0% fallback, mean latency 45 s.
The style rule "do not state the z-score" was ignored in 13 / 23 answers -
prompt rules are soft; what must hold is enforced by the checks.

**Experiments** (measured next to the spec methods, not adopted blindly):

| Idea | Result | Decision |
|---|---|---|
| z-score on the relative deviation | FP 42 -> 33, precision 50.0% -> 56.0%, same recall | promising; not the default, because it was designed and measured on the same 27 anomalies |
| Root-cause baseline without flagged reference days | no change | inconclusive |
| Retrieval query from the flagged segments | Hit@1 68.8% -> 50.0% | rejected |

## 9. Project structure

```
kpi-storytelling-engine/
├── app.py                  Streamlit dashboard (UI only)
├── generate_data.py        synthetic KPI data, answer key and business notes
├── run_evaluation.py       writes reports/evaluation_results.md + CSVs
├── src/
│   ├── config.py           every setting in one validated, frozen place
│   ├── preprocessing.py    load, validate, clean, aggregate
│   ├── anomaly_detection.py  seasonal baseline, robust z-score, naive rule
│   ├── decomposition.py    contributions by region / product / channel
│   ├── retrieval.py        TF-IDF index, date filter, query, ranking
│   ├── confidence.py       Evidence Confidence score and explanation
│   ├── narrative.py        prompt, Ollama client, fact checks, template, fallback
│   ├── pipeline.py         build_facts, analyze_date, analyze_period
│   └── evaluation.py       metrics against the answer key
├── tests/                  89 tests on small in-memory datasets (conftest.py)
├── data/                   kpi_data.csv, injected_anomalies.csv, business_notes.csv
├── reports/                evaluation_results.md + eval_*.csv
└── docs/                   phase_log.md (development log), interview_notes.md
```

## 10. Design decisions

- **Median of the last 4 same weekdays** as the expected value: compares like
  with like (Saturdays with Saturdays) and avoids the *echo* problem - one bad
  week cannot make the next normal week look abnormal.
- **Robust z-score (median / MAD)** instead of mean / standard deviation: past
  anomalies sit in the window and would inflate a standard deviation. Only past
  days are used, so there is no data leakage (tested).
- **A 5% minimum change** next to |z| >= 3: very stable series can make tiny,
  commercially irrelevant moves look statistically unusual.
- **Contribution, not percentage change,** ranks the causes: a small category
  can fall 60% and still explain little of the total. Contributions add up to
  100% *within* a dimension, never across - region, product and channel are
  three views of the same change.
- **Mean baseline for decomposition, median for detection:** means add up
  exactly (contributions sum to 100%); medians are robust but do not add up.
- **TF-IDF with a date filter first:** TF-IDF only sees words, so a perfect
  match from six months ago must be removed before ranking. 143 short notes do
  not need a vector database or embeddings.
- **A local LLM:** free, private (company numbers stay on the machine), works
  offline, no API key to leak.
- **Facts-only prompting with automatic checks:** the LLM receives
  pre-formatted strings ("8.97M", "27.1%") and copies them; code then verifies
  every number and citation. Decisions the model got wrong (when to say "cause
  unknown") were moved into code.
- **A deterministic fallback:** the app works without Ollama and never shows an
  unverified LLM answer.
- **Confidence shown as a level** ("Medium (0.67)"): it is a heuristic, not a
  calibrated probability, so it is never written as "67%".

## 11. Limitations

- **Synthetic data:** planted anomalies are clean; real data has unlabelled
  holidays and outliers, so real precision would be lower.
- **Seasonal-naive baselines** struggle with moving holidays and permanent
  level shifts.
- **Monitoring 12 series costs false alarms:** precision is 50%, and 25 of the
  42 false positives fall on weekends.
- **Small changes in small segments** are hard to detect (the two ±10% regional
  anomalies were missed).
- **Contributions are single-dimension views** and overlap.
- **TF-IDF misses synonyms and word forms** ("declined" vs "decline"), and the
  query can be diluted by contributor categories that are only proportional
  shares (5 of 16 notes missed).
- **The confidence score is a heuristic:** it can be High without evidence, and
  a wrongly retrieved note raises it.
- **LLM style rules are only partly followed**, and numbers written as words
  ("ninety percent") are invisible to the number check.
- **The public demo cannot run the local LLM.**

## 12. Future improvements

Not implemented on purpose (out of scope for v1):

- Embedding-based retrieval (synonyms, word forms).
- Better forecasting models and holiday calendars.
- Confirming the relative-deviation z-score on a fresh dataset before adopting it.
- Additional additive KPIs (orders, units sold) through configuration.
- Real enterprise data - e.g. a case study on the public Corporación Favorita
  retail dataset.
- Drill-down inside a segment (e.g. decomposing West by product).

## 13. Data disclaimer

All KPI data and business notes are **synthetic**, generated by
`generate_data.py` with a fixed seed. They do not represent any real company,
person or event.

## License

MIT - see [LICENSE](LICENSE).
