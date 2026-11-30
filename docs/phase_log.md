# Development Log

One entry per build phase: the goal, what was built, the key decisions and how
the phase was verified. Every number in the "Verified" sections comes from an
actual run - nothing is estimated. The log is updated at the end of each phase.

## Progress

| Phase | Topic | Status |
|---|---|---|
| 1 | Project skeleton, configuration, CI | ✅ Done |
| 2 | Synthetic KPI data + injected anomalies (answer key) | ✅ Done |
| 3 | Preprocessing and validation + tests | ✅ Done |
| 4 | Seasonal-naive baseline + tests | ✅ Done |
| 5 | Robust z-score detection, severity, naive detector + tests | ✅ Done |
| 6 | Dimensional decomposition + cross-check + tests | ✅ Done |
| 7 | Business notes generation | ✅ Done |
| 8 | TF-IDF retrieval + tests | ✅ Done |
| 9 | Evidence confidence score + tests | ✅ Done |
| 10 | Facts builder, prompt, Ollama/Qwen client | ✅ Done |
| 11 | Fact checks + deterministic fallback + tests | ✅ Done |
| 12 | Pipeline + Streamlit dashboard | ✅ Done |
| 13 | Complete test suite, CI green | ✅ Done |
| 14 | Evaluation report | ✅ Done |
| 15 | README + interview notes | ✅ Done |
| 16 | Real-data case study (added by decision, see below) | ⬜ |

## Decisions log

- **Synthetic data stays the core; real data comes later as a case study.**
  Decided after Phase 4 (option A). Synthetic data has an answer key, which is
  what makes precision, recall and F1 measurable; real data has none. After
  the evaluation (Phase 14), Phase 16 will run the same pipeline on a public
  dataset. The main candidate is Kaggle "Store Sales - Time Series
  Forecasting" (Corporación Favorita, Ecuador), which comes with a real
  holidays/events file and contains the 16 April 2016 earthquake. The raw data
  will not be committed (licence); a download script will be provided instead.
- **Git history rewritten once (2026-10-01).** The first commit's message
  contained a co-author line that made an AI assistant appear as a repository
  contributor on GitHub.
  - It was removed with `git filter-branch --msg-filter` and force-pushed.
  - Only commit messages changed: `git diff` between the old and new history
    was empty. All commit IDs changed, and the IDs in this log are the new
    ones.
- **This log was first committed after Phase 6.** It had been kept locally
  since Phase 3 but was never added to a commit. It was committed in `623a0f3`
  ("docs: add development phase log and data overview chart"), together with
  `docs/images/data_overview.png`, the Phase 2 chart exported as a picture.

## Environment

- Python 3.11.16, installed with `uv` (Homebrew could not install it because
  the installed Xcode was too old). Project virtual environment: `.venv/`.
- Dependencies are listed in `requirements.txt`.

---

## Phase 1 - Project skeleton, configuration, CI

**Goal:** a foundation that every later phase plugs into. No data and no
analysis yet.

**Built**
- Folder layout: `src/`, `tests/`, `data/`, `reports/`, `docs/`.
- `src/config.py`: every tunable number in one place, read from environment
  variables with defaults from `.env.example`. There are four frozen groups
  (`anomaly`, `retrieval`, `confidence`, `llm`), and each one validates itself.
- `tests/test_config.py` (16 tests), `pytest.ini`, `requirements.txt`,
  `.gitignore`, `.env.example`, `LICENSE`, a stub `README.md`.
- `.github/workflows/tests.yml`: GitHub Actions runs `pytest` on Python 3.11
  on every push.

**Key decisions**
- No magic numbers in analysis code: thresholds are changed in one place.
- Fail fast: an invalid value (e.g. `ZSCORE_THRESHOLD=three`, or weights that
  do not sum to 1) stops the program at start-up with a message naming the key.
- Settings are frozen (read-only), so no module can change them mid-run.
- `load_settings(env=...)` takes the environment as an argument, so tests
  never depend on the developer's own `.env`.

**Verified**
- `python -m src.config` printed the validated configuration.
- `pytest`: 16 passed.
- GitHub Actions run 35503379998: success.
- Commit `5f8f6c9` - "chore: scaffold project, configuration and CI".

**Interview questions**
1. Why keep all configuration in one validated module?
2. Why compare `abs(total - 1.0) > 1e-9` instead of `total == 1.0`?
3. Why does `load_settings` accept the environment as a parameter?

---

## Phase 2 - Synthetic KPI data and injected anomalies

**Goal:** realistic data containing anomalies whose dates, segments and sizes
are known, so detection quality can be measured later instead of guessed.

**Built**
- `generate_data.py` writes `data/kpi_data.csv` (daily revenue and orders for
  4 regions x 4 products x 3 channels = 48 series) and
  `data/injected_anomalies.csv` (the answer key).
- The revenue model is
  `base share x weekly pattern x trend (+10%/yr) x yearly wave (+/-4%, peak mid-Nov) x noise (8%)`.
- 24 regular anomalies: each of 10/20/30/50% appears 3 times as a decline and
  3 times as an increase. 20 hit a single segment and 4 hit a region x product
  pair.
- A demo case with three overlapping declines on the same 3 days: West -50%,
  Product B -30%, Retail -20%.
- `python generate_data.py --plot` saves an interactive chart to
  `reports/data_overview.html` (git-ignored).

**Key decisions**
- Balanced design (6 anomalies per size, 12 up / 12 down), so recall per size
  can be compared fairly.
- Region x product pairs use only 30% or 50%: a pair is about 8% of revenue,
  so a 10% change there would be undetectable by design.
- The demo trio overlaps on purpose and occupies one calendar slot, which is at
  least 21 days from every other anomaly.
- No anomalies in the first 60 days, because baselines need history.
- One fixed seed (42) is split into independent random streams, so changing the
  anomaly design never changes the revenue noise.
- The script checks every rule of the specification before saving and stops
  with an error if one is broken.
- Fix during the phase: the chart first loaded plotly.js from a CDN and opened
  blank. The library is now embedded in the HTML file.

**Verified** (output of `python generate_data.py --plot`)
- 35,088 rows (731 days x 48 series), 2024-01-01 -> 2025-12-31.
- Daily total revenue: mean 10.98M, min 8.41M, max 13.86M.
- Weekend vs weekday: +10.1%. 2025 vs 2024: +9.5%.
- Q4 is the highest quarter in both years, and every 2025 quarter is above
  the same 2024 quarter.
- 27 anomalies (24 regular + 3 demo): 6 per size, 12 declines / 12 increases.
  By segment: 7 region, 7 product, 6 channel, 4 region x product.
  20 of 27 (74%) have a business note.
- Closest start dates are 24 days apart (minimum 21). The demo case is on
  2025-09-07.
- Reproducible: the MD5 of both CSV files was identical before and after
  re-running (`kpi_data.csv` 9e73eff5b72cc1617a9205991edb9e7d,
  `injected_anomalies.csv` 383c880010566a5d53f925afebef98c4).
- The chart showed the weekly zigzag, the upward trend and the large injected
  anomalies. Small ones were barely visible in the total, as expected.
- `pytest`: 16 passed.
- Commit `6ba8204` - "feat: generate synthetic KPI data with injected anomaly answer key".

**Lessons worth remembering**
- Dilution: impact on the total is roughly segment share x size. West -30%
  moves the total by about -7.8%, and Partner -10% by only about -2%. This is
  why detection must also run per segment.
- The 28-day mean in the chart jumps near big anomalies because a mean is
  pulled by outliers. This is why the baseline (Phase 4) uses a median.

**Interview questions**
1. Why synthetic data instead of a public dataset?
2. Why a fixed seed, and why separate random streams?
3. Why are some anomalies invisible in total revenue, and what does that imply?
4. Why no anomalies in the first 60 days, and why at least 21 days apart?

---

## Phase 3 - Preprocessing and validation

**Goal:** turn the raw CSV into a complete, continuous daily table, and catch
bad data loudly before it can turn into fake anomalies.

**Built**
- `src/preprocessing.py`:
  - `load_data(path)` reads the CSV and gives a helpful error if the file is
    missing.
  - `validate_data(df)` returns a `ValidationReport` (errors, warnings,
    counts) and never modifies the data.
  - `clean_data(df)` refuses data with errors, then drops unusable rows and
    fills gaps.
  - `aggregate_kpi(df, kpi, dimension, category)` returns the daily series for
    the company or one segment.
- `DataValidationError` carries the full report.
- `tests/test_preprocessing.py` (6 tests) and a `small_kpi_df` fixture in
  `tests/conftest.py` (14 days x 48 segments, revenue 100 each).

**Key decisions (bad-data strategy: never silently invent or discard numbers)**

| Problem | Decision | Why |
|---|---|---|
| Unknown region/product/channel | error | dropping it would understate totals |
| Missing, non-numeric or negative revenue | error | filling 0 would invent a -100% drop |
| Same key twice with different values | error | the correct value is unknown |
| Exact duplicate row | warning, drop copy | a double load |
| Empty date/region/product/channel | warning, drop row | cannot be placed in a series |
| Absent date x segment row | warning, fill 0 | no row = no sales (as specified) |
| Whole day absent | warning, fill 0 | as specified, but flagged: it will look like a -100% drop |

**Verified**
- `pytest tests/test_preprocessing.py -v`: 6 passed. `pytest`: 22 passed.
- `python -m src.preprocessing` on the generated data: validation passed with
  0 errors and 0 warnings, and every problem count was 0 over 731 days. The
  clean table has 35,088 rows (2024-01-01 -> 2025-12-31). The company total
  and the West series each have 731 daily values; on the first day West was
  2,687,748.44 of 10,106,514.00 (26.6%, matching its designed 26% share).
- On a copy with 4 planted problems, validation failed with 3 errors and
  1 warning:
  - the unknown region `Nort`;
  - one negative revenue;
  - one conflicting duplicate (2024-01-01 / North / Product A / Online);
  - the warning: 2 missing combinations (the dropped row and the row whose
    region became invalid).
  `clean_data` refused the data.
- Commit `336a628` - "feat: add data validation and cleaning with tests".

**Interview questions**
1. What is the difference between an error and a warning in your validation,
   and who decides?
2. Why is a missing row filled with 0 but a blank revenue value an error?
3. Why is an unknown category an error instead of just dropping the row?
4. Why does `validate_data` never modify the data?
5. What does `reindex(..., fill_value=0)` do, and why does it not overwrite
   existing values?

---

## Phase 4 - Seasonal-naive baseline

**Goal:** an "expected" value for every day, so each day can be judged against
what is normal for that weekday.

**Built**
- `src/anomaly_detection.py`:
  - `seasonal_baseline(series, period, weeks)` returns, for each day, the
    median of the same weekday 1-4 weeks earlier.
  - `compute_deviations(series, settings)` returns date, actual, expected,
    deviation and relative_deviation for every day.
- `tests/test_anomaly.py` (5 tests) on hand-made toy series.

**Key decisions**
- Compare with the same weekday: this removes the weekly pattern, so a normal
  Saturday is not "unusual".
- Use the median of 4 weeks, not "same day last week": this avoids the echo
  problem, where last week's anomaly makes a normal day look abnormal. Also not
  the mean: one -50% day would drag a 4-week mean down by 12.5%.
- A day is evaluated only with at least `BASELINE_WEEKS - 1` reference values
  (3 of 4 by default, as in the spec). This generalises the spec's fixed "3"
  so it stays valid if `BASELINE_WEEKS` is changed; the default behaviour is
  identical.
- If expected is 0, the relative deviation is NaN (undefined) instead of
  infinity.
- A series with a missing day is rejected, because a shift of 7 positions must
  mean 7 days.
- `compute_deviations` is a small helper not named in the spec's function list.
  It produces the per-day values required by the spec (actual, expected,
  deviation, relative deviation), and Phase 5's `detect_anomalies` builds on it.

**Verified** (output of `pytest` and `python -m src.anomaly_detection`)
- `pytest tests/test_anomaly.py -v`: 5 passed. `pytest`: 27 passed.
- Company total: 21 warm-up days without a baseline; the first evaluated day
  is 2024-01-22.
- Demo case at company level:

  | Day | Actual | Expected | Relative deviation |
  |---|---|---|---|
  | Sun 2025-09-07 | 8.97M | 12.31M | -27.1% |
  | Mon 2025-09-08 | 8.41M | 11.22M | -25.0% |
  | Tue 2025-09-09 | 8.63M | 11.41M | -24.4% |

  Sunday drops most because Retail (-20%) is a larger share of weekend revenue.
- 20 single-segment anomalies, measured on each segment's own series: the
  measured deviation was close to the injected size in every case. Examples:
  A-006 North -50% -> -49.9%, A-017 Product B -50% -> -48.8%, A-002 Partner
  -10% -> -10.0%.
  - Average gap about 1.7 percentage points (worked out from the printed
    table).
  - Largest gaps: A-003 North +30% -> +23.8% (a single day, noise) and
    A-024 East +50% -> +55.4%.
- Commit `e0dac87` - "feat: add seasonal-naive baseline with tests".

**Interview questions**
1. What is a seasonal-naive baseline, and why is it "naive"?
2. Why the median of the last 4 same weekdays rather than "same day last week"
   or a 4-week mean? (the echo problem)
3. Why are the first 21 days not evaluated?
4. What is the difference between deviation and relative deviation, and when
   is the relative deviation undefined?
5. What can this baseline not handle? (holidays that move between weekdays,
   permanent level shifts)

---

## Phase 5 - Robust z-score detection

**Goal:** decide which deviations are anomalies, using a rule that adapts to
how noisy each series normally is.

**Built** (in `src/anomaly_detection.py`)
- `robust_zscore(deviation, window, min_periods)` computes
  `(deviation - median(past 56 days)) / (1.4826 x MAD(past 56 days))`.
  The window excludes today.
- `severity_from_z(z, threshold)` gives Moderate / High / Critical at
  |z| >= 3 / 4 / 5 (the bands move with the threshold).
- `detect_anomalies(series, settings)` applies the rule: |z| >= 3 AND
  |relative change| >= 5%. It adds `is_anomaly`, `severity` and `direction`.
- `detect_all_levels(df, settings)` runs the rule on 12 series: the company
  total, 4 regions, 4 products and 3 channels. The list is `DETECTION_LEVELS`.
- `naive_detector(series)` flags days more than 10% away from the same weekday
  last week. It exists only as the evaluation baseline.
- 7 new tests in `tests/test_anomaly.py`.

**Key decisions**
- Use the median and MAD rather than the mean and standard deviation: past
  anomalies sit inside the 56-day window, and a standard deviation would be
  inflated by them.
- The factor 1.4826 makes MAD equal the standard deviation for normal data,
  so |z| = 3 keeps its usual meaning.
- The past window excludes today (no data leakage). A test proves that
  changing a later value never changes an earlier z-score.
- Two conditions must hold. |z| >= 3 alone flags commercially tiny moves on
  very stable series, which is why a 5% minimum change is also required.
- A zero MAD (constant history) is replaced by epsilon = 1e-9 and a warning
  is logged.
- Days without enough history get severity "Not evaluated" instead of
  "Normal", so a warm-up day is never presented as a checked normal day.
  (The spec says such days are "not evaluated"; this makes it visible.)
- Fix to Phase 1 code: `AnomalySettings.warmup_days` said 56 (28 + 28). The
  baseline needs 21 days (3 of 4 weeks), so the true warm-up is 21 + 28 = 49.
  The property, its test, and a new test that checks the first z-score
  appears on day 49 now agree.

**Verified** (output of `pytest` and `python -m src.anomaly_detection`)
- `pytest tests/test_anomaly.py -v`: 12 passed. `pytest`: 34 passed.
- First evaluated day: day 49. Monitored series: 12.
- 271 flagged series-days across 85 distinct dates. By severity: Critical
  123, Moderate 103, High 45. Per series: Company total 27, North 26,
  South 20, East 16, West 18, Product A 21, Product B 30, Product C 24,
  Product D 19, Online 26, Retail 22, Partner 22.
- **25 of 27 injected anomalies detected** (at least one day flagged on the
  company total or on the injected segment).
  - All 4 region x product pairs were caught, with max |z| between 3.4
    and 5.8.
  - Missed: A-018 South -10% and A-020 East +10%, both with max
    |z| = 2.7, just under the threshold. This is the expected "small change
    in a segment" limitation.
- 42 flagged dates had no injected anomaly (false alarms under this rule).
  The first examples were 2024-02-26, 02-29, 03-09, 03-16, 03-17 and 03-23.
  Derived from the same output: 85 - 42 = 43 flagged dates fall inside the
  54 injected anomaly days.

**Observation to investigate in Phase 14 (not changed yet)**
- 4 of the 6 listed false-alarm dates are weekends. A possible cause: the
  spec computes z on the absolute deviation (currency). With noise
  proportional to level, weekend days of Retail/Online (and weekdays of
  Partner) have a larger spread than the 56-day MAD assumes, which inflates
  their z-scores.
- A candidate fix is to compute z on the relative deviation instead. That
  would change the spec's formula, so it will only be tested, with measured
  precision/recall for both versions, if approved.

**Interview questions**
1. What is a z-score, and why a robust one (median/MAD) instead of mean/std?
2. Why multiply MAD by 1.4826?
3. Why exclude today from the window, and how does the test prove it?
4. Why require both |z| >= 3 and a 5% change?
5. Why monitor 12 series, and what does that cost in false alarms?
6. Which anomalies were missed, and why? (A-018, A-020: +/-10% in one
   region, max |z| 2.7)

- Commit `9ab9df7` - "feat: add robust z-score anomaly detection with severity
  and naive baseline".

---

## Phase 6 - Root-cause decomposition

**Goal:** for a flagged day, show which regions, products and channels
caused the company's change, and how much of it each one explains.

**Built**
- `src/decomposition.py`:
  - `decompose(df, date, settings)` returns a `Decomposition` with the
    company totals and one ranked table per dimension. Each table has
    baseline, actual, absolute_change, pct_change and contribution_pct.
  - `top_contributors(decomposition, n)` returns the n largest contributions
    across dimensions; the first one is the overall top contributor.
  - `cross_dimension(df, date, settings, dims, n)` returns the top region x
    product combined segments.
- `MIN_DECOMPOSITION_CHANGE = 0.02` in `src/config.py`.
- `tests/test_decomposition.py` (5 tests) and a `decomposition_df` fixture.
  In the fixture every day is identical and products differ in size
  (A 480, B 360, C 240, D 120 per day).

**Key decisions**
- Rank by contribution (share of the total change), not by percentage
  change. A small category with a large percentage change can explain little
  of the total.
- Contributions add up to 100% within each dimension and are never added
  across dimensions, because region, product and channel are overlapping
  views of the same change. A test shows the same change counted as 100% in
  both the region and the product view.
- The decomposition uses a mean baseline (same 4 reference days as
  detection). Means add up exactly, so contributions sum to exactly 100%.
  Detection uses the median for robustness, and medians do not add up.
- If the total change is below 2% of the baseline, the decomposition is
  skipped and a clear message is returned (the percentages would explode).
- Spec deviation: `decompose` returns a small `Decomposition` dataclass
  instead of a bare `dict[str, DataFrame]`. The dict is still there
  (`by_dimension`), but a bare dict cannot carry the totals or the "skipped"
  message the spec asks for.
- Spec deviation: `cross_dimension` takes `settings`, because it needs the
  baseline settings (same reference days as detection).
- The company total is always decomposed. Drilling down inside a segment is
  listed as a future improvement in the spec, so it is not built.

**Verified** (output of `pytest` and `python -m src.decomposition`)
- `pytest tests/test_decomposition.py -v`: 5 passed. `pytest`: 39 passed.
- Demo case, Sun 2025-09-07: total 8.97M vs baseline 12.36M (-27.4%).
  - The top contributor of each dimension is the planted segment:
    - region: West, -57.0%, contribution 54.3%;
    - product: Product B, -42.5%, contribution 45.9%;
    - channel: Retail, -37.0%, contribution 54.9%.
  - Top 3 across dimensions: Retail 54.9%, West 54.3%, Product B 45.9%. The
    overall top is Retail by 0.6 points; on a Sunday Retail is a larger share
    of revenue.
  - Cross-check: West x Product B is first (-67.0%, contribution 19.3%).
- 24 regular anomalies, each decomposed on its first day:
  - 8 skipped because the company total moved by less than 2%. These include
    all region x product pairs except A-013, and the +/-10% anomalies.
  - 15 single-dimension anomalies decomposed: top-1 correct 14 of 15, top-3
    correct 14 of 15.
  - 1 pair decomposed (A-013 West x Product D): ranked #1 in the
    cross-check.

**Finding: the mean baseline is contaminated by earlier anomalies**
- The one wrong result is A-018 (South -10%, Wed 2025-06-18). The company
  total showed +2.7% instead of a decline, and South's contribution was -19%.
- Its reference day 28 days earlier, Wed 2025-05-21, is inside A-017
  (Product B -50%). That day lowers the 4-day mean baseline by roughly a
  quarter of a -15% day, i.e. about 3.75%. This is consistent with the total
  flipping from about -2% to +2.7%.
- The same alignment (a reference day exactly 28 days back falling inside the
  previous anomaly) also occurs for A-008, A-009, A-011 and A-020.
  - These are 5 of the 6 small single-dimension cases that were skipped or
    wrong.
  - The injected anomalies are about 28 days apart, so t-28 often lands on
    the previous one.
- Detection is not affected: the median of 4 ignores one bad reference day.
  The mean used here (needed so contributions add up to 100%) is affected.
- Candidate fix, to measure in Phase 14 if approved: compute the
  decomposition baseline as the mean of the reference days that were not
  flagged as anomalies. The contributions would still add up to 100%.

**Other observations**
- Contributions above 100% (A-004 120%, A-010 134%, A-026 169%) are correct:
  the other categories moved the opposite way and partly offset the change,
  so the planted category explains more than the whole net change.

**Interview questions**
1. Why rank by contribution instead of percentage change?
2. Why do contributions add to 100% within a dimension but not across?
3. Why a mean baseline here when detection uses a median?
4. What does a contribution above 100% mean?
5. Why skip the decomposition when the total change is below 2%?
6. What went wrong for A-018, and how would you fix it?

- Commit `5f00476` - "feat: add root-cause decomposition with region x product
  cross-check".

---

## Phase 7 - Business notes

**Goal:** the text evidence that retrieval (Phase 8) will search. It must be
realistic enough that finding the right note is a real test.

**Built** (in `generate_data.py`, as the spec asks)
- `build_business_notes` creates two kinds of notes:
  - one matching note for each anomaly with `has_note = True`, dated inside
    the anomaly period or up to 2 days before it;
  - a distractor note every 5-7 days about an unrelated event.
- Note ids (`N-001`...) are assigned after sorting by date.
- `NOTE_TEMPLATES` has 2 phrasings for each of the 29 possible causes;
  `DISTRACTOR_TEMPLATES` has 24 unrelated events, including a few near misses.
- `validate_notes` refuses to save if a rule is broken:
  - every note is dated inside the data range;
  - each anomaly with a note has exactly one, dated in its window;
  - no anomaly without a note has one;
  - about 70% of anomalies have a note;
  - all categories are valid.
- The output is `data/business_notes.csv`, with the columns `note_id, date,
  region, product, channel, topic, description, anomaly_id`.

**Key decisions**
- Wording uses synonyms instead of the cause label. For example, the cause
  "distributor disruption" is written as "shortage of trucks ... running
  behind schedule" or "shipment backlog ... partial orders". Retrieval must
  find meaning, not an identical string.
- `anomaly_id` is filled only for matching notes and is used ONLY by the
  evaluation; retrieval must never read it. Ids are assigned after sorting by
  date, so an id does not reveal whether a note is real or a distractor.
- Which anomalies get a note was decided in Phase 2 (`has_note`). Phase 7 only
  writes the text, so the answer key does not change.
- Distractors may fall inside an anomaly's time window. Within 3 days of an
  anomaly, though, they never name that anomaly's segment. They stay
  "unrelated events on other segments" (spec wording) but still compete in
  the same time window.
- Near-miss distractors (a twenty-minute app slowdown, one late delivery) use
  words similar to real causes, to test ranking honestly.
- No digits in any note text, so the later number check stays simple.
- Notes use a third random stream from the same seed (42). `spawn(3)` yields
  the same first two streams as `spawn(2)`, so the KPI data and the answer key
  must stay byte-identical; this is checked with MD5.

**Note for Phase 8:** product names like "Product B" are a problem for
scikit-learn's default tokenizer. It drops one-letter tokens ("b"), and "a" is
an English stop word, so every product would look the same. Retrieval will
need to keep product names as single tokens.

**Verified** (output of `python generate_data.py` and `pytest`)
- Reproducibility: the MD5 of `kpi_data.csv` (9e73eff5b72cc1617a9205991edb9e7d)
  and `injected_anomalies.csv` (383c880010566a5d53f925afebef98c4) was
  identical before and after adding the notes stream, and equal to the
  Phase 2 values.
- 143 notes: 20 explain an injected anomaly, 123 are distractors.
- Anomalies with a note: 20 of 27 (74%). That is 17 of the 24 regular
  anomalies (round(0.70 x 24) = 17) plus the 3 demo anomalies.
- Without a note: A-003, A-004, A-006, A-012, A-014, A-018, A-025. These
  include large anomalies (A-006 North -50%, A-004 West -30%), so the
  "cause unknown" case is tested on clearly detectable days too.
- Note dates: 2024-01-02 -> 2025-12-31, all inside the data range.
- Distractor spacing: every 5-7 days (mean 6.0). 41 distinct topics.
- Demo case: three matching notes, all dated 2025-09-09 (inside the
  2025-09-07 -> 09-09 period): N-119 West logistics backlog [A-021], N-120
  lower Retail footfall [A-023], N-121 Product B supply problem [A-022].
- `pytest`: 39 passed. (Phase 7 adds no unit tests; the spec asks for none.
  `validate_notes` checks every rule on each run and refuses to save
  otherwise.)

**Interview questions**
1. Why are notes written with synonyms instead of the cause label?
2. What are distractor notes for, and what is a "near miss"?
3. Why must retrieval never read `anomaly_id`?
4. Why are note ids assigned after sorting by date?
5. Why does adding a third random stream not change the KPI data?

- Commit `f1c0dee` - "feat: generate business notes with matching and
  distractor notes".

---

## Phase 8 - TF-IDF evidence retrieval

**Goal:** for an anomaly, find the few business notes that may explain it, or
say honestly that there is no relevant evidence.

**Built**
- `src/retrieval.py`:
  - `load_notes(path)` reads `business_notes.csv` WITHOUT the `anomaly_id`
    column (`usecols`), so the evaluation-only link never enters retrieval.
  - `normalise_text(text)` rewrites "Product B" as the single token
    "product_b".
  - `build_index(notes)` fits a `TfidfVectorizer` once on every note's
    topic + description + region + product + channel (English stop words,
    unigrams + bigrams) and returns a small `NoteIndex` dataclass.
  - `build_query(kpi, direction, categories)` builds the query from
    deterministic results: KPI name + direction words + categories.
  - `retrieve(index, query, start, settings, end=None)`: date filter
    (+/- `RETRIEVAL_WINDOW_DAYS` around the period), cosine similarity,
    drop below `MIN_SIMILARITY`, top `TOP_K`. Empty result = "no relevant
    evidence found".
- `tests/test_retrieval.py` (6 tests) and a `notes_df` fixture in
  `tests/conftest.py` (9 hand-made notes: a March group for ranking, a June
  group for the date window).

**Key decisions**
- Date filter BEFORE ranking: TF-IDF has no notion of time.
- Fit once on all notes. IDF therefore uses later notes too; this leaks word
  statistics, not answers. Documented as a limitation.
- Product names as single tokens. Fixes a concrete problem: the default
  tokenizer drops one-letter tokens ("b") and "a" is a stop word, so all four
  products became the word "product". Small pre-processing step, no new
  library.
- Ties in similarity are broken by note id, so the order is deterministic.
- `retrieve` takes an optional `end` date so the window covers a multi-day
  anomaly period ("within RETRIEVAL_WINDOW_DAYS of the anomaly period").
- The smoke check builds the query as the pipeline will: top 3 contributors
  from `decompose`, or the flagged segments when the decomposition is skipped.
  This logic moves to `src/pipeline.py` in Phase 12.

**Verified** (output of `pytest` and `python -m src.retrieval`)
- `pytest tests/test_retrieval.py -v`: 6 passed (52 s, the first-ever
  scikit-learn import). `pytest`: 45 passed in 4.6 s.
- Index: 143 notes, 672 terms (unigrams + bigrams).
- Query per anomaly from the first to the last flagged day in its period
  (flags on any of the 12 series):
  - Regular anomalies WITH a note that were queried: 17.
    **Hit@1 10 of 17, Hit@3 11 of 17.** Rank 1: A-001, A-002, A-007, A-008,
    A-011, A-013, A-017, A-019, A-026, A-027. Rank 2: A-015. Not found:
    A-005, A-009, A-010, A-016, A-020, A-024.
  - Regular anomalies WITHOUT a note that were queried: 6. "No evidence"
    returned for 4 (A-003, A-004, A-006, A-012). Wrong evidence for A-014
    (N-082) and A-025 (N-132).
  - Demo day: the three true notes are exactly the top 3 (N-121 0.17,
    N-119 0.14, N-120 0.12).
  - A-018 was not queried: no series was flagged in its period.
  - A-020 was queried only because an unrelated Product C flag fell in its
    period; East itself was not flagged (consistent with Phase 5).
  - These are smoke-check numbers. The official retrieval metrics come from
    Phase 14.

**Failure analysis (from reading the notes behind each miss)**
- Main cause: query dilution. "Top 3 contributors across dimensions" always
  includes the top category of the OTHER dimensions, which for a
  single-segment anomaly are just their normal proportional shares
  (e.g. A-005 Partner +20% -> query "Partner South Product A").
  - These noise categories pull in distractors: A-010 returned a Product B
    packaging note, A-015 ranked a West note first, A-025 returned a
    Product B note.
  - They also push the correct note below 0.10 (A-005, A-024), because
    segment words like "Partner" and "East" appear in many distractors and
    get a low IDF.
- Direction words can match near-miss distractors: "campaign" matches
  "Campaign planning" notes (A-016, A-025).
- No stemming: "declined" does not match "decline", and "delays" does not
  match "delay".

**Candidate fix, to measure in Phase 14 (not changed yet)**
- Build the query from the segments that detection flagged on that day
  (strongest |z| first), and fall back to the top contributors only when no
  segment is flagged. Detection already says which segment is abnormal, so
  this adds no new parameter. It does change the spec's query definition,
  so it will be measured against the current version first.
- It is not tuned now on purpose. Changing the query after looking at these
  17 anomalies, then reporting Hit@K on the same 17, would overstate the
  result (tuning on the test set).

**Interview questions**
1. What is TF-IDF, and what is cosine similarity?
2. Why filter by date before ranking?
3. Why did "Product B" need special handling?
4. How do you guarantee retrieval never uses the answer key?
5. Why TF-IDF and not embeddings, and what does TF-IDF miss here?
6. Why not fix the query right away after seeing the misses?

- Commit `b2e2932` - "feat: add TF-IDF evidence retrieval with date filter
  and tests".

---

## Phase 9 - Evidence confidence score

**Goal:** one transparent number that says how well a finding is supported,
shown as a level ("Evidence confidence: High (0.82)"), never as a
probability.

**Built**
- `src/confidence.py`:
  - `evidence_confidence(z_score, top_contributor, similarity, settings)`
    returns an `EvidenceConfidence` (score, label, the three strengths,
    explanation) with `display()`.
  - The formula, from spec Section 16:
    - `anomaly = min(|z| / 6, 1)`
    - `contribution = top contribution % / 100`, clipped to [0, 1]
    - `evidence = min(best similarity / 0.5, 1)`, or 0 without evidence
    - `score = 0.4 x anomaly + 0.3 x contribution + 0.3 x evidence`
    - label: High (>= 0.70), Medium (>= 0.40), Low
  - `confidence_label(score, config)` and `best_similarity(evidence)`.
- `tests/test_confidence.py` (5 tests).

**Key decisions**
- Every component is capped at 1 and the weights sum to 1 (validated in
  `config.py`), so the score is always in [0, 1].
- The label is decided on the score rounded to the 2 displayed decimals, so
  "0.70" is never labelled Medium (0.6996 -> High; tested).
- The explanation calls each component strong / moderate / weak, reusing the
  0.70 / 0.40 label cut-offs, so no new thresholds are added.
- A skipped decomposition gives a contribution of 0, and no evidence gives an
  evidence strength of 0. A NaN z-score is refused (ValueError), because
  confidence only makes sense for evaluated days.

**Verified** (output of `pytest` and `python -m src.confidence`)
- `pytest tests/test_confidence.py -v`: 5 passed. `pytest`: 50 passed.
- Smoke check: 26 detected anomalies (the 3 demo anomalies share one day; A-018
  was not flagged). Analysed level = the strongest flagged series on the
  first flagged day; query and evidence as in Phase 8.
- Labels: High 12, Medium 10, Low 4.
- Sensible cases:
  - Strong, concentrated and supported -> High: A-008 0.82, A-010 0.85,
    A-013 0.82, A-015 0.84, A-019 0.88.
  - Borderline and unexplained -> Low: A-009 0.26, A-012 0.23, A-020 0.22.
  - Demo day: Medium 0.67. Three overlapping causes, so the change is only
    "partly concentrated" (Retail 55%).
- Evidence strength never exceeded 0.62 (best similarity 0.31 against the
  0.5 cap), so the evidence term added at most 0.19 to any score.

**Findings (not changed; recorded as limitations)**
1. High without evidence. With an extreme z (>= 6) and a contribution
   >= 100%, the score reaches exactly 0.4 + 0.3 = 0.70 = High with no note at
   all: A-004 and A-006. The score measures how solid the finding is, not
   whether its cause is known. The explanation states "no supporting
   evidence found".
2. Wrong evidence raises confidence. A-014 (High 0.76) and A-025 (High
   0.77) have no true note; a distractor raised the score. A-010 (High 0.85)
   used a wrong note. Similarity cannot tell a relevant note from a
   lookalike, so better retrieval (Phase 14 query variant) directly improves
   this score.
3. Segment-level anomalies are penalised. When the company total moves less
   than 2%, the decomposition is skipped and contribution = 0. Example: A-001
   found its correct note but scored Low 0.34. The contribution component
   measures concentration of the company change, which does not fit an
   anomaly found in one segment. To revisit in Phase 12, when the pipeline
   analyses a selected level.

**Interview questions**
1. How is the score calculated, and why is it always between 0 and 1?
2. Why is it shown as "High (0.82)" and not "82%"?
3. Why is the label decided on the rounded score?
4. Can a finding get High confidence without any evidence? Is that a problem?
5. What happens to the score when retrieval returns the wrong note?

- Commit `4ef3ef2` - "feat: add evidence confidence score with tests".

---

## Phase 10 - Facts, prompt and local LLM (Ollama + Qwen)

**Goal:** turn the computed facts into a short explanation with a local LLM
that only WORDS the findings and never calculates them.

**Built**
- `src/pipeline.py` (first part; the rest comes in Phase 12):
  - `build_facts(...)` turns one day's results into a FACTS dict of
    display strings ("8.97M", "27.1%", "19.5").
  - `format_amount` and `format_percent` do the formatting.
- `src/narrative.py`:
  - `PROMPT_VERSION`, `SYSTEM_PROMPT`, `evidence_instruction` and
    `build_messages` build the prompt.
  - `check_ollama` asks `GET /api/tags` whether the server runs and the model
    is installed; otherwise it says "Model X not found. Run: ollama pull X".
  - `generate_text` makes one call to `POST /api/chat` with `stream: false`,
    `think: false`, `temperature` and `num_predict`.
  - `strip_thinking` removes Qwen3 `<think>` blocks.
  - `LLMError` covers a bad status, a malformed, empty or cut-off reply.
- `src/config.py`: new `LLM_MAX_TOKENS` (default 400). It is not in the spec;
  it was added after the timeouts below, with approval.
- Tests:
  - `tests/test_narrative.py` (7 tests, LLM mocked with fake
    `requests.get` / `post`);
  - `tests/test_pipeline.py` (3 tests);
  - one new invalid-value case in `tests/test_config.py`.

**Key decisions**
- Every fact is a ready-to-copy string. Main values have no sign; a separate
  `direction` field says decline or increase. Contributors keep their own
  sign, because a category can move against the total.
- The Ollama API docs were checked rather than guessed. They confirmed the
  top-level `think` boolean, `message.content` and `models[].name`, and that
  an untagged name means `:latest`.
- `strip_thinking` also handles a reply that has only a closing `</think>`;
  that is exactly the format the thinking model produced.
- Models are never downloaded by the app.
- A reply with `done_reason: "length"` (cut off at the cap) is refused.
- The prompt is versioned. v1 -> v3 changed only after real outputs broke a
  rule, and each reason is written next to `PROMPT_VERSION`.

**Environment** (Intel MacBook Air, 8 GB RAM, no usable GPU)
- `brew install ollama` failed: Homebrew builds from source on Intel and
  Xcode 14.3.1 is too old. Installed the Ollama macOS app (0.40.19) instead.
- `.env` (not committed): `OLLAMA_MODEL=qwen3:4b-instruct`,
  `OLLAMA_TIMEOUT_SECONDS=180`, `LLM_MAX_TOKENS=400`. The default in
  `config.py` stays `qwen3:8b`, as in the spec. `.env.example` now warns
  about the plain `qwen3:4b` tag.

**Verified** (output of `pytest`, `python -m src.narrative` and a timing
script outside the repo)
- `pytest`: 61 passed.
- Timeouts diagnosed with Ollama's timing fields:
  - `qwen3:4b` lists capability "thinking", default true. With
    `think: false` it still wrote 1,021 reasoning tokens for "Say hello in
    one sentence." (191 s; the reasoning came back inside `content`, closed
    by `</think>`). The real prompt got no answer within 900 s.
  - `qwen3:4b-instruct`: "say hello" took 5 tokens in 0.5 s. The real demo
    prompt took 70.9 s: 814 prompt tokens read in 39.8 s and 154 answer
    tokens written in 31.0 s.
- Prompt versions on two real days: the demo day (2025-09-07, 3 notes) and
  A-003 (2024-04-28, no note):

  | Version | Demo day | No-note day | Problem seen |
  |---|---|---|---|
  | v1 | 91 s | 83 s | "due to" overstated N-120; no "unknown"; stray "[evidence: []]" |
  | v2 | 71 s | 37 s | added "The cause is unknown..." after citing 3 notes |
  | v3 | 140 s | 63 s | none of the above; still "Ninety percent" and "due to" |

- v3 outputs:
  - Demo: numbers copied exactly (27.1%, 8.97M, 12.31M, 17.0, 55%, 54%),
    the 3 retrieved notes cited, 4 sentences, no unknown sentence.
  - No-note day: numbers correct, no citation, ends with "The cause is
    unknown: it is not supported by the available business evidence."
- Same prompt, temperature 0: v1 wrote "logistics partner shipment backlog"
  in one run and "logistics partner backlog" in the next. Local CPU
  inference is not perfectly repeatable.

**Remaining limitations (prompt tuning stopped on purpose)**
- The model writes numbers in words at the start of a sentence
  ("Ninety percent"). A digit-based number check (Phase 11) cannot see them.
- Causal overstatement ("due to") persists in places. Number and citation
  checks cannot judge how strongly a cause is worded.
- Latency is 37-140 s per narrative on this CPU. Re-loading the model after
  Ollama's idle unload adds time. The dashboard needs a spinner, and the
  fallback covers timeouts.
- Tuning stopped at v3: every try costs minutes, and more tuning on the same
  two days would fit the prompt to them.

**Interview questions**
1. Why does the LLM get pre-formatted strings instead of raw numbers?
2. Why did the first calls time out, and how did you find out?
3. Why is the "cause unknown" decision made in code and not in the prompt?
4. Why version the prompt?
5. What can the number and citation checks NOT catch?

- Commit `0051fbc` - "feat: add facts builder, versioned prompt and Ollama
  client". The log entries for Phases 7-10 were not in the phase commits
  (`docs/phase_log.md` was never staged after `623a0f3`). They are committed
  together with Phase 11.

---

## Phase 11 - Fact checks and deterministic fallback

**Goal:** never show an unverified LLM answer. Check every number and
citation automatically; if anything fails, show a deterministic template
built from the same facts, and record why.

**Built** (in `src/narrative.py`)
- `extract_numbers(text)` removes dates (`2025-09-07`) and note ids
  (`N-119`), then parses every number. Units are normalised: "8.97M",
  "8.97 million" and "8,970,000" are all 8,970,000, and "27.1%" is 27.1.
  Signs are ignored, because the facts carry direction separately.
- `verify_numbers(text, facts, tolerance)` returns the numbers in the text
  that match no number anywhere in FACTS (note texts included) within
  `NUMBER_TOLERANCE` (relative 0.5%).
- `verify_citations(text, facts)` returns a list of problems. The spec rules:
  - a cited id that was not retrieved;
  - evidence exists but no note is cited;
  - no evidence, and no "unknown" / "not supported" / "insufficient".

  Two rules were added from the Phase 10 failures:
  - "cause is unknown" although evidence was retrieved (prompt v2);
  - square brackets used for something other than a citation (v1).
- `template_narrative(facts)` builds a deterministic text from FACTS only;
  every number is copied, so it passes both checks by construction.
- `generate_narrative(facts, settings)` returns a `NarrativeResult` (text,
  mode, fallback_reason, latency_ms, model, rejected_text). It falls back
  when:
  - the LLM is disabled;
  - Ollama is not reachable, does not answer, or the model is missing;
  - the call has a connection error or times out;
  - there is an `LLMError` (bad status, malformed, empty or cut-off reply);
  - the number check fails;
  - the citation check fails.

  Only these specific exceptions are caught.
- `tests/conftest.py`: a `demo_facts` fixture (a FACTS dict as
  `build_facts` produces it).
- `tests/test_narrative.py`: 12 new tests. Spec tests 14-17, 7
  parametrized fallback reasons, and an accepted LLM answer.

**Key decisions**
- Numbers are compared as values with a relative tolerance, so different
  spellings of the same amount pass ("27.1 %", "8,970,000"). The tolerance
  also accepts light rounding: "9M" is within 0.5% of "8.97M". That is the
  spec's NUMBER_TOLERANCE; documented in the docstring.
- The facts themselves are scanned with the same `extract_numbers`, so the
  date and note-id rules apply identically to both sides.
- A rejected LLM answer is kept in `rejected_text` for inspection; the UI
  still shows the template.
- The confidence explanation keeps the signed z ("z = -17.0") while
  `z_score` is unsigned. This is harmless, because the comparison ignores
  signs, so it was left unchanged.

**Verified** (output of `pytest` and `python -m src.narrative`)
- `pytest tests/test_narrative.py -v`: 19 passed. `pytest`: 73 passed.
- Checks on texts seen in Phase 10:
  - v2 demo text ("unknown" after 3 citations): rejected, "says the cause
    is unknown although evidence was retrieved".
  - v1 no-note text: rejected with 2 problems (the stray "[evidence: []]",
    and no "unknown" / "not supported").
  - "Revenue declined by 30.0%": rejected, unsupported number `30.0%`.
- Template on both days passes both checks. Demo: "Revenue decreased by
  27.1% (8.97M vs expected 12.31M) ... Relevant evidence: Supply problem
  [N-121]; Logistics partner issues [N-119]; Lower footfall [N-120]."
- Live `generate_narrative` (qwen3:4b-instruct, timeout 180 s):
  - Demo day: Ollama did not answer within 180 s, so the run used the
    deterministic fallback with reason "Ollama did not answer within 180 s
    (OLLAMA_TIMEOUT_SECONDS)". The fallback path worked on a real failure.
  - No-note day: Local LLM accepted after 100 s. Numbers verified, and the
    text ends with "The cause is unknown: it is not supported by the
    available business evidence."

**Limitations**
- Numbers written in words are invisible to the number check. The accepted
  no-note text says "Ninety percent" (correct here), but an invented
  "eighty percent" would pass too.
- The checks cannot judge causal strength ("due to" vs "a note reports").
- Latency on this CPU varied from 37 s to more than 180 s for the same
  prompt. Likely causes are the model reload after Ollama's 5-minute idle
  unload, and thermal throttling. Options for Phase 12/14: a longer
  `keep_alive`, or compact JSON (fewer prompt tokens). Nothing changed yet.
- When a call times out, no latency is recorded (`latency_ms` is None).

**Interview questions**
1. How does `extract_numbers` avoid treating dates and note ids as numbers?
2. Why compare numbers with a tolerance? What does the tolerance let through?
3. Why must the template pass its own checks, and how is that guaranteed?
4. Name the fallback reasons. Why catch only specific exceptions?
5. What can these checks still NOT catch?

- Commit `d375159` - "feat: add fact checks and deterministic fallback
  narrative".

---

## Phase 12 - Pipeline and Streamlit dashboard

**Goal:** one call that runs every step for a day, and a dashboard that shows
the result without crashing on the expected problems.

**Built**
- `src/pipeline.py`:
  - `analyze_date(df, notes, date, level, settings, *, detections=None,
    use_llm=True)` runs, for one day of one series:
    detection -> company decomposition -> query -> retrieval -> confidence
    -> FACTS -> narrative.
  - It returns an `AnalysisResult` holding every intermediate result, plus
    `generation_mode` and `fallback_reason`.
  - `use_llm=False` returns the template without any HTTP call; the
    fallback reason is "Local LLM not requested for this view."
  - `analyze_period(...)` runs it for every flagged day in a range.
  - The query is decided in code:
    - the analysed segment's own category first;
    - then the top contributors;
    - or the segments flagged that day when the decomposition is skipped.
- `app.py` (UI only; every number comes from `src/`):
  - Sidebar: KPI, level (12 series), period, a dropdown of flagged days with
    severity, and the LLM status.
  - KPI metrics; actual vs expected with anomaly markers (colour AND shape);
    relative deviation with the +/-5% lines; contribution bars per
    dimension; the region x product table; evidence cards; a similarity
    chart; the query; the story with mode, reason and confidence; an
    Evaluation tab.
  - Cached: data and validation, detection on all 12 series, the note index,
    and each analysed day (`st.cache_resource` / `st.cache_data`).
- `src/narrative.py`:
  - The template was rewritten for business readers.
  - The prompt is now v4.
- `tests/conftest.py`: `pipeline_df` (70 days, 2% sine wiggle, West -50% on
  2024-03-10).
- `tests/test_pipeline.py`: 5 new tests, including spec tests 19 (Ollama
  unreachable -> fallback) and 20 (invented number -> fallback).

**Key decisions**
- The template story appears instantly. The LLM runs only on a button click,
  because it takes 1-3 minutes on this CPU and Streamlit re-runs the script
  on every interaction. The LLM answer is checked before it is shown, and a
  rejected answer is shown in an expander.
- Evidence confidence keeps the spec formula (the company decomposition's
  top contributor), also for segment levels. Phase 9 finding 3 stays a
  documented limitation.
- Template rework, after reviewing the dashboard (2024-11-09). The old
  template read like a log line, showed "z-score 6.1" to managers, and
  labelled a wrong keyword match "Relevant evidence: Packaging update".
  The new template:
  - order: what happened -> how unusual -> where -> what the notes say;
  - "expected from the last four Saturdays";
  - severity in words;
  - a share above 100% explained ("more than the whole change, because
    other categories moved the other way");
  - segment views say "Across the company that day";
  - notes are quoted in full with "matched by keywords, not confirmed as
    the cause".
  - Every number still comes from FACTS (both checks pass; tested).
- Prompt v4: rule 8 says to describe severity in words and not mention the
  z-score; the rule-3 example "19.5" was replaced by "55%".
- Prompt tuning stopped at v4. The model follows "no z-score" and
  "digits, not words" only partly. Making them hard rules would need code,
  e.g. not sending the z-score, which the spec requires in FACTS.

**Verified** (output of `pytest`, `python -m src.pipeline`,
`python -m src.narrative` and the dashboard)
- `pytest`: 78 passed.
- `python -m src.pipeline`: 16 flagged company-total days in 2025.
  - Correct note and High confidence for A-017 (N-098) and A-019 (N-108).
  - A-015 now finds N-086 first. In Phase 8 it ranked 2nd, because the
    query was built from the first flagged series of any level.
  - Demo days: the 3 true notes, Medium confidence (0.65-0.67).
  - Wrong evidence still raises confidence: A-014 (N-082, High 0.76) and
    A-016 (N-093, High 0.77-0.78).
  - A-024: true note N-127 missed.
  - Segment check: `channel=Retail` on 2025-09-07 gives the query
    "...disruption Retail West Product B" and all 3 demo notes.
- Prompt v4 on real days (qwen3:4b-instruct, both accepted by the checks):
  - Demo day, 100 s: "a critical anomaly flagged under the z-score rule"
    with no z number; 3 notes cited.
  - No-note day, 48 s: still "flagged at a z-score of 5.3" and
    "Ninety percent". Ends with the unknown sentence.
- Dashboard, checked by eye:
  - 2025-10-08 (A-024): metrics, charts, East 84% contribution, and
    "No relevant evidence found". The LLM narrative was accepted after
    128 s: "numbers and citations verified".
  - region=North, 2024-08-15: North flagged as a side effect of A-007
    (Product B +30%); the decomposition says Product B explains 77%. The
    true note N-043 was not retrieved: "North" leads the query and dilutes
    it.
  - 2024-11-09 (A-010): the template showed the wrong note N-062 (Product B
    packaging) instead of N-061 (payment gateway), with confidence High
    0.85. This triggered the template rework.
  - Period 2024-01-01 -> 2024-02-15: yellow warning "No day in this period
    can be evaluated: the first 49 days...", no crash.
  - Ollama quit: the sidebar says "Local LLM unavailable - using
    deterministic fallback. Ollama is not reachable...", the button is
    disabled, and the rest of the page works.

**Limitations**
- Retrieval misses are visible in the UI: A-010, A-016 and A-024 at company
  level, and N-043 at segment level. They come from query dilution and the
  lack of stemming ("declined" vs "decline"). They are the target of the
  Phase 14 query experiment.
- The LLM style rules are partly ignored ("z-score of 5.3", "Ninety
  percent"); the number check cannot see numbers written in words.
- Streamlit reports usage statistics by default. It was opted out locally
  in `~/.streamlit/config.toml` (not part of the repo).

**Interview questions**
1. What does `analyze_date` return, and why keep every intermediate result?
2. Why does the dashboard show the template first and the LLM on a button?
3. Which failure cases must the app survive, and how does it handle each?
4. Why was the template rewritten, and why "not confirmed as the cause"?
5. Prompt rules vs code checks: which constraints are hard, which are soft?

- Commit `7ea9c84` - "feat: add analysis pipeline and Streamlit dashboard".
  GitHub Actions: success (38 s).

---

## Phase 13 - Test suite review and CI

**Goal:** confirm that every test the spec requires exists and tests real
logic, close the remaining gaps, and keep CI green.

**Spec Section 21 -> where each required test lives**

| # | Required | Test |
|---|---|---|
| 1 | duplicates and invalid categories reported | `test_preprocessing::test_duplicates_and_invalid_categories_are_reported` |
| 2 | missing date x segment filled | `test_preprocessing::test_missing_combinations_are_filled_so_series_are_continuous` |
| 3 | injected drop: correct date and direction | `test_anomaly::test_known_drop_is_detected_with_correct_date_and_direction` |
| 4 | baseline = median of the right lags, NaN early | `test_anomaly::test_seasonal_baseline_is_median_of_same_weekday_lags` |
| 5 | z-score uses only past data | `test_anomaly::test_zscore_uses_only_past_data` |
| 6 | small change not flagged even if z is large | `test_anomaly::test_small_change_is_not_flagged_even_if_z_is_large` |
| 7 | severity follows the thresholds | `test_anomaly::test_severity_follows_configured_thresholds` |
| 8 | contributions sum to 100% per dimension | `test_decomposition::test_contributions_sum_to_100_within_each_dimension` |
| 9 | planted West drop -> West on top | `test_decomposition::test_planted_west_drop_makes_west_the_top_region` |
| 10 | contribution, not % change, decides the rank | `test_decomposition::test_ranking_uses_contribution_not_percentage_change` |
| 11 | relevant note ranks first | `test_retrieval::test_relevant_note_ranks_first` |
| 12 | date window; weak matches dropped | `test_retrieval::test_notes_outside_date_window_are_excluded`, `test_no_evidence_cases` |
| 13 | score in [0, 1], labels, evidence 0 | `test_confidence` (formula, caps, labels, no evidence) |
| 14 | `extract_numbers` ignores dates/ids, parses units | `test_narrative::test_extract_numbers_ignores_dates_and_note_ids` |
| 15 | `verify_numbers` catches an invented number | `test_narrative::test_verify_numbers_catches_an_invented_number` |
| 16 | `verify_citations`: fake id, missing "unknown" | `test_narrative::test_verify_citations_problems` |
| 17 | template passes its own number check | `test_narrative::test_template_passes_its_own_checks` |
| 18 | `<think>` blocks stripped | `test_narrative::test_think_blocks_are_stripped` |
| 19 | pipeline falls back: Ollama unreachable | `test_pipeline::test_pipeline_falls_back_when_ollama_is_unreachable` |
| 20 | pipeline falls back: invented number | `test_pipeline::test_pipeline_falls_back_on_an_invented_number` |

All 20 exist and assert actual values on small hand-made data. The LLM is
mocked everywhere. The other tests cover:
- config validation;
- the echo problem and the naive rule;
- the cross-check;
- tokenizer edge cases;
- every fallback reason;
- the pipeline itself.

**Gap found and closed: the dashboard had no automated test.** Its "never
crash" behaviour (spec Section 18) was checked only by hand in Phase 12.
- `tests/test_app.py` (5 tests) uses Streamlit's built-in headless runner
  `streamlit.testing.v1.AppTest`, so no new library is needed.
- As in every other test file:
  - the CSV loaders are replaced by the in-memory fixtures;
  - settings are the defaults (never the local `.env`);
  - every HTTP call raises `ConnectionError` (Ollama down).
- What it covers:
  - Happy path without Ollama: full page; "Local LLM unavailable"; the
    button is disabled; the template story starts "Revenue on 2024-03-10
    (Sunday)"; mode "Deterministic fallback".
  - Missing dataset: an error plus the `python generate_data.py` hint.
  - Invalid data ("Atlantis"): "failed validation" plus the report.
  - A warm-up period: the "first 49 days" warning.
  - A period without anomalies: the "No anomalies under the configured
    rule" info.
- Streamlit caches live for the whole process, so the fixture clears them
  before and after each test.

**Verified**
- `pytest tests/test_app.py -v`: 5 passed (8.4 s). `pytest`: 83 passed
  (8.1 s).
- CI: green for every pushed phase so far, the last one in 38 s.

**Not covered by automated tests (on purpose)**
- `generate_data.py` checks itself on every run (`validate_generated_data`,
  `validate_notes`) and was verified with MD5 hashes.
- A real Ollama call: tests must run without Ollama (spec). It was verified
  by hand in Phases 10-12.

**Interview questions**
1. How do you test code that calls an LLM?
2. How do you test a Streamlit app without a browser?
3. Why do tests use small hand-made data instead of the real CSV?
4. Which spec test would catch data leakage in the z-score, and how?
5. What does CI run, and why does it need no secrets and no Ollama?

- Commit `d59e0c5` - "test: add headless dashboard tests and spec test
  mapping". This commit also carried the Phase 7-13 log entries.

---

## Phase 14 - Evaluation against the answer key

**Goal:** replace "it looks right" with measured numbers (spec Section 22),
and test the three improvement ideas recorded in Phases 5, 6 and 8.

**Built**
- `src/evaluation.py`:
  - detection: `evaluate_detection`, plus `naive_flags` on the same 12
    series;
  - root cause: `evaluate_root_cause`;
  - retrieval: `evaluate_retrieval`, with a `query_mode` switch;
  - narrative: `evaluate_narratives` and `style_flags`;
  - helpers `prf`, `rank_metrics` and the `summarize_*` functions.
- `run_evaluation.py` writes `reports/evaluation_results.md` and
  `reports/eval_*.csv`. Three ways to run it:
  - plain: no LLM, about 10 s;
  - `--with-llm`: one narrative per detected day and series, 17.5 min on
    this CPU;
  - `--reuse-llm`: re-scores the saved narratives without calling the LLM.
- Opt-in experiment options; the defaults are unchanged (the spec methods):
  - `detect_anomalies(..., zscore_on="relative_deviation")`;
  - `decompose(..., exclude_dates=...)` and `cross_dimension(...,
    exclude_dates=...)`.
- Tests: `tests/test_evaluation.py` (4: `prf`, `rank_metrics`, day
  counting by the spec rule on hand-made flags, `style_flags`), plus one
  test each in `test_anomaly.py` and `test_decomposition.py` for the
  experiment options.

**Definitions** (written in the report too)
- Evaluated days: the 682 days with a z-score (from day 49), the same set
  for every method.
- Truth: every day inside an injected anomaly.
- TP / FN: an injected day flagged on the company total or on the injected
  segment's own series (spec 22.1) / not flagged there.
- FP: a non-injected day flagged on ANY of the 12 series, i.e. every alert a
  user would see.
- Root cause and retrieval use each anomaly's first detected day, at the
  series where it was detected.

**Verified - results** (`python run_evaluation.py --with-llm`, re-scored
with `--reuse-llm` after the metric fix below; 89 tests pass)

| Detection | Precision | Recall (days) | F1 | TP | FP | FN | Anomalies found |
|---|---|---|---|---|---|---|---|
| Robust z-score (spec) | 50.0% | 77.8% | 60.9% | 42 | 42 | 12 | 25 / 27 |
| Naive rule (>10% vs last week) | 37.8% | 77.8% | 50.9% | 42 | 69 | 12 | 25 / 27 |
| Exp. 1: z on relative deviation | 56.0% | 77.8% | 65.1% | 42 | 33 | 12 | 25 / 27 |

- Anomalies found by size (robust): 10% 4/6, 20% 7/7, 30% 7/7, 50% 7/7.
  The naive rule found 5/6 at 10%, but 6/7 at 30%.
- Missed: A-018 and A-020 (+/-10% in one region), as in Phase 5.
- False positives on a weekend: robust 25/42 (59.5%); exp. 1 15/33 (45.5%).
- Root cause (spec baseline): 18 single-segment anomalies found; 15
  decomposed, 3 skipped (< 2%).
  - Top-1 15/15 decomposed (83.3% of found); top-3 15/15.
  - Pairs: 2/4 in the cross-check (2 skipped).
  - The Phase 6 top-1 error (A-018) does not appear: A-018 is not detected,
    so it is never decomposed.
- Retrieval (spec query): Hit@1 11/16 (68.8%), Hit@3 11/16, Precision@3
  22.9% (maximum 33.3%).
  - Correct "no evidence": 4/6.
  - Demo notes in the top 3: 3/3.
  - Misses: A-005, A-009, A-010, A-024 (nothing retrieved); A-016 (N-093
    instead of N-092).
- Narrative (qwen3:4b-instruct, prompt v4, timeout 180 s, 23 calls):
  - 23/23 answered; 23/23 passed the number check and the citation check.
  - 0% fallback; mean latency 45 s, max 91 s.
  - Style: a z-score VALUE in 13/23 (prompt rule 8 ignored); a percentage
    in words in 2/23.

**Experiments - measured on the same data they were designed from**
1. z-score on the relative deviation (Phase 5 weekend hypothesis):
   - false positives 42 -> 33, precision 50.0% -> 56.0%, F1 60.9% -> 65.1%,
     same recall;
   - weekend share of false positives 59.5% -> 45.5%.

   The hypothesis is supported. **Not adopted as the default:** it was
   tuned and measured on the same 27 anomalies. Next step if time allows:
   confirm on a fresh synthetic dataset with a different seed (a holdout).
2. Mean baseline without flagged reference days (A-018 contamination): no
   measurable change, identical numbers. The contaminated case is not
   detected, so it never reaches the decomposition. Inconclusive; not
   adopted.
3. Query from the segments detection flagged (Phase 8 dilution): **worse**.
   Hit@1 11/16 -> 8/16, demo notes 3/3 -> 1/3.
   - It helps when a single segment is flagged: A-005, query "Partner",
     found N-032.
   - Big anomalies flag up to 8 segments as side effects. A-017's query
     became "Product B Partner Retail North West Online East South" and the
     note was lost.
   - Rejected; the spec query stays.

**Fix during the phase**
- The first style metric counted any "z-score" (22/23). Reading the texts
  showed 9 of those were only the rule NAME, which comes from the FACTS
  field `anomaly_status`. The metric now counts a z VALUE ("a z-score of
  5.4", "z = -17.0"): 13/23.
- `--reuse-llm` was added so the corrected metric could be applied to the
  same 23 texts without a new 17-minute run.

**Interview questions**
1. How is precision defined here, and why is it only 50%?
2. What does the robust method add over the naive rule?
3. Why are recall per day (78%) and anomalies found (93%) different?
4. Which experiment worked, which did not, and why not adopt the one that
   worked?
5. All 23 LLM answers passed the checks - so is the LLM reliable?

- Commit `12c73bf` - "feat: add evaluation harness and measured results".

---

## Phase 15 - README and interview notes

**Goal:** a README that a recruiter or engineer can read in two minutes, and
interview notes that explain every part of the project (spec Sections 24 and
26) - with only measured numbers.

**Built**
- `README.md` - rewritten from the Phase 1 stub, following spec Section 24:
  overview, features, Mermaid architecture, tech stack, installation (incl.
  Ollama and the CPU model advice), running, example output (real LLM
  narrative and template from the evaluation run), evaluation tables, project
  structure, design decisions, limitations, future improvements, data
  disclaimer. A CI badge and three dashboard screenshots
  (`docs/images/dashboard_*.png`).
- `docs/interview_notes.md` - spec Section 26: a 60-90 second spoken overview,
  the architecture, and short answers on anomaly detection, root cause,
  TF-IDF / RAG, the LLM, the confidence score, software engineering and
  limitations.

**Key decisions**
- Every number is copied from `reports/evaluation_results.md` or this log; the
  README links to the full report instead of repeating every table.
- Experiments are reported with their decision (adopted / inconclusive /
  rejected), including the one that made things worse.
- Limitations are stated with their measured size (e.g. precision 50%, 25 of 42
  false positives on weekends, 5 of 16 notes missed).

**Interview questions**
1. Walk me through the project in 90 seconds.
2. What is in your README's "limitations", and why put them there?
3. Which number are you most proud of, and which one would you improve first?

- Commit: "docs: write README and interview notes with measured results" (hash
  recorded at the start of Phase 16).
