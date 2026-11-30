"""Measure the KPI Storytelling Engine against the injected answer key.

Writes reports/evaluation_results.md (tables) and one CSV per measurement.
Every number in the report comes from this run - nothing is typed in by hand.

Usage:
    python run_evaluation.py              # detection, root cause, retrieval (~1 min)
    python run_evaluation.py --with-llm   # + one LLM narrative per detected anomaly
                                          #   (needs Ollama; ~1-2 min per call on CPU)
    python run_evaluation.py --reuse-llm  # rebuild the report from the narratives
                                          #   saved by the last --with-llm run
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from datetime import datetime

import pandas as pd

from src.anomaly_detection import detect_all_levels
from src.config import PROJECT_ROOT, REPORTS_DIR, get_settings
from src.evaluation import (
    DetectionEvaluation,
    evaluate_detection,
    evaluate_narratives,
    evaluate_retrieval,
    evaluate_root_cause,
    load_evaluation_data,
    naive_flags,
    summarize_narratives,
    summarize_retrieval,
    summarize_root_cause,
    style_flags,
)
from src.narrative import MODE_LLM, PROMPT_VERSION, check_ollama

REPORT_PATH = REPORTS_DIR / "evaluation_results.md"
NARRATIVES_PATH = REPORTS_DIR / "eval_narratives.csv"


def pct(value: float, decimals: int = 1) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) \
        else f"{value:.{decimals}%}"


def ratio(part: int, whole: int) -> str:
    return f"{part} / {whole} ({pct(part / whole) if whole else 'n/a'})"


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def anomaly_recall(evaluation: DetectionEvaluation, column: str) -> dict[str, tuple[int, int]]:
    grouped = evaluation.per_anomaly.groupby(column)["detected"]
    return {key: (int(group.sum()), len(group)) for key, group in grouped}


def weekend_share(evaluation: DetectionEvaluation) -> str:
    days = evaluation.false_positives["weekday"]
    return ratio(int(days.isin(["Sat", "Sun"]).sum()), len(days))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-llm", action="store_true",
                      help="also generate and check one LLM narrative per detected anomaly")
    mode.add_argument("--reuse-llm", action="store_true",
                      help=f"reuse the narratives in {NARRATIVES_PATH.name} (no LLM calls)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    started = time.perf_counter()

    print("Loading data and running detection on 12 series...")
    data = load_evaluation_data(settings)
    key = data.answer_key

    # 1. Detection: the spec method, the naive rule, and experiment 1.
    print("1/4 Detection (robust z-score, naive rule, experiment: z on relative deviation)")
    robust = evaluate_detection(data.detections, key, data.evaluated_dates,
                                "Robust z-score (this project)")
    naive = evaluate_detection(naive_flags(data.kpi_df, settings), key, data.evaluated_dates,
                               "Naive rule: >10% vs same weekday last week")
    relative = evaluate_detection(
        detect_all_levels(data.kpi_df, settings, zscore_on="relative_deviation"), key,
        data.evaluated_dates, "Experiment 1: z-score on relative deviation")

    # 2. Root cause: spec baseline vs experiment 2 (exclude flagged reference days).
    print("2/4 Root cause (spec baseline, experiment: exclude flagged reference days)")
    flagged_days = set(data.detections.loc[data.detections["is_anomaly"], "date"])
    rc_spec = evaluate_root_cause(data, robust, settings)
    rc_clean = evaluate_root_cause(data, robust, settings, exclude_dates=flagged_days)
    rc_spec_sum, rc_clean_sum = summarize_root_cause(rc_spec), summarize_root_cause(rc_clean)

    # 3. Retrieval: spec query vs experiment 3 (query from flagged segments).
    print("3/4 Retrieval (spec query, experiment: query from flagged segments)")
    rt_spec = evaluate_retrieval(data, robust, settings, "contributors")
    rt_flag = evaluate_retrieval(data, robust, settings, "flagged_segments")
    rt_spec_sum, rt_flag_sum = summarize_retrieval(rt_spec), summarize_retrieval(rt_flag)

    # 4. Narrative (optional).
    narratives, llm_note = None, ""
    if args.reuse_llm:
        if not NARRATIVES_PATH.exists():
            raise SystemExit(f"{NARRATIVES_PATH} not found - run with --with-llm first.")
        narratives = pd.read_csv(NARRATIVES_PATH, parse_dates=["day"], keep_default_na=False,
                                 na_values={"latency_s": [""]})
        # Re-score the saved texts, so metric fixes apply without new LLM calls.
        texts = narratives["llm_text"].astype(str)
        styles = pd.DataFrame([style_flags(text) if ok else
                               {"states_z_value": False, "number_in_words": False}
                               for text, ok in zip(texts, narratives["answered"])])
        narratives = narratives.drop(columns=[c for c in ("mentions_z_score", *styles.columns)
                                              if c in narratives.columns]).join(styles)
        print(f"4/4 Narrative: reusing {len(narratives)} saved narratives "
              f"({NARRATIVES_PATH.name})")
    elif not args.with_llm:
        llm_note = "Not run. Use `python run_evaluation.py --with-llm` (needs Ollama)."
        print("4/4 Narrative: skipped (use --with-llm)")
    elif not settings.llm.enabled:
        llm_note = "Not run: LLM_ENABLED=false."
    else:
        status = check_ollama(settings)
        if not status.ready:
            llm_note = f"Not run: {status.message}"
            print(f"4/4 Narrative: {llm_note}")
        else:
            print(f"4/4 Narrative with {settings.llm.model} (1-2 min per call on CPU)...")
            narratives = evaluate_narratives(data, robust, settings)

    # ------------------------------------------------------------------ CSVs
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    robust.per_anomaly.to_csv(REPORTS_DIR / "eval_detection_by_anomaly.csv", index=False)
    robust.false_positives.to_csv(REPORTS_DIR / "eval_false_positives.csv", index=False)
    rc_spec.to_csv(REPORTS_DIR / "eval_root_cause.csv", index=False)
    rt_spec.to_csv(REPORTS_DIR / "eval_retrieval.csv", index=False)
    if narratives is not None:
        narratives.to_csv(REPORTS_DIR / "eval_narratives.csv", index=False)

    # ---------------------------------------------------------------- Report
    regular = key[~key["is_demo"]]
    lines = [
        "# Evaluation results",
        "",
        f"Generated by `python run_evaluation.py{' --with-llm' if args.with_llm else ''}"
        f"{' --reuse-llm' if args.reuse_llm else ''}` on "
        f"{datetime.now():%Y-%m-%d %H:%M}. Every number below comes from that run.",
        "",
        f"- Data: synthetic, {data.kpi_df['date'].min():%Y-%m-%d} to "
        f"{data.kpi_df['date'].max():%Y-%m-%d}; {len(key)} injected anomalies "
        f"({len(regular)} regular + {int(key['is_demo'].sum())} in the overlapping demo case).",
        f"- Evaluated days: {robust.evaluated_days} (from the first day with a z-score; the "
        "same days for every method).",
        f"- Rule: |z| >= {settings.anomaly.zscore_threshold} and |relative change| >= "
        f"{settings.anomaly.min_relative_change:.0%}, on 12 series (company total + 11 segments).",
        "",
        "## 1. Anomaly detection",
        "",
        "- **Truth:** every day inside an injected anomaly.",
        "- **Detected day:** flagged on the company total or on the injected segment's own "
        "series (spec 22.1). **False positive:** a non-injected day flagged on any of the 12 "
        "series - every alert a user would see.",
        "- **Anomaly found:** at least one of its days detected.",
        "",
        table(["Method", "Precision", "Recall (days)", "F1", "TP", "FP", "FN", "Anomalies found"],
              [[ev.name, pct(ev.metrics["precision"]), pct(ev.metrics["recall"]),
                pct(ev.metrics["f1"]), ev.tp, ev.fp, ev.fn,
                ratio(int(ev.per_anomaly["detected"].sum()), len(ev.per_anomaly))]
               for ev in (robust, naive, relative)]),
        "",
        "**Anomalies found, by size** (each size has 6 regular anomalies; the demo case adds "
        "one 20%, one 30% and one 50% decline)",
        "",
    ]
    sizes = sorted(robust.per_anomaly["size"].unique(), key=lambda s: float(s.rstrip("%")))
    by_size = {ev.name: anomaly_recall(ev, "size") for ev in (robust, naive, relative)}
    lines.append(table(["Size", "Robust z-score", "Naive rule", "Experiment 1"],
                       [[size] + [ratio(*by_size[ev.name][size]) for ev in (robust, naive, relative)]
                        for size in sizes]))
    by_dir = {ev.name: anomaly_recall(ev, "direction") for ev in (robust, naive, relative)}
    lines += ["", "**Anomalies found, by direction**", "",
              table(["Direction", "Robust z-score", "Naive rule", "Experiment 1"],
                    [[direction] + [ratio(*by_dir[ev.name][direction])
                                    for ev in (robust, naive, relative)]
                     for direction in ("decline", "increase")])]
    missed = robust.per_anomaly[~robust.per_anomaly["detected"]]
    lines += ["", "**Missed by the robust z-score:** "
              + (", ".join(f"{row.anomaly_id} ({row.kind}, {row.size} {row.direction})"
                           for row in missed.itertuples()) or "none"),
              "",
              f"**False positives that fall on a weekend:** robust {weekend_share(robust)}; "
              f"experiment 1 {weekend_share(relative)}.",
              "",
              "**First 10 false-positive days (robust z-score)**",
              "",
              table(["Date", "Day", "Flagged series"],
                    [[f"{row.date:%Y-%m-%d}", row.weekday, row.series]
                     for row in robust.false_positives.head(10).itertuples()])]

    lines += [
        "",
        "## 2. Root cause",
        "",
        "Each detected regular (non-demo) anomaly is decomposed on its first detected day. "
        "**Top-1:** the injected category is the top contributor within its own dimension. "
        "**Top-3:** it is among the top 3 contributors across all dimensions. "
        "Region x product anomalies are checked in the top 3 of the cross-check. "
        "When the company total moves less than 2%, the decomposition is skipped "
        "(counted as not correct).",
        "",
        table(["Baseline", "Single-segment found", "Decomposed", "Skipped (<2%)", "Top-1",
               "Top-3", "Pairs in cross-check"],
              [[name, s["single"], s["single_decomposed"], s["single_skipped"],
                f"{s['top1']} / {s['single_decomposed']} decomposed "
                f"({pct(s['top1'] / s['single']) if s['single'] else 'n/a'} of found)",
                f"{s['top3']} / {s['single_decomposed']} decomposed",
                f"{s['pairs_found']} / {s['pairs']} ({s['pairs_skipped']} skipped)"]
               for name, s in (("Mean of 4 reference days (spec)", rc_spec_sum),
                               ("Experiment 2: excluding flagged reference days", rc_clean_sum))]),
    ]
    wrong = rc_spec[(rc_spec["kind"] != "pair") & ~rc_spec["skipped"] & (rc_spec["top1"] == False)]  # noqa: E712
    lines += ["", "**Top-1 wrong (spec baseline):** "
              + (", ".join(f"{row.anomaly_id} (total {row.total_change_pct:+.1f}%)"
                           for row in wrong.itertuples()) or "none")]

    lines += [
        "",
        "## 3. Evidence retrieval",
        "",
        "On the first detected day of each anomaly, at the series where it was detected. "
        "**Hit@k:** the anomaly's note is in the top k. With one relevant note per anomaly, "
        "Precision@3 is at most 33.3%. Anomalies without a note should return "
        "\"no relevant evidence\".",
        "",
        table(["Query", "With note", "Hit@1", "Hit@3", "Precision@3", "Without note",
               "Correct \"no evidence\"", "Demo notes in top 3"],
              [[name, s["with_note"], ratio(s["hit1"], s["with_note"]),
                ratio(s["hit3"], s["with_note"]), pct(s["precision3"]), s["without_note"],
                ratio(s["no_evidence"], s["without_note"]), f"{s['demo_hit3']} / {s['demo']}"]
               for name, s in (("Top contributors (spec)", rt_spec_sum),
                               ("Experiment 3: flagged segments", rt_flag_sum))]),
    ]
    misses = rt_spec[(rt_spec["true_note"] != "") & ~rt_spec["is_demo"] & (rt_spec["hit3"] == False)]  # noqa: E712
    lines += ["", "**Note not in the top 3 (spec query):** "
              + (", ".join(f"{row.anomaly_id} (wanted {row.true_note}, got "
                           f"{row.retrieved or 'nothing'})" for row in misses.itertuples())
                 or "none")]

    lines += ["", "## 4. Narrative (local LLM)", ""]
    if narratives is None:
        lines.append(llm_note)
    else:
        s = summarize_narratives(narratives)
        lines += [
            f"Model `{settings.llm.model}`, prompt `{PROMPT_VERSION}`, timeout "
            f"{settings.llm.timeout_seconds:.0f} s, one narrative per detected (day, series) - "
            "the three demo anomalies share one."
            + (" Narratives reused from the last `--with-llm` run (`eval_narratives.csv`) and "
               "re-scored." if args.reuse_llm else ""),
            "",
            table(["Measure", "Result"], [
                ["LLM calls", s["calls"]],
                ["Answered (no timeout or error)", ratio(s["answered"], s["calls"])],
                ["Passed the number check (of answered)", ratio(s["numbers_ok"], s["answered"])],
                ["Passed the citation check (of answered)",
                 ratio(s["citations_ok"], s["answered"])],
                ["Accepted and shown (both checks passed)", ratio(s["accepted"], s["calls"])],
                ["Fallback rate (template shown)", ratio(s["calls"] - s["accepted"], s["calls"])],
                ["  of which timeouts", s["timeouts"]],
                ["Mean / max latency (answered)",
                 f"{s['mean_latency_s']:.0f} s / {s['max_latency_s']:.0f} s"],
                ["Style: states a z-score value, against prompt rule 8 (of answered)",
                 ratio(s["states_z_value"], s["answered"])],
                ["Style: a percentage written in words (of answered)",
                 ratio(s["number_in_words"], s["answered"])],
            ]),
            "",
            "**Fallback reasons**",
            "",
            table(["Anomaly", "Day", "Series", "Reason"],
                  [[row.anomaly_ids, f"{row.day:%Y-%m-%d}", row.level, row.fallback_reason]
                   for row in narratives[narratives["mode"] != MODE_LLM].itertuples()])
            if (narratives["mode"] != MODE_LLM).any() else "None - every answer was accepted.",
        ]

    lines += [
        "",
        "## 5. Limitations of this evaluation",
        "",
        "- **Synthetic data and template notes.** The anomalies are clean multiplicative "
        "shocks and the notes follow templates; real data has unlabelled holidays, outliers "
        "and messier text, so real-world precision and retrieval would be lower.",
        "- **Small sample.** 27 anomalies: one anomaly more or less moves recall by about 4 "
        "points, so differences of a few points are not meaningful.",
        "- **Anomalies are about 28 days apart,** so a reference day 28 days back often falls "
        "inside the previous anomaly - that is what experiment 2 targets.",
        "- **Root cause and retrieval use the first detected day only;** later days of a "
        "multi-day anomaly could score differently.",
        "- **The experiments were measured on the same 27 anomalies they were designed from.** "
        "An improvement here is a hypothesis to confirm on new data, not proof.",
        "- **LLM timing** is from one CPU-only laptop and varies with model loading and heat.",
        "",
        f"_Run time: {time.perf_counter() - started:.0f} s. Raw tables: "
        "`reports/eval_*.csv`._",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {REPORT_PATH.relative_to(PROJECT_ROOT)} and reports/eval_*.csv "
          f"in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
