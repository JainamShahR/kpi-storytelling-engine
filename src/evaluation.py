"""Evaluation: measure the system against the injected answer key (spec Section 22).

WHAT
    Four measurements, each also run on a comparison or an experiment:

    1. Detection  - precision / recall / F1 on DAYS, recall per ANOMALY by
       size and direction, false-alarm examples. Compared with the naive rule
       (>10% vs same weekday last week). Experiment 1: z-score on the
       relative deviation instead of the absolute one.
    2. Root cause - top-1 / top-3 accuracy, and pairs in the region x product
       cross-check. Experiment 2: mean baseline WITHOUT flagged reference days.
    3. Retrieval  - Hit@1, Hit@3, Precision@3, and "no evidence" for anomalies
       without a note. Experiment 3: query from the segments detection flagged
       instead of the top contributors of every dimension.
    4. Narrative  - (optional, needs Ollama) share of LLM answers passing the
       number and citation checks, fallback rate, latency, style rules.

WHY
    "The dashboard looks right" is not evidence. The synthetic data has an
    answer key, so every claim about quality can be a measured number - and
    the naive rule shows what the robust method actually adds.

HOW - definitions (also printed in the report)
    Evaluated days : days with a z-score (from day 49), identical for every
                     method so the comparison is fair.
    Truth          : every day inside an injected anomaly's date range.
    Detected day   : an injected day flagged on the company total OR on the
                     injected segment's own series (spec 22.1).
    TP / FN        : injected days detected / not detected.
    FP             : non-injected evaluated days flagged on ANY monitored
                     series - every alert a user would see.
    Anomaly found  : at least one of its days detected.

    The answer key and the note -> anomaly link are read ONLY here.

LIMITATIONS
    - Synthetic data and template notes: real data has unlabelled events, so
      real precision would be lower.
    - 27 anomalies: one anomaly more or less moves recall by ~4 points.
    - Root cause and retrieval are measured on the FIRST detected day only.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass

import pandas as pd

from src.anomaly_detection import DETECTION_LEVELS, detect_all_levels, level_name, naive_detector
from src.config import BUSINESS_NOTES_PATH, INJECTED_ANOMALIES_PATH, Settings
from src.decomposition import cross_dimension, decompose, top_contributors
from src.narrative import MODE_LLM, generate_narrative, verify_citations, verify_numbers
from src.pipeline import analyze_date
from src.preprocessing import aggregate_kpi, clean_data, load_data
from src.retrieval import NoteIndex, build_index, build_query, load_notes, retrieve

logger = logging.getLogger(__name__)

COMPANY_LEVEL = level_name(None, None)
#: "region=West" -> ("region", "West")
LEVEL_KEYS = {level_name(dimension, category): (dimension, category)
              for dimension, category in DETECTION_LEVELS}
#: Spelled-out percentages such as "Ninety percent" (invisible to the number check).
_NUMBER_IN_WORDS = re.compile(r"\b[a-z]+(?:-[a-z]+)? percent\b", flags=re.IGNORECASE)
#: A z-score VALUE ("a z-score of 5.4", "z = -17.0") - what prompt v4 forbids.
#: The rule's NAME ("flagged under the z-score rule") is fine: it is in FACTS.
_Z_VALUE = re.compile(r"z-score\s+(?:of|is|at|=)?\s*-?\d|\bz\s*=\s*-?\d", flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# Small metric helpers
# ---------------------------------------------------------------------------


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall and F1 (NaN when undefined, never a division error)."""
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    if math.isnan(precision) or math.isnan(recall) or precision + recall == 0:
        f1 = math.nan
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def rank_metrics(retrieved: list[str], true_note: str, k: int = 3) -> dict[str, float]:
    """Rank of the one relevant note, Hit@1, Hit@k and Precision@k.

    With exactly one relevant note per anomaly, Precision@3 is at most 1/3.
    """
    rank = retrieved.index(true_note) + 1 if true_note in retrieved else None
    in_top_k = rank is not None and rank <= k
    return {"rank": rank, "hit1": rank == 1, f"hit{k}": in_top_k,
            f"precision{k}": (1 / k) if in_top_k else 0.0}


def style_flags(text: str) -> dict[str, bool]:
    """Style rules of prompt v4 that the number/citation checks do not enforce."""
    return {"states_z_value": bool(_Z_VALUE.search(text)),
            "number_in_words": bool(_NUMBER_IN_WORDS.search(text))}


def _anomaly_levels(anomaly) -> set[str]:
    """Series on which an injected anomaly counts as detected (spec 22.1)."""
    levels = {COMPANY_LEVEL, level_name(anomaly.dimension, anomaly.category)}
    if anomaly.second_dimension:
        levels.add(level_name(anomaly.second_dimension, anomaly.second_category))
    return levels


def _size(anomaly) -> str:
    return f"{abs(anomaly.pct_change):.0%}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class EvaluationData:
    """Everything the evaluation reads, loaded once."""

    kpi_df: pd.DataFrame
    answer_key: pd.DataFrame
    note_for: dict[str, str]            # anomaly_id -> its note_id (evaluation only)
    index: NoteIndex
    detections: pd.DataFrame            # detect_all_levels, spec method
    evaluated_dates: pd.DatetimeIndex


def load_answer_key(path=INJECTED_ANOMALIES_PATH) -> pd.DataFrame:
    key = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    key[["second_dimension", "second_category"]] = (
        key[["second_dimension", "second_category"]].fillna(""))
    return key


def load_evaluation_data(settings: Settings) -> EvaluationData:
    kpi_df = clean_data(load_data())
    links = pd.read_csv(BUSINESS_NOTES_PATH, usecols=["note_id", "anomaly_id"], dtype=str,
                        keep_default_na=False)
    linked = links[links["anomaly_id"] != ""]
    detections = detect_all_levels(kpi_df, settings)
    company = detections[detections["level"] == COMPANY_LEVEL]
    return EvaluationData(
        kpi_df=kpi_df,
        answer_key=load_answer_key(),
        note_for=dict(zip(linked["anomaly_id"], linked["note_id"])),
        index=build_index(load_notes()),
        detections=detections,
        evaluated_dates=pd.DatetimeIndex(company.loc[company["z_score"].notna(), "date"]),
    )


def naive_flags(kpi_df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The naive rule on the same 12 series, in the `detect_all_levels` shape."""
    frames = []
    for dimension, category in DETECTION_LEVELS:
        series = aggregate_kpi(kpi_df, kpi=settings.kpi, dimension=dimension, category=category)
        flags = naive_detector(series)
        frames.append(pd.DataFrame({"level": level_name(dimension, category),
                                    "date": series.index, "is_anomaly": flags.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 1. Detection
# ---------------------------------------------------------------------------


@dataclass
class DetectionEvaluation:
    name: str
    tp: int
    fp: int
    fn: int
    metrics: dict[str, float]
    per_anomaly: pd.DataFrame        # one row per injected anomaly
    false_positives: pd.DataFrame    # one row per false-alarm day
    evaluated_days: int


def evaluate_detection(flags: pd.DataFrame, answer_key: pd.DataFrame,
                       evaluated_dates: Collection[pd.Timestamp], name: str) -> DetectionEvaluation:
    """Day-level TP/FP/FN and per-anomaly detection for one detector.

    Args:
        flags: Columns level, date, is_anomaly (e.g. `detect_all_levels` output).
        answer_key: The injected anomalies.
        evaluated_dates: Days that count (the same set for every detector).
        name: Label for the report.
    """
    evaluated = set(pd.DatetimeIndex(evaluated_dates))
    flagged = flags[flags["is_anomaly"].astype(bool) & flags["date"].isin(evaluated)]
    levels_on: dict[pd.Timestamp, set[str]] = (
        flagged.groupby("date")["level"].apply(set).to_dict())

    relevant: dict[pd.Timestamp, set[str]] = {}   # injected day -> levels that count
    rows = []
    for anomaly in answer_key.itertuples(index=False):
        levels = _anomaly_levels(anomaly)
        days = [day for day in pd.date_range(anomaly.start_date, anomaly.end_date)
                if day in evaluated]
        for day in days:
            relevant.setdefault(day, set()).update(levels)
        hits = [day for day in days if levels_on.get(day, set()) & levels]
        first_day = min(hits) if hits else None
        first_level = None
        if first_day is not None:
            matched = levels_on[first_day] & levels
            first_level = (COMPANY_LEVEL if COMPANY_LEVEL in matched
                           else sorted(matched - {COMPANY_LEVEL})[0])
        rows.append({
            "anomaly_id": anomaly.anomaly_id, "size": _size(anomaly),
            "direction": anomaly.direction, "is_demo": bool(anomaly.is_demo),
            "kind": "pair" if anomaly.second_dimension else anomaly.dimension,
            "injected_days": len(days), "detected_days": len(hits),
            "detected": bool(hits), "first_day": first_day, "first_level": first_level,
        })

    tp = sum(1 for day, levels in relevant.items() if levels_on.get(day, set()) & levels)
    fn = len(relevant) - tp
    fp_days = sorted(day for day in levels_on if day not in relevant)
    false_positives = pd.DataFrame({
        "date": fp_days,
        "weekday": [f"{day:%a}" for day in fp_days],
        "series": [", ".join(sorted(levels_on[day])) for day in fp_days],
    })
    return DetectionEvaluation(name, tp, len(fp_days), fn, prf(tp, len(fp_days), fn),
                               pd.DataFrame(rows), false_positives, len(evaluated))


# ---------------------------------------------------------------------------
# 2. Root cause
# ---------------------------------------------------------------------------


def evaluate_root_cause(data: EvaluationData, detection: DetectionEvaluation, settings: Settings,
                        exclude_dates: Collection[pd.Timestamp] | None = None) -> pd.DataFrame:
    """Top-1 / top-3 / pair check on the first detected day of each non-demo anomaly."""
    found = detection.per_anomaly.set_index("anomaly_id")
    rows = []
    for anomaly in data.answer_key[~data.answer_key["is_demo"]].itertuples(index=False):
        info = found.loc[anomaly.anomaly_id]
        if not info["detected"]:
            continue
        day = info["first_day"]
        result = decompose(data.kpi_df, day, settings, exclude_dates=exclude_dates)
        row = {"anomaly_id": anomaly.anomaly_id, "kind": info["kind"], "day": day,
               "total_change_pct": result.pct_change, "skipped": result.skipped,
               "top1": None, "top3": None, "pair_in_cross_check": None, "contribution_pct": None}
        if not result.skipped and anomaly.second_dimension:
            cross = cross_dimension(data.kpi_df, day, settings, exclude_dates=exclude_dates)
            pairs = list(zip(cross[anomaly.dimension], cross[anomaly.second_dimension]))
            row["pair_in_cross_check"] = (anomaly.category, anomaly.second_category) in pairs
        elif not result.skipped:
            table = result.by_dimension[anomaly.dimension]
            leaders = [(item["dimension"], item["category"]) for item in top_contributors(result)]
            row["top1"] = table.iloc[0]["category"] == anomaly.category
            row["top3"] = (anomaly.dimension, anomaly.category) in leaders
            row["contribution_pct"] = float(
                table.set_index("category").loc[anomaly.category, "contribution_pct"])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_root_cause(table: pd.DataFrame) -> dict[str, int]:
    single = table[table["kind"] != "pair"]
    pairs = table[table["kind"] == "pair"]
    decomposed = single[~single["skipped"]]
    return {
        "single": len(single), "single_skipped": int(single["skipped"].sum()),
        "single_decomposed": len(decomposed),
        "top1": int(decomposed["top1"].sum()), "top3": int(decomposed["top3"].sum()),
        "pairs": len(pairs), "pairs_skipped": int(pairs["skipped"].sum()),
        "pairs_found": int(pairs.loc[~pairs["skipped"], "pair_in_cross_check"].sum()),
    }


# ---------------------------------------------------------------------------
# 3. Retrieval
# ---------------------------------------------------------------------------


def _flagged_segments(detections: pd.DataFrame, day: pd.Timestamp) -> list[str]:
    rows = detections[(detections["date"] == day) & detections["is_anomaly"]
                      & detections["dimension"].notna()]
    return rows.assign(abs_z=rows["z_score"].abs()).sort_values(
        "abs_z", ascending=False)["category"].tolist()


def evaluate_retrieval(data: EvaluationData, detection: DetectionEvaluation, settings: Settings,
                       query_mode: str = "contributors") -> pd.DataFrame:
    """Retrieval on the first detected day, at the level where it was detected.

    query_mode:
        "contributors"     - the pipeline's query (spec): analysed segment + top
                             contributors of the company decomposition.
        "flagged_segments" - Experiment 3: analysed segment + the segments
                             detection flagged that day (strongest first);
                             top contributors only if none was flagged.
    """
    if query_mode not in ("contributors", "flagged_segments"):
        raise ValueError(f"Unknown query_mode {query_mode!r}.")
    found = detection.per_anomaly.set_index("anomaly_id")
    rows = []
    for anomaly in data.answer_key.itertuples(index=False):
        info = found.loc[anomaly.anomaly_id]
        if not info["detected"]:
            continue
        day, level = info["first_day"], info["first_level"]
        result = analyze_date(data.kpi_df, data.index, day, LEVEL_KEYS[level], settings,
                              detections=data.detections, use_llm=False)
        if query_mode == "contributors":
            query, evidence = result.query, result.evidence
        else:
            categories = [result.category] if result.category else []
            categories += (_flagged_segments(data.detections, day)
                           or [item["category"] for item in result.contributors])
            query = build_query(settings.kpi, result.facts["direction"], categories)
            evidence = retrieve(data.index, query, day, settings)
        retrieved = evidence["note_id"].tolist()
        true_note = data.note_for.get(anomaly.anomaly_id)
        row = {"anomaly_id": anomaly.anomaly_id, "is_demo": bool(anomaly.is_demo),
               "day": day, "level": level, "true_note": true_note or "",
               "retrieved": ", ".join(retrieved), "no_evidence": evidence.empty,
               "best_similarity": float(evidence["similarity"].max()) if retrieved else 0.0,
               "query": query}
        if true_note:
            row.update(rank_metrics(retrieved, true_note))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_retrieval(table: pd.DataFrame) -> dict[str, float]:
    regular = table[~table["is_demo"]]
    with_note = regular[regular["true_note"] != ""]
    without = regular[regular["true_note"] == ""]
    demo = table[table["is_demo"]]
    return {
        "with_note": len(with_note),
        "hit1": int(with_note["hit1"].sum()), "hit3": int(with_note["hit3"].sum()),
        "precision3": float(with_note["precision3"].mean()) if len(with_note) else math.nan,
        "without_note": len(without), "no_evidence": int(without["no_evidence"].sum()),
        "demo": len(demo), "demo_hit3": int(demo["hit3"].sum()) if len(demo) else 0,
    }


# ---------------------------------------------------------------------------
# 4. Narrative (needs Ollama)
# ---------------------------------------------------------------------------


def evaluate_narratives(data: EvaluationData, detection: DetectionEvaluation, settings: Settings,
                        progress: Callable[[str], None] = print) -> pd.DataFrame:
    """One LLM narrative per detected (day, level); record what the checks say.

    The demo anomalies share one day and level, so they share one narrative.
    """
    found = detection.per_anomaly[detection.per_anomaly["detected"]]
    cases = (found.groupby(["first_day", "first_level"])["anomaly_id"]
             .apply(", ".join).reset_index())
    rows = []
    for number, case in enumerate(cases.itertuples(index=False), start=1):
        result = analyze_date(data.kpi_df, data.index, case.first_day,
                              LEVEL_KEYS[case.first_level], settings,
                              detections=data.detections, use_llm=False)
        started = time.perf_counter()
        narrative = generate_narrative(result.facts, settings)
        wall_s = time.perf_counter() - started
        text = narrative.text if narrative.mode == MODE_LLM else narrative.rejected_text
        answered = bool(text)
        numbers_ok = answered and not verify_numbers(text, result.facts,
                                                     settings.llm.number_tolerance)
        citations_ok = answered and not verify_citations(text, result.facts)
        rows.append({
            "anomaly_ids": case.anomaly_id, "day": case.first_day, "level": case.first_level,
            "mode": narrative.mode, "fallback_reason": narrative.fallback_reason,
            "answered": answered,
            "latency_s": (narrative.latency_ms / 1000) if narrative.latency_ms else None,
            "wall_s": wall_s, "numbers_ok": numbers_ok, "citations_ok": citations_ok,
            **(style_flags(text) if answered
               else {"states_z_value": False, "number_in_words": False}),
            "llm_text": text,
        })
        progress(f"  [{number}/{len(cases)}] {case.first_day:%Y-%m-%d} {case.first_level:<18} "
                 f"{narrative.mode} ({wall_s:.0f} s)"
                 + (f" - {narrative.fallback_reason}" if narrative.fallback_reason else ""))
    return pd.DataFrame(rows)


def summarize_narratives(table: pd.DataFrame) -> dict[str, float]:
    answered = table[table["answered"]]
    return {
        "calls": len(table), "answered": len(answered),
        "accepted": int((table["mode"] == MODE_LLM).sum()),
        "timeouts": int(table["fallback_reason"].str.contains("did not answer").sum()),
        "numbers_ok": int(answered["numbers_ok"].sum()),
        "citations_ok": int(answered["citations_ok"].sum()),
        "states_z_value": int(answered["states_z_value"].sum()),
        "number_in_words": int(answered["number_in_words"].sum()),
        "mean_latency_s": float(answered["latency_s"].mean()) if len(answered) else math.nan,
        "max_latency_s": float(answered["latency_s"].max()) if len(answered) else math.nan,
    }
