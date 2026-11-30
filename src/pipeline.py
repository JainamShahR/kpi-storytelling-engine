"""Pipeline: run every analytical step for a day and produce its story.

WHAT
    `analyze_date` runs the whole chain for one day and one series (the
    company total or one segment):

        detection -> decomposition -> query -> retrieval -> confidence
        -> FACTS -> narrative (LLM + checks, or the template)

    and returns every intermediate result in one `AnalysisResult`.
    `analyze_period` does it for every flagged day in a date range.
    `build_facts` turns the results into display strings ("8.97M", "27.1%")
    for the narrative.

    Deterministic layer : everything up to and including FACTS.
    Generative layer    : only the wording of the narrative.

WHY
    The LLM may only WORD the explanation; it must never calculate anything.
    Giving it pre-formatted strings means it can copy numbers instead of
    computing or rounding them, and it makes the automatic number check
    (Phase 11) simple: every number in the text must appear in FACTS.

HOW
    - Money: "8.97M" / "12.50K" / "950.00" (2 decimals, M or K suffix).
    - Main values (actual, expected, absolute change, relative change, z-score)
      are written WITHOUT a sign; the separate `direction` field says
      "decline" or "increase". The model can then write "27.1% below the
      expected 12.31M" by copying, without negating anything.
    - Contributors keep the sign of their own change ("-57.0%"), because a
      category can move against the total.
    - Contribution shares are whole percentages ("54%"), as in the spec.

    Retrieval query (decided in code, from deterministic results only):
      - the analysed segment's own category (if a segment is analysed),
      - then the top contributors of the company decomposition,
      - or, if the decomposition was skipped (company change < 2%), the
        segments flagged by detection on that day, strongest first.

ASSUMPTIONS
    - `df` is the output of `clean_data`.
    - The decomposition always explains the COMPANY change (spec Section 10),
      also when a segment is analysed.

LIMITATIONS
    - Rounding to 2 decimals hides small differences (8.966M and 8.974M are
      both "8.97M"); acceptable for a business summary.
    - Evidence confidence uses the company decomposition's top contributor
      (spec Section 16). For an anomaly in one small segment, the company
      change can be < 2%, the decomposition is skipped and the contribution
      component is 0 (Phase 9 finding 3) - kept as specified and documented.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from src.anomaly_detection import detect_all_levels, detect_anomalies, level_name
from src.confidence import EvidenceConfidence, best_similarity, evidence_confidence
from src.config import Settings
from src.decomposition import Decomposition, cross_dimension, decompose, top_contributors
from src.narrative import (
    MODE_FALLBACK,
    NarrativeResult,
    generate_narrative,
    template_narrative,
)
from src.preprocessing import aggregate_kpi
from src.retrieval import NoteIndex, build_index, build_query, retrieve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Display formatting
# ---------------------------------------------------------------------------


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def format_amount(value: float) -> str:
    """Unsigned money amount: 8_970_000 -> "8.97M", 12_500 -> "12.50K", 950 -> "950.00".

    The thresholds are checked on the ROUNDED value, so 999_999 becomes
    "1.00M" instead of "1000.00K".
    """
    if _is_missing(value):
        return "n/a"
    magnitude = abs(float(value))
    if round(magnitude / 1e6, 2) >= 1:
        return f"{magnitude / 1e6:.2f}M"
    if round(magnitude / 1e3, 2) >= 1:
        return f"{magnitude / 1e3:.2f}K"
    return f"{magnitude:.2f}"


def format_percent(fraction: float, decimals: int = 1, signed: bool = False) -> str:
    """0.2713 -> "27.1%" (unsigned) or "-27.1%" with signed=True."""
    if _is_missing(fraction):
        return "n/a"
    value = fraction * 100 if signed else abs(fraction) * 100
    return f"{value:.{decimals}f}%"


# ---------------------------------------------------------------------------
# FACTS
# ---------------------------------------------------------------------------


def build_facts(
    day: Mapping,
    level: str,
    contributors: Sequence[Mapping],
    decomposition_message: str,
    evidence: pd.DataFrame,
    confidence: EvidenceConfidence | None,
    settings: Settings,
) -> dict:
    """All facts the narrative may use, as display strings.

    Args:
        day: One row of `detect_anomalies` output (date, actual, expected,
            deviation, relative_deviation, z_score, is_anomaly, severity,
            direction).
        level: Name of the analysed series, e.g. "Company total" or "region=West".
        contributors: `top_contributors(...)` result (empty if skipped).
        decomposition_message: Why the decomposition was skipped ("" if not).
        evidence: `retrieve(...)` result (empty = no relevant evidence).
        confidence: `evidence_confidence(...)` result, or None.
        settings: Uses `settings.kpi`.

    Returns:
        A JSON-serialisable dict. Example values: "actual": "8.97M",
        "relative_change": "27.1%", "z_score": "19.5", "direction": "decline".
    """
    flagged = bool(day["is_anomaly"])
    z_score = day["z_score"]
    return {
        "kpi": settings.kpi.capitalize(),
        "level": level,
        "date": f"{pd.Timestamp(day['date']):%Y-%m-%d}",
        "direction": str(day["direction"]),
        "actual": format_amount(day["actual"]),
        "expected": format_amount(day["expected"]),
        "absolute_change": format_amount(day["deviation"]),
        "relative_change": format_percent(day["relative_deviation"]),
        "z_score": "n/a" if _is_missing(z_score) else f"{abs(float(z_score)):.1f}",
        "anomaly_status": (
            "flagged as an anomaly under the configured z-score rule" if flagged
            else "not flagged under the configured z-score rule"
        ),
        "severity": str(day["severity"]),
        "top_contributors": [
            {
                "dimension": str(item["dimension"]),
                "category": str(item["category"]),
                "contribution_pct": f"{float(item['contribution_pct']):.0f}%",
                "pct_change": format_percent(float(item["pct_change"]) / 100, signed=True),
            }
            for item in contributors
        ],
        "decomposition_note": decomposition_message,
        "evidence": [
            {
                "note_id": str(row.note_id),
                "date": f"{pd.Timestamp(row.date):%Y-%m-%d}",
                "topic": str(row.topic),
                "description": str(row.description),
            }
            for row in evidence.itertuples(index=False)
        ],
        "evidence_confidence": (
            f"{confidence.label} ({confidence.score:.2f})" if confidence else "n/a"
        ),
        "confidence_explanation": confidence.explanation if confidence else "",
    }


# ---------------------------------------------------------------------------
# The full analysis (Phase 12)
# ---------------------------------------------------------------------------

#: Level = (dimension, category); (None, None) is the company total.
Level = tuple[str | None, str | None]
COMPANY: Level = (None, None)

#: Fallback reason when the caller chose not to call the LLM (e.g. the
#: dashboard shows the template first and calls the LLM only on request).
LLM_NOT_REQUESTED = "Local LLM not requested for this view."


@dataclass
class AnalysisResult:
    """Everything computed for one day and one series.

    series        - `detect_anomalies` output for the whole history of the level
    day           - the row of `series` for `date`, as a dict
    decomposition - company-total decomposition (`skipped` if change < 2%)
    contributors  - top 3 contributors across dimensions (empty if skipped)
    cross_check   - top region x product segments (empty if skipped)
    query         - the retrieval query that was used
    evidence      - retrieved notes (empty = no relevant evidence found)
    confidence    - Evidence Confidence (None if the day was not evaluated)
    facts         - display strings handed to the narrative
    narrative     - text + mode ("Local LLM" / "Deterministic fallback") + reason
    """

    date: pd.Timestamp
    level: str
    dimension: str | None
    category: str | None
    series: pd.DataFrame
    day: dict
    decomposition: Decomposition
    contributors: list[dict]
    cross_check: pd.DataFrame
    query: str
    evidence: pd.DataFrame
    confidence: EvidenceConfidence | None
    facts: dict
    narrative: NarrativeResult

    @property
    def generation_mode(self) -> str:
        return self.narrative.mode

    @property
    def fallback_reason(self) -> str:
        return self.narrative.fallback_reason


def _as_index(notes: pd.DataFrame | NoteIndex) -> NoteIndex:
    """Accept raw notes or a prebuilt index (the app builds the index once)."""
    return notes if isinstance(notes, NoteIndex) else build_index(notes)


def _flagged_segments(detections: pd.DataFrame, date: pd.Timestamp) -> list[str]:
    """Categories of the segments flagged on `date`, strongest |z| first."""
    rows = detections[(detections["date"] == date) & detections["is_anomaly"]
                      & detections["dimension"].notna()]
    rows = rows.assign(abs_z=rows["z_score"].abs()).sort_values("abs_z", ascending=False)
    return rows["category"].tolist()


def analyze_date(
    df: pd.DataFrame,
    notes: pd.DataFrame | NoteIndex,
    date: str | pd.Timestamp,
    level: Level,
    settings: Settings,
    *,
    detections: pd.DataFrame | None = None,
    use_llm: bool = True,
) -> AnalysisResult:
    """Run every step for one day of one series.

    Args:
        df: Output of `clean_data`.
        notes: Business notes (DataFrame) or a prebuilt `NoteIndex`.
        date: The day to analyse.
        level: (dimension, category), e.g. ("region", "West"); COMPANY for the total.
        settings: Full settings.
        detections: Optional `detect_all_levels` output, reused when the
            decomposition is skipped and the query needs the flagged segments.
        use_llm: False -> the deterministic template only, no HTTP call
            (fallback reason LLM_NOT_REQUESTED).

    Returns:
        An `AnalysisResult`.

    Raises:
        ValueError: the date is not in the data, or has too little history
            for a baseline (from `decompose`).
    """
    date = pd.Timestamp(date)
    dimension, category = level
    name = level_name(dimension, category)
    index = _as_index(notes)

    # 1. Detection for the analysed series.
    series = detect_anomalies(
        aggregate_kpi(df, kpi=settings.kpi, dimension=dimension, category=category), settings)
    rows = series[series["date"] == date]
    if rows.empty:
        raise ValueError(f"{date:%Y-%m-%d} is not in the data.")
    day = rows.iloc[0].to_dict()

    # 2. Root cause of the company change (raises ValueError without history).
    decomposition = decompose(df, date, settings)
    contributors = top_contributors(decomposition)
    cross_check = cross_dimension(df, date, settings)

    # 3. Retrieval query from deterministic results only.
    categories = [category] if category else []
    if contributors:
        categories += [item["category"] for item in contributors]
    else:
        if detections is None:
            detections = detect_all_levels(df, settings)
        categories += _flagged_segments(detections, date)
    direction = day["direction"] or ("decline" if decomposition.absolute_change < 0
                                     else "increase")
    query = build_query(settings.kpi, direction, categories)
    evidence = retrieve(index, query, date, settings)

    # 4. Confidence (only for evaluated days), facts and narrative.
    confidence = None
    if not _is_missing(day["z_score"]):
        confidence = evidence_confidence(day["z_score"], contributors[0] if contributors else None,
                                         best_similarity(evidence), settings)
    facts = build_facts(day, name, contributors, decomposition.message, evidence,
                        confidence, settings)
    if use_llm:
        narrative = generate_narrative(facts, settings)
    else:
        narrative = NarrativeResult(template_narrative(facts), MODE_FALLBACK, LLM_NOT_REQUESTED)

    return AnalysisResult(
        date=date, level=name, dimension=dimension, category=category, series=series,
        day=day, decomposition=decomposition, contributors=contributors,
        cross_check=cross_check, query=query, evidence=evidence, confidence=confidence,
        facts=facts, narrative=narrative,
    )


def analyze_period(
    df: pd.DataFrame,
    notes: pd.DataFrame | NoteIndex,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    settings: Settings,
    level: Level = COMPANY,
    *,
    use_llm: bool = True,
) -> list[AnalysisResult]:
    """`analyze_date` for every FLAGGED day of `level` between start and end (inclusive)."""
    index = _as_index(notes)
    dimension, category = level
    series = detect_anomalies(
        aggregate_kpi(df, kpi=settings.kpi, dimension=dimension, category=category), settings)
    in_range = series["date"].between(pd.Timestamp(start), pd.Timestamp(end))
    flagged_days = series.loc[in_range & series["is_anomaly"], "date"]
    return [analyze_date(df, index, day, level, settings, use_llm=use_llm)
            for day in flagged_days]


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    from src.config import get_settings
    from src.preprocessing import clean_data, load_data
    from src.retrieval import load_notes

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    kpi_df = clean_data(load_data())
    note_index = build_index(load_notes())

    # Every flagged company-total day in 2025, template narrative only (fast).
    results = analyze_period(kpi_df, note_index, "2025-01-01", "2025-12-31", settings,
                             use_llm=False)
    print(f"Company total, 2025: {len(results)} flagged days analysed\n")
    print(f"  {'date':<10} {'change':>7} {'z':>6}  {'severity':<9} {'top contributor':<20} "
          f"{'notes':<17} confidence")
    for result in results:
        top = result.contributors[0] if result.contributors else None
        top_text = f"{top['category']} {top['contribution_pct']:.0f}%" if top else "skipped"
        notes_text = ", ".join(result.evidence["note_id"]) or "-"
        conf = result.confidence.display().removeprefix("Evidence confidence: ") \
            if result.confidence else "n/a"
        print(f"  {result.date:%Y-%m-%d} {result.facts['relative_change']:>7} "
              f"{result.facts['z_score']:>6}  {result.facts['severity']:<9} {top_text:<20} "
              f"{notes_text:<17} {conf}")

    # One segment-level analysis, to show the query includes the segment itself.
    demo = analyze_date(kpi_df, note_index, "2025-09-07", ("channel", "Retail"), settings,
                        use_llm=False)
    print(f"\nSegment level {demo.level} on 2025-09-07")
    print(f"  query    : {demo.query}")
    print(f"  evidence : {', '.join(demo.evidence['note_id']) or 'none'}")
    print(f"  narrative ({demo.generation_mode}; {demo.fallback_reason}):\n  {demo.narrative.text}")
