"""Pipeline: connect the analytical steps and prepare the facts for the narrative.

WHAT (so far - Phase 10)
    `build_facts` turns the deterministic results for one day (detection,
    decomposition, retrieved evidence, confidence) into a FACTS dictionary in
    which every value is a ready-to-print string: "8.97M", "27.1%", "19.5".
    Phase 12 adds `analyze_date` and `analyze_period`, which run every step
    and call the narrative.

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

ASSUMPTIONS
    - `day` is one row of `detect_anomalies` output for the analysed level.
    - `contributors` comes from `decomposition.top_contributors`.

LIMITATIONS
    - Rounding to 2 decimals hides small differences (8.966M and 8.974M are
      both "8.97M"); acceptable for a business summary.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence

import pandas as pd

from src.confidence import EvidenceConfidence
from src.config import Settings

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
