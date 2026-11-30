"""Tests for src/pipeline.py.

Phase 10: `build_facts` and the display formatting.
(Phase 12 adds the fallback tests for the full pipeline, spec tests 19-20.)
"""

from __future__ import annotations

import pandas as pd

from src.confidence import evidence_confidence
from src.pipeline import build_facts, format_amount, format_percent
from src.retrieval import RESULT_COLUMNS, empty_result

DAY = {
    "date": pd.Timestamp("2025-09-07"),
    "actual": 8_970_000.0,
    "expected": 12_310_000.0,
    "deviation": -3_340_000.0,
    "relative_deviation": -0.2713,
    "z_score": -19.46,
    "is_anomaly": True,
    "severity": "Critical",
    "direction": "decline",
}
WEST = {"dimension": "region", "category": "West", "baseline": 3.2e6, "actual": 1.4e6,
        "absolute_change": -1.8e6, "pct_change": -57.0, "contribution_pct": 54.3}


def test_display_formatting():
    """Money gets an M/K suffix and 2 decimals; percentages 1 decimal."""
    assert format_amount(8_970_000) == "8.97M"
    assert format_amount(-1_150_000) == "1.15M"      # unsigned: direction is separate
    assert format_amount(12_500) == "12.50K"
    assert format_amount(999_999) == "1.00M"         # rounds up into the next unit
    assert format_amount(950) == "950.00"
    assert format_percent(-0.2713) == "27.1%"
    assert format_percent(-0.57, signed=True) == "-57.0%"


def test_build_facts_formats_display_strings(default_settings):
    """Every value is a ready-to-copy string; the LLM never has to compute."""
    evidence = pd.DataFrame([{
        "note_id": "N-119", "date": pd.Timestamp("2025-09-09"),
        "topic": "Logistics partner issues",
        "description": "The logistics partner serving West has a shipment backlog.",
        "region": "West", "product": "", "channel": "", "similarity": 0.17,
    }], columns=RESULT_COLUMNS)
    confidence = evidence_confidence(DAY["z_score"], WEST, 0.17, default_settings)

    facts = build_facts(DAY, "Company total", [WEST], "", evidence, confidence, default_settings)

    assert facts["kpi"] == "Revenue"
    assert facts["date"] == "2025-09-07"
    assert (facts["actual"], facts["expected"], facts["absolute_change"]) == (
        "8.97M", "12.31M", "3.34M")
    assert facts["relative_change"] == "27.1%"
    assert facts["z_score"] == "19.5"
    assert facts["direction"] == "decline"
    assert facts["top_contributors"] == [{"dimension": "region", "category": "West",
                                          "contribution_pct": "54%", "pct_change": "-57.0%"}]
    assert facts["evidence"] == [{"note_id": "N-119", "date": "2025-09-09",
                                  "topic": "Logistics partner issues",
                                  "description": evidence.loc[0, "description"]}]
    assert facts["evidence_confidence"] == f"{confidence.label} ({confidence.score:.2f})"


def test_build_facts_without_evidence_or_decomposition(default_settings):
    """No evidence -> empty list; skipped decomposition -> its message is passed on."""
    message = "The total change is +1.2% of the baseline, so the decomposition was skipped."
    facts = build_facts(DAY, "region=West", [], message, empty_result(), None, default_settings)

    assert facts["evidence"] == []
    assert facts["top_contributors"] == []
    assert facts["decomposition_note"] == message
    assert facts["evidence_confidence"] == "n/a"
