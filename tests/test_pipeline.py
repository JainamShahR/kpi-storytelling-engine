"""Tests for src/pipeline.py.

Phase 10: `build_facts` and the display formatting.
Phase 12: the full pipeline (`analyze_date`, `analyze_period`) on the 70-day
`pipeline_df` fixture, including spec tests 19-20. The LLM is always mocked.
"""

from __future__ import annotations

import pandas as pd
import pytest
import requests

from src import narrative
from src.confidence import evidence_confidence
from src.narrative import MODE_FALLBACK, template_narrative
from src.pipeline import (
    COMPANY,
    LLM_NOT_REQUESTED,
    analyze_date,
    analyze_period,
    build_facts,
    format_amount,
    format_percent,
)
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


# ---------------------------------------------------------------------------
# Phase 12 - the full pipeline
# ---------------------------------------------------------------------------

ANOMALY_DAY = "2024-03-10"   # West -50% in `pipeline_df`


class FakeResponse:
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> object:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _no_http(*args, **kwargs):
    raise AssertionError("no HTTP call expected")


def test_analyze_date_runs_every_step(monkeypatch, pipeline_df, notes_df, default_settings):
    """Deterministic chain on a planted West drop; use_llm=False makes no HTTP call."""
    monkeypatch.setattr(narrative.requests, "get", _no_http)
    monkeypatch.setattr(narrative.requests, "post", _no_http)

    result = analyze_date(pipeline_df, notes_df, ANOMALY_DAY, COMPANY, default_settings,
                          use_llm=False)

    assert result.level == "Company total"
    assert result.day["is_anomaly"] and result.day["direction"] == "decline"
    assert result.contributors[0]["category"] == "West"          # root cause found
    assert "West" in result.query and "decline" in result.query
    assert "N-001" in set(result.evidence["note_id"])            # the West note
    assert result.confidence is not None
    assert result.facts["direction"] == "decline"
    assert result.generation_mode == MODE_FALLBACK
    assert result.fallback_reason == LLM_NOT_REQUESTED
    assert result.narrative.text == template_narrative(result.facts)


def test_pipeline_falls_back_when_ollama_is_unreachable(
        monkeypatch, pipeline_df, notes_df, default_settings):
    """Spec test 19: a ConnectionError gives the template with the right reason."""
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(narrative.requests, "get", refuse)
    monkeypatch.setattr(narrative.requests, "post", refuse)

    result = analyze_date(pipeline_df, notes_df, ANOMALY_DAY, COMPANY, default_settings)

    assert result.generation_mode == MODE_FALLBACK
    assert "not reachable" in result.fallback_reason
    assert result.narrative.text == template_narrative(result.facts)


def test_pipeline_falls_back_on_an_invented_number(
        monkeypatch, pipeline_df, notes_df, default_settings):
    """Spec test 20: an LLM answer with a number not in the facts is rejected."""
    monkeypatch.setattr(narrative.requests, "get", lambda url, timeout: FakeResponse(
        {"models": [{"name": "qwen3:8b"}]}))
    monkeypatch.setattr(narrative.requests, "post", lambda url, json, timeout: FakeResponse(
        {"message": {"content": "Revenue fell 99.9% because of West [N-001]."},
         "done_reason": "stop"}))

    result = analyze_date(pipeline_df, notes_df, ANOMALY_DAY, COMPANY, default_settings)

    assert result.generation_mode == MODE_FALLBACK
    assert result.fallback_reason.startswith("Number check failed")
    assert "99.9%" in result.fallback_reason
    assert result.narrative.rejected_text == "Revenue fell 99.9% because of West [N-001]."


def test_segment_level_analysis(pipeline_df, notes_df, default_settings):
    """A segment is analysed on its own series; its name leads the query."""
    result = analyze_date(pipeline_df, notes_df, ANOMALY_DAY, ("region", "West"),
                          default_settings, use_llm=False)

    assert result.level == "region=West"
    assert result.day["is_anomaly"]
    assert result.query.split("disruption ")[1].startswith("West")

    with pytest.raises(ValueError, match="not in the data"):
        analyze_date(pipeline_df, notes_df, "2030-01-01", COMPANY, default_settings,
                     use_llm=False)


def test_analyze_period_returns_only_flagged_days(pipeline_df, notes_df, default_settings):
    """The 2% wiggle never reaches the 5% rule, so only the planted day is flagged."""
    results = analyze_period(pipeline_df, notes_df, "2024-01-01", ANOMALY_DAY,
                             default_settings, use_llm=False)

    assert [f"{r.date:%Y-%m-%d}" for r in results] == [ANOMALY_DAY]
