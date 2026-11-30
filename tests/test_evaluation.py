"""Tests for src/evaluation.py - the metric definitions on hand-made cases.

The evaluation's numbers go into the README and interviews, so the way they
are counted must itself be tested.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.evaluation import COMPANY_LEVEL, evaluate_detection, prf, rank_metrics, style_flags


def test_precision_recall_f1():
    """Textbook definitions, and NaN (not a crash) when a ratio is undefined."""
    assert prf(tp=8, fp=2, fn=2) == pytest.approx(
        {"precision": 0.8, "recall": 0.8, "f1": 0.8})
    assert prf(tp=6, fp=0, fn=4) == pytest.approx(
        {"precision": 1.0, "recall": 0.6, "f1": 0.75})
    nothing = prf(tp=0, fp=0, fn=0)
    assert all(math.isnan(value) for value in nothing.values())


def test_rank_metrics():
    """Hit@1, Hit@3 and Precision@3 for the one relevant note."""
    assert rank_metrics(["N-1", "N-2", "N-3"], "N-1") == {
        "rank": 1, "hit1": True, "hit3": True, "precision3": pytest.approx(1 / 3)}
    assert rank_metrics(["N-2", "N-1"], "N-1")["rank"] == 2
    missed = rank_metrics([], "N-1")
    assert missed["rank"] is None and not missed["hit3"] and missed["precision3"] == 0.0


def test_detection_counts_days_by_the_spec_rule():
    """One West anomaly over two days, on hand-made flags:

        day 1: company total flagged        -> TP (right series)
        day 2: only North flagged           -> FN (wrong series does not count)
        day 5: company total flagged        -> FP (no anomaly that day)
        day 0: flagged but not evaluated    -> ignored
    """
    days = pd.date_range("2024-03-01", periods=7)
    answer_key = pd.DataFrame([{
        "anomaly_id": "A-001", "start_date": days[1], "end_date": days[2],
        "dimension": "region", "category": "West", "second_dimension": "",
        "second_category": "", "pct_change": -0.3, "direction": "decline",
        "is_demo": False,
    }])
    flags = pd.DataFrame([
        {"level": COMPANY_LEVEL, "date": days[0], "is_anomaly": True},
        {"level": COMPANY_LEVEL, "date": days[1], "is_anomaly": True},
        {"level": "region=North", "date": days[2], "is_anomaly": True},
        {"level": COMPANY_LEVEL, "date": days[5], "is_anomaly": True},
        {"level": "region=West", "date": days[6], "is_anomaly": False},
    ])

    result = evaluate_detection(flags, answer_key, days[1:], "test")

    assert (result.tp, result.fn, result.fp) == (1, 1, 1)
    assert result.evaluated_days == 6
    anomaly = result.per_anomaly.iloc[0]
    assert anomaly["detected"] and anomaly["detected_days"] == 1
    assert anomaly["first_day"] == days[1] and anomaly["first_level"] == COMPANY_LEVEL
    assert result.false_positives["date"].tolist() == [days[5]]


def test_style_flags_separate_the_z_value_from_the_rule_name():
    """'z-score rule' comes from FACTS and is fine; a z VALUE breaks prompt rule 8."""
    assert not style_flags("flagged under the configured z-score rule")["states_z_value"]
    assert style_flags("a critical anomaly with a z-score of 5.4")["states_z_value"]
    assert style_flags("Strong anomaly (z = -17.0)")["states_z_value"]
    assert style_flags("Ninety percent of the change came from North")["number_in_words"]
    assert not style_flags("90% of the change came from North")["number_in_words"]
