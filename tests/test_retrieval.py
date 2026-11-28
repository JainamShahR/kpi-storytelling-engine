"""Tests for src/retrieval.py - TF-IDF evidence retrieval.

All tests use the nine hand-made notes of the `notes_df` fixture
(tests/conftest.py), never the generated CSV.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_settings
from src.retrieval import (
    RESULT_COLUMNS,
    build_index,
    build_query,
    normalise_text,
    retrieve,
)

ANOMALY_DAY = "2024-03-10"


def test_relevant_note_ranks_first(notes_df, default_settings):
    """Spec test 11: the known relevant note is ranked first.

    N-001 (West, shortage) and the near miss N-003 (West, no impact) both
    mention West; only N-001 also shares a direction word ("shortage").
    """
    index = build_index(notes_df)
    query = build_query("revenue", "decline", ["West"])

    result = retrieve(index, query, ANOMALY_DAY, default_settings)

    assert result.iloc[0]["note_id"] == "N-001"
    assert list(result.columns) == RESULT_COLUMNS
    assert result["similarity"].is_monotonic_decreasing


def test_product_names_stay_distinct(notes_df, default_settings):
    """'Product B' must not collapse into the same token as the other products."""
    assert normalise_text("Product B and Product C") == "product_b and product_c"
    # Ordinary words are never rewritten (lower case "product", no single letter).
    assert normalise_text("a rival product and a Product campaign") == (
        "a rival product and a Product campaign"
    )

    index = build_index(notes_df)
    query = build_query("revenue", "decline", ["Product B"])
    result = retrieve(index, query, ANOMALY_DAY, default_settings)

    assert result.iloc[0]["note_id"] == "N-004"           # the Product B note
    assert not {"N-002", "N-005"} & set(result["note_id"])  # Product C / Product A


def test_notes_outside_date_window_are_excluded(notes_df):
    """Spec test 12 (part 1): only notes within +/- RETRIEVAL_WINDOW_DAYS compete.

    min_similarity 0 and top_k 10 make every in-window note come back, so the
    result shows exactly what the date filter let through.
    """
    settings = load_settings(env={"MIN_SIMILARITY": "0", "TOP_K": "10"})
    index = build_index(notes_df)

    single_day = retrieve(index, "revenue decline", "2024-06-10", settings)
    assert set(single_day["note_id"]) == {"N-007", "N-008"}   # -3 and +3 days in; -4, +4 out

    # A two-day period moves the end of the window by one day: N-009 (+4 from
    # the first day, +3 from the last) now qualifies.
    period = retrieve(index, "revenue decline", "2024-06-10", settings, end="2024-06-11")
    assert set(period["note_id"]) == {"N-007", "N-008", "N-009"}


def test_no_evidence_cases(notes_df, default_settings):
    """Spec test 12 (part 2): weak matches are dropped -> 'no relevant evidence'."""
    index = build_index(notes_df)
    query = build_query("revenue", "decline", ["West"])

    # Same query and day: with no floor N-001 is found ...
    lenient = load_settings(env={"MIN_SIMILARITY": "0"})
    assert "N-001" in set(retrieve(index, query, ANOMALY_DAY, lenient)["note_id"])

    # ... with a floor nobody reaches, everything is dropped.
    strict = load_settings(env={"MIN_SIMILARITY": "0.99"})
    dropped = retrieve(index, query, ANOMALY_DAY, strict)
    assert dropped.empty
    assert list(dropped.columns) == RESULT_COLUMNS

    # No note at all near the date -> also an empty result.
    assert retrieve(index, query, "2024-09-01", default_settings).empty


def test_retrieval_never_reads_anomaly_id(notes_df, default_settings):
    """Changing or removing the evaluation-only anomaly_id column changes nothing."""
    query = build_query("revenue", "decline", ["West", "Product B"])
    original = build_index(notes_df)
    scrambled = notes_df.assign(anomaly_id="A-999")
    removed = notes_df.drop(columns="anomaly_id")

    expected = retrieve(original, query, ANOMALY_DAY, default_settings)
    for notes in (scrambled, removed):
        result = retrieve(build_index(notes), query, ANOMALY_DAY, default_settings)
        pd.testing.assert_frame_equal(result, expected)

    assert "anomaly_id" not in original.notes.columns
    assert "anomaly_id" not in expected.columns


def test_build_query():
    """Query = KPI + direction words + categories (no duplicates, no blanks)."""
    query = build_query("revenue", "decline", ["West", "Product B", "West", ""])
    assert query == "revenue decline drop delay shortage outage disruption West Product B"

    assert build_query("revenue", "increase", []) == (
        "revenue increase growth campaign promotion sale"
    )
    with pytest.raises(ValueError, match="direction"):
        build_query("revenue", "sideways", ["West"])
