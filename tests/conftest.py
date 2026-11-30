"""Shared pytest fixtures.

Every test in this project runs on small, fixed, in-memory data defined here -
never on the generated CSV files. That keeps tests fast, deterministic and
independent of `generate_data.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CHANNELS, PRODUCTS, REGIONS, Settings, load_settings


@pytest.fixture()
def default_settings() -> Settings:
    """Settings built from the documented defaults only.

    An empty environment mapping is passed on purpose so the developer's local
    `.env` can never change a test result.
    """
    return load_settings(env={})


@pytest.fixture()
def small_kpi_df() -> pd.DataFrame:
    """Raw-looking KPI data: 14 days x 48 segments = 672 rows, revenue 100.0 each.

    Dates are strings, exactly as they come out of a CSV. Constant values make
    the expected totals easy to check by hand:
        company total per day  = 48 x 100 = 4,800
        one region per day     = 4 products x 3 channels x 100 = 1,200
        one channel per day    = 4 regions x 4 products x 100  = 1,600
    """
    dates = pd.date_range("2024-01-01", periods=14, freq="D").strftime("%Y-%m-%d")
    segments = pd.MultiIndex.from_product(
        [REGIONS, PRODUCTS, CHANNELS], names=["region", "product", "channel"]
    ).to_frame(index=False)
    df = pd.DataFrame({"date": dates}).merge(segments, how="cross")
    df["revenue"] = 100.0
    df["orders"] = 1
    return df


#: Product sizes in `decomposition_df`: Product A is four times Product D.
PRODUCT_WEIGHTS = {"Product A": 4, "Product B": 3, "Product C": 2, "Product D": 1}


@pytest.fixture()
def decomposition_df() -> pd.DataFrame:
    """Clean-format KPI data for decomposition tests: 29 days x 48 segments.

    Every day is identical: revenue = 10 x product weight. So per day:
        total 1,200 | each region 300 | each channel 400
        Product A 480 | B 360 | C 240 | D 120
    The last day, Monday 2024-01-29, has exactly four reference days
    (01-22, 01-15, 01-08, 01-01). Tests change revenue on that day only.
    """
    dates = pd.date_range("2024-01-01", periods=29, freq="D")
    segments = pd.MultiIndex.from_product(
        [REGIONS, PRODUCTS, CHANNELS], names=["region", "product", "channel"]
    ).to_frame(index=False)
    df = pd.DataFrame({"date": dates}).merge(segments, how="cross")
    df["revenue"] = 10.0 * df["product"].map(PRODUCT_WEIGHTS)
    df["orders"] = 1
    return df


@pytest.fixture()
def notes_df() -> pd.DataFrame:
    """Nine business notes in two groups, formatted like `business_notes.csv`.

    March group - ranking tests, anomaly day Sun 2024-03-10:
        N-001 the relevant note (West distributor shortage), linked to A-001
        N-003 a near miss: also mentions West, but "without customer impact"
        N-004 Product B supply problem, linked to A-002
        N-002 / N-005 other products
    June group - date-window tests, anomaly day 2024-06-10, window +/-3 days:
        N-006 at -4 days (out), N-007 at -3 (in), N-008 at +3 (in), N-009 at +4 (out)
    """
    rows = [
        ("N-001", "2024-03-09", "West", "", "", "Distributor delivery delays",
         "Our main distributor in the West region reports a shortage of trucks; "
         "store deliveries are running behind schedule.", "A-001"),
        ("N-002", "2024-03-10", "", "Product C", "", "Packaging update",
         "New packaging was introduced for Product C.", ""),
        ("N-003", "2024-03-10", "West", "", "Online", "Checkout maintenance",
         "Scheduled maintenance of the Online checkout in the West region was "
         "completed overnight without customer impact.", ""),
        ("N-004", "2024-03-11", "", "Product B", "", "Supply problem",
         "The supplier reported a production problem; replenishment of Product B "
         "is limited this week.", "A-002"),
        ("N-005", "2024-03-12", "", "Product A", "", "Product campaign",
         "A new advertising campaign for Product A went live on TV and social media.", ""),
        ("N-006", "2024-06-06", "", "", "", "Office move",
         "The finance team moved to a new office floor.", ""),
        ("N-007", "2024-06-07", "", "", "", "Quarterly review",
         "The quarterly business review was held; targets are unchanged.", ""),
        ("N-008", "2024-06-13", "", "", "", "Database migration",
         "The customer database moved to a new server; orders were not affected.", ""),
        ("N-009", "2024-06-14", "", "", "", "Recycling scheme",
         "A recycling scheme was introduced in stores.", ""),
    ]
    columns = ["note_id", "date", "region", "product", "channel", "topic", "description",
               "anomaly_id"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture()
def demo_facts() -> dict:
    """A FACTS dict as `build_facts` produces it - the demo day, with two notes.

    Values are display strings, exactly what the LLM receives. Use
    `{**demo_facts, "evidence": []}` for the "no evidence" case.
    """
    return {
        "kpi": "Revenue",
        "level": "Company total",
        "date": "2025-09-07",
        "direction": "decline",
        "actual": "8.97M",
        "expected": "12.31M",
        "absolute_change": "3.34M",
        "relative_change": "27.1%",
        "z_score": "17.0",
        "anomaly_status": "flagged as an anomaly under the configured z-score rule",
        "severity": "Critical",
        "top_contributors": [
            {"dimension": "channel", "category": "Retail", "contribution_pct": "55%",
             "pct_change": "-37.0%"},
            {"dimension": "region", "category": "West", "contribution_pct": "54%",
             "pct_change": "-57.0%"},
        ],
        "decomposition_note": "",
        "evidence": [
            {"note_id": "N-119", "date": "2025-09-09", "topic": "Logistics partner issues",
             "description": "The logistics partner serving West has a shipment backlog."},
            {"note_id": "N-120", "date": "2025-09-09", "topic": "Lower footfall",
             "description": "Fewer visitors in Retail stores this week."},
        ],
        "evidence_confidence": "Medium (0.67)",
        "confidence_explanation": "Strong anomaly (z = -17.0), partly concentrated in "
                                  "channel Retail (55% of the change).",
    }


@pytest.fixture()
def pipeline_df() -> pd.DataFrame:
    """Clean-format KPI data for full-pipeline tests: 70 days x 48 segments.

    2024-01-01 -> Sun 2024-03-10 (the same anomaly day as `notes_df`'s March
    group). Revenue = 10 x product weight x (1 + 2% x sin(day number)): the
    small wiggle gives the z-score a non-zero spread, and at most ~4% it never
    reaches the 5% minimum change. On the last day West drops by 50%, which
    moves the company total by about -12.5% -> a flagged decline.
    """
    dates = pd.date_range("2024-01-01", "2024-03-10", freq="D")
    segments = pd.MultiIndex.from_product(
        [REGIONS, PRODUCTS, CHANNELS], names=["region", "product", "channel"]
    ).to_frame(index=False)
    df = pd.DataFrame({"date": dates}).merge(segments, how="cross")
    day_number = (df["date"] - dates[0]).dt.days
    df["revenue"] = 10.0 * df["product"].map(PRODUCT_WEIGHTS) * (1 + 0.02 * np.sin(day_number))
    df.loc[(df["date"] == dates[-1]) & (df["region"] == "West"), "revenue"] *= 0.5
    df["orders"] = 1
    return df
