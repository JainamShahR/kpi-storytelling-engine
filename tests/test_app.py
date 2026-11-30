"""Smoke tests for app.py - the dashboard must never crash (spec Section 18).

Streamlit's own headless runner (`streamlit.testing.v1.AppTest`) executes
app.py like a browser session would, without opening a browser. As in every
other test file:
  - data comes from the small in-memory fixtures (the CSV loaders are
    replaced), so no generated files are needed;
  - Ollama is "down": every HTTP call raises ConnectionError;
  - settings are the documented defaults, never the developer's own .env.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import config, narrative, preprocessing, retrieval

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT_SECONDS = 60


@pytest.fixture(autouse=True)
def offline_app(monkeypatch, pipeline_df, notes_df):
    """Fixture data instead of the CSV files, default settings, Ollama down."""
    raw = pipeline_df.assign(date=pipeline_df["date"].dt.strftime("%Y-%m-%d"))  # as in a CSV
    monkeypatch.setattr(preprocessing, "load_data", lambda: raw.copy())
    monkeypatch.setattr(retrieval, "load_notes", lambda: notes_df.copy())
    monkeypatch.setattr(config, "get_settings", lambda: config.load_settings(env={}))

    def refuse(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(narrative.requests, "get", refuse)
    monkeypatch.setattr(narrative.requests, "post", refuse)

    # Streamlit caches live for the whole process: start every test clean.
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def test_app_analyses_the_planted_anomaly_without_ollama():
    """Happy path with the LLM unavailable: full page, template story, button disabled."""
    app = AppTest.from_file(APP, default_timeout=TIMEOUT_SECONDS).run()

    assert not app.exception
    assert any("Local LLM unavailable" in alert.value for alert in app.sidebar.warning)
    assert app.button[0].label == "Generate with local LLM"
    assert app.button[0].disabled
    texts = [element.value for element in app.markdown]
    assert any(text.startswith("Revenue on 2024-03-10 (Sunday)") for text in texts)
    assert any("Deterministic fallback" in alert.value for alert in app.info)


def test_app_explains_a_missing_dataset(monkeypatch):
    """No data file -> an error that says how to create it, not a traceback."""
    def missing():
        raise FileNotFoundError("KPI data file not found: data/kpi_data.csv. "
                                "Create it with: python generate_data.py")

    monkeypatch.setattr(preprocessing, "load_data", missing)
    app = AppTest.from_file(APP, default_timeout=TIMEOUT_SECONDS).run()

    assert not app.exception
    assert "not found" in app.error[0].value
    assert app.code[0].value == "python generate_data.py"


def test_app_rejects_invalid_data(monkeypatch, pipeline_df):
    """Data that fails validation is refused with the validation report."""
    bad = pipeline_df.assign(date=pipeline_df["date"].dt.strftime("%Y-%m-%d"))
    bad.loc[0, "region"] = "Atlantis"                       # unknown category = error
    monkeypatch.setattr(preprocessing, "load_data", lambda: bad.copy())
    app = AppTest.from_file(APP, default_timeout=TIMEOUT_SECONDS).run()

    assert not app.exception
    assert "failed validation" in app.error[0].value
    assert "Atlantis" in app.code[0].value


@pytest.mark.parametrize(
    ("period", "expected_message", "kind"),
    [
        ((date(2024, 1, 1), date(2024, 2, 15)), "first 49 days", "warning"),
        ((date(2024, 2, 20), date(2024, 3, 9)), "No anomalies under the configured rule", "info"),
    ],
    ids=["warm-up-period", "no-anomalies"],
)
def test_app_handles_periods_without_results(period, expected_message, kind):
    """Too little history, or no flagged day: a clear message instead of a crash."""
    app = AppTest.from_file(APP, default_timeout=TIMEOUT_SECONDS).run()
    app.sidebar.date_input[0].set_value(period).run()

    assert not app.exception
    alerts = app.warning if kind == "warning" else app.info
    assert any(expected_message in alert.value for alert in alerts)

