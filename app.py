"""KPI Storytelling Engine - Streamlit dashboard.

UI only: every number on this page is computed in `src/`. This file loads the
data (cached), draws the controls and charts, and shows the story.

Run:
    streamlit run app.py

Design choices
    - The deterministic template story appears instantly. The local LLM takes
      1-3 minutes on a CPU-only laptop, so it runs only when the user clicks
      "Generate with local LLM"; its answer is checked before it is shown.
    - Heavy work is cached: data loading and validation, detection on all 12
      series, the note index, and each analysed day.
    - The app never crashes on the expected problems (spec Section 18): missing
      data, failed validation, too little history, no anomalies, Ollama down,
      no evidence. It shows st.error / st.warning / st.info instead.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.anomaly_detection import DETECTION_LEVELS, detect_all_levels, level_name
from src.config import REPORTS_DIR, SUPPORTED_KPIS, ConfigError, get_settings
from src.narrative import MODE_LLM, check_ollama, generate_narrative
from src.pipeline import AnalysisResult, analyze_date, format_amount, format_percent
from src.preprocessing import DataValidationError, clean_data, load_data
from src.retrieval import build_index, load_notes

EVALUATION_REPORT = REPORTS_DIR / "evaluation_results.md"
#: "Company total", "region=North", ... -> (dimension, category)
LEVELS = {level_name(dimension, category): (dimension, category)
          for dimension, category in DETECTION_LEVELS}
DEFAULT_PERIOD_DAYS = 120

st.set_page_config(page_title="KPI Storytelling Engine", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# Colours: neutral inks for data, the blue/red diverging pair for direction.
# Dark mode gets its own ink steps (not an automatic flip).
# ---------------------------------------------------------------------------


def chart_colors() -> dict[str, str]:
    theme = getattr(st.context, "theme", None)
    dark = getattr(theme, "type", None) == "dark"
    return {
        "ink": "#efefef" if dark else "#191919",
        "muted": "#9c9c9c" if dark else "#666666",
        "grid": "#303030" if dark else "#e7e7e7",
        "surface": "#0e1117" if dark else "#ffffff",
        "decline": "#e34948",
        "increase": "#2a78d6",
    }


def _base_layout(fig: go.Figure, colors: dict[str, str], height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 14, "color": colors["ink"]}},
        height=height,
        margin={"l": 10, "r": 10, "t": 40 if title else 10, "b": 10},
        legend={"orientation": "h", "y": -0.18, "x": 0},
        font={"color": colors["muted"]},
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=colors["grid"], zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Cached loading
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading and validating the KPI data...")
def load_kpi_data() -> pd.DataFrame:
    return clean_data(load_data())


@st.cache_resource(show_spinner="Indexing business notes...")
def load_note_index():
    return build_index(load_notes())


@st.cache_resource(show_spinner="Running anomaly detection on all 12 series...")
def load_detections() -> pd.DataFrame:
    return detect_all_levels(load_kpi_data(), get_settings())


@st.cache_data(show_spinner="Analysing the selected day...")
def run_analysis(level: str, day: str) -> AnalysisResult:
    """Deterministic analysis + template story (no LLM call - that is a button)."""
    return analyze_date(load_kpi_data(), load_note_index(), day, LEVELS[level], get_settings(),
                        detections=load_detections(), use_llm=False)


@st.cache_data(ttl=30, show_spinner=False)
def llm_status():
    return check_ollama(get_settings())


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def trend_chart(window: pd.DataFrame, selected: pd.Timestamp, colors: dict) -> go.Figure:
    """Chart 1: actual vs expected, anomaly markers (colour AND shape), selected day."""
    fig = go.Figure()
    fig.add_scatter(x=window["date"], y=window["actual"], name="Actual", mode="lines",
                    line={"color": colors["ink"], "width": 2},
                    hovertemplate="%{x|%a %Y-%m-%d}<br>Actual %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=window["date"], y=window["expected"], mode="lines",
                    name="Expected (median of last 4 same weekdays)",
                    line={"color": colors["muted"], "width": 2, "dash": "dot"},
                    hovertemplate="%{x|%a %Y-%m-%d}<br>Expected %{y:,.0f}<extra></extra>")
    for direction, symbol in (("decline", "triangle-down"), ("increase", "triangle-up")):
        flagged = window[window["is_anomaly"] & (window["direction"] == direction)]
        fig.add_scatter(
            x=flagged["date"], y=flagged["actual"], mode="markers",
            name=f"Anomaly ({direction})", customdata=flagged[["severity"]],
            marker={"color": colors[direction], "symbol": symbol, "size": 11,
                    "line": {"color": colors["surface"], "width": 2}},
            hovertemplate=("%{x|%a %Y-%m-%d}<br>%{customdata[0]} " + direction
                           + "<br>Actual %{y:,.0f}<extra></extra>"),
        )
    fig.add_vline(x=selected, line={"color": colors["muted"], "width": 1, "dash": "dash"})
    fig.update_yaxes(tickformat="~s")
    return _base_layout(fig, colors, 360)


def deviation_chart(window: pd.DataFrame, threshold: float, colors: dict) -> go.Figure:
    """Chart 2: relative deviation with the minimum-change band (one axis, in %)."""
    fig = go.Figure()
    fig.add_scatter(x=window["date"], y=window["relative_deviation"] * 100, mode="lines",
                    name="Relative deviation", line={"color": colors["ink"], "width": 2},
                    hovertemplate="%{x|%a %Y-%m-%d}<br>%{y:+.1f}% vs expected<extra></extra>")
    for level in (threshold * 100, -threshold * 100):
        fig.add_hline(y=level, line={"color": colors["muted"], "width": 1, "dash": "dot"})
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(showlegend=False)
    return _base_layout(fig, colors, 220,
                        f"Relative deviation (dotted lines: ±{threshold:.0%} minimum change)")


def contribution_chart(table: pd.DataFrame, dimension: str, direction: str,
                       colors: dict) -> go.Figure:
    """Charts 3-5: share of the total change per category (sums to 100% here)."""
    ordered = table.sort_values("contribution_pct")            # largest at the top
    same_way = ordered["contribution_pct"] > 0                  # moved with the total
    fig = go.Figure(go.Bar(
        x=ordered["contribution_pct"], y=ordered["category"], orientation="h",
        marker={"color": [colors[direction] if s else colors["muted"] for s in same_way],
                "cornerradius": 4},
        text=[f"{value:.0f}%" for value in ordered["contribution_pct"]],
        textposition="outside", textfont={"color": colors["ink"]}, cliponaxis=False,
        customdata=ordered[["pct_change"]],
        hovertemplate=("%{y}: %{x:.1f}% of the change<br>own change %{customdata[0]:+.1f}%"
                       "<extra></extra>"),
    ))
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=colors["grid"])
    fig.update_layout(showlegend=False)
    return _base_layout(fig, colors, 240, dimension.capitalize())


def similarity_chart(evidence: pd.DataFrame, colors: dict) -> go.Figure:
    """Chart 6: cosine similarity of each retrieved note."""
    ordered = evidence.sort_values("similarity")
    fig = go.Figure(go.Bar(
        x=ordered["similarity"], y=ordered["note_id"], orientation="h",
        marker={"color": colors["muted"], "cornerradius": 4},
        text=[f"{value:.2f}" for value in ordered["similarity"]], textposition="outside",
        textfont={"color": colors["ink"]}, cliponaxis=False,
        hovertemplate="%{y}: similarity %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(showlegend=False)
    return _base_layout(fig, colors, 60 + 45 * len(ordered), "Evidence similarity (TF-IDF cosine)")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("KPI Storytelling Engine")
st.caption("Is the change real? Where did it happen? Why? Statistics decide; a local LLM only "
           "words the story, and every number it writes is checked.")

try:
    settings = get_settings()
except ConfigError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

try:
    kpi_df = load_kpi_data()
    load_note_index()
    detections = load_detections()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("python generate_data.py", language="bash")
    st.stop()
except DataValidationError as exc:
    st.error("The KPI data failed validation, so it is not analysed.")
    if exc.report is not None:
        st.code(exc.report.summary())
    st.stop()
except ValueError as exc:   # unreadable notes file, bad note dates, ...
    st.error(f"Could not load the data: {exc}")
    st.stop()

colors = chart_colors()
first_day, last_day = kpi_df["date"].min().date(), kpi_df["date"].max().date()

# --- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    st.selectbox("KPI", SUPPORTED_KPIS, index=SUPPORTED_KPIS.index(settings.kpi),
                 format_func=str.capitalize,
                 help="Version 1 analyses revenue only (set in src/config.py).")
    level = st.selectbox("Level", list(LEVELS))
    default_start = max(first_day, last_day - pd.Timedelta(days=DEFAULT_PERIOD_DAYS).to_pytimedelta())
    period = st.date_input("Analysis period", value=(default_start, last_day),
                           min_value=first_day, max_value=last_day)

    st.divider()
    status = llm_status()
    if not settings.llm.enabled:
        st.info("Local LLM disabled (LLM_ENABLED=false) - deterministic fallback only.")
    elif status.ready:
        st.success(f"Local LLM available ({settings.llm.model})")
    else:
        st.warning(f"Local LLM unavailable - using deterministic fallback. {status.message}")

if not isinstance(period, tuple) or len(period) != 2:
    st.info("Select both a start and an end date for the analysis period.")
    st.stop()
start, end = (pd.Timestamp(day) for day in period)

series = detections[detections["level"] == level]
window = series[series["date"].between(start, end)]
flagged = window[window["is_anomaly"]].sort_values("date")

with st.sidebar:
    if flagged.empty:
        selected = None
    else:
        selected = st.selectbox(
            "Anomaly to analyse", list(flagged["date"]), index=len(flagged) - 1,
            format_func=lambda day: (
                f"{day:%Y-%m-%d} ({day:%a}) · "
                f"{flagged.loc[flagged['date'] == day, 'severity'].iloc[0]} "
                f"{flagged.loc[flagged['date'] == day, 'direction'].iloc[0]}"),
        )
        st.caption(f"{len(flagged)} flagged day(s) for {level} in this period.")

analysis_tab, evaluation_tab = st.tabs(["Analysis", "Evaluation"])

# --- Evaluation tab (written first: the analysis tab may stop the script) ---
with evaluation_tab:
    if EVALUATION_REPORT.exists():
        st.markdown(EVALUATION_REPORT.read_text(encoding="utf-8"))
    else:
        st.info("No evaluation report yet. Create it with:")
        st.code("python run_evaluation.py", language="bash")

# --- Analysis tab ------------------------------------------------------------
with analysis_tab:
    if window["severity"].eq("Not evaluated").all():
        st.warning("No day in this period can be evaluated: the first 49 days of data are "
                   "needed to build the baseline and the z-score. Choose a later period.")
        st.stop()

    st.subheader(f"{settings.kpi.capitalize()} - {level}")
    if selected is None:
        st.plotly_chart(trend_chart(window, end, colors), width="stretch")
        st.info(f"No anomalies under the configured rule for {level} between "
                f"{start:%Y-%m-%d} and {end:%Y-%m-%d}. Try a longer period or another level.")
        st.stop()

    try:
        result = run_analysis(level, f"{selected:%Y-%m-%d}")
    except ValueError as exc:
        st.warning(f"Cannot analyse {selected:%Y-%m-%d}: {exc}")
        st.stop()
    day = result.day

    # KPI summary
    columns = st.columns(5)
    columns[0].metric("Actual", format_amount(day["actual"]),
                      delta=format_percent(day["relative_deviation"], signed=True),
                      help="Delta = change vs the expected value")
    columns[1].metric("Expected", format_amount(day["expected"]),
                      help="Median of the same weekday over the last 4 weeks")
    sign = "-" if day["deviation"] < 0 else "+"
    columns[2].metric("Absolute change", f"{sign}{format_amount(day['deviation'])}")
    columns[3].metric("z-score", f"{day['z_score']:+.1f}",
                      help="Robust z-score: (deviation - median) / (1.4826 x MAD) of the "
                           "previous 56 days")
    columns[4].metric("Status", day["severity"],
                      help="Anomaly under the configured rule: |z| >= 3 and change >= 5%")

    st.plotly_chart(trend_chart(window, selected, colors), width="stretch")
    st.plotly_chart(deviation_chart(window, settings.anomaly.min_relative_change, colors),
                    width="stretch")

    # Root cause
    st.subheader("Where did the change happen?")
    decomposition = result.decomposition
    if decomposition.skipped:
        st.info(decomposition.message)
    else:
        st.caption(f"Company total {format_amount(decomposition.actual)} vs baseline "
                   f"{format_amount(decomposition.baseline)} "
                   f"({decomposition.pct_change:+.1f}%). Contributions add up to 100% "
                   "**within** each dimension, not across: region, product and channel are "
                   "three views of the same change.")
        direction = "decline" if decomposition.absolute_change < 0 else "increase"
        for column, (dimension, table) in zip(st.columns(3), decomposition.by_dimension.items()):
            column.plotly_chart(contribution_chart(table, dimension, direction, colors),
                                width="stretch")
        st.markdown("**Region x product cross-check** (top 3 combined segments)")
        cross = result.cross_check.assign(
            baseline=result.cross_check["baseline"].map(format_amount),
            actual=result.cross_check["actual"].map(format_amount),
            pct_change=result.cross_check["pct_change"].map(lambda v: f"{v:+.1f}%"),
            contribution_pct=result.cross_check["contribution_pct"].map(lambda v: f"{v:.0f}%"),
        ).drop(columns="absolute_change").rename(columns={
            "region": "Region", "product": "Product", "baseline": "Baseline",
            "actual": "Actual", "pct_change": "Own change", "contribution_pct": "Share of change",
        })
        st.dataframe(cross, hide_index=True, width="stretch")

    # Evidence
    st.subheader("Why? Business evidence")
    if result.evidence.empty:
        st.info("No relevant evidence found: no business note within "
                f"±{settings.retrieval.window_days} days reached similarity "
                f"{settings.retrieval.min_similarity:.2f}.")
    else:
        cards, chart = st.columns([3, 2])
        with cards:
            for note in result.evidence.itertuples(index=False):
                with st.container(border=True):
                    st.markdown(f"**{note.note_id}** · {note.date:%Y-%m-%d} · *{note.topic}*")
                    st.write(note.description)
                    st.caption(f"Similarity {note.similarity:.2f}")
        chart.plotly_chart(similarity_chart(result.evidence, colors), width="stretch")
    with st.expander("Retrieval query"):
        st.code(result.query)

    # Story
    st.subheader("Generated story")
    story_key = f"llm::{level}::{selected:%Y-%m-%d}"
    narrative = st.session_state.get(story_key, result.narrative)
    with st.container(border=True):
        st.write(narrative.text)
    if narrative.mode == MODE_LLM:
        st.success(f"Generation mode: Local LLM ({narrative.model}, "
                   f"{narrative.latency_ms / 1000:.0f} s) - numbers and citations verified.")
    else:
        st.info(f"Generation mode: Deterministic fallback - {narrative.fallback_reason}")
    if narrative.rejected_text:
        with st.expander("Rejected LLM answer"):
            st.write(narrative.rejected_text)

    if result.confidence is not None:
        st.markdown(f"**{result.confidence.display()}**  \n{result.confidence.explanation}")
        st.caption("A transparent heuristic (0.4 anomaly + 0.3 concentration + 0.3 evidence), "
                   "not a probability.")

    llm_ready = settings.llm.enabled and status.ready
    if st.button("Generate with local LLM", disabled=not llm_ready,
                 help="Takes 1-3 minutes on a CPU-only laptop. The answer is checked; if a "
                      "check fails, the deterministic story is kept and the reason shown."):
        with st.spinner("Asking the local LLM... (1-3 minutes on a CPU-only laptop)"):
            st.session_state[story_key] = generate_narrative(result.facts, settings)
        st.rerun()
