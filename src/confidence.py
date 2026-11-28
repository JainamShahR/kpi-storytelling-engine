"""Evidence confidence: one transparent score for "how well supported is this finding?".

WHAT
    Combines three numbers the pipeline has already computed into a score in
    [0, 1] with a label and a one-sentence explanation:

        anomaly_strength      = min(|z| / CONF_Z_CAP, 1)
        contribution_strength = top contribution % / 100, clipped to [0, 1]
        evidence_strength     = min(best similarity / CONF_EVIDENCE_CAP, 1)
                                (0 when no evidence was found)

        score = 0.4 x anomaly + 0.3 x contribution + 0.3 x evidence
        label = High (>= 0.70) | Medium (>= 0.40) | Low (< 0.40)

    Shown as "Evidence confidence: High (0.82)".

WHY
    A reader needs to know how much to trust a story. "Revenue fell 25%" is
    more convincing when the drop is statistically extreme, sits in one
    segment, and is backed by a business note - and less convincing when it
    is borderline, spread everywhere and unexplained. The score summarises
    exactly these three things.

HOW
    - Every component is capped at 1, and the weights sum to 1 (validated in
      src/config.py), so the score is always in [0, 1].
    - The caps say when a component counts as "as strong as it gets": |z| of
      6, or a cosine similarity of 0.5. Beyond that, extreme values cannot
      dominate the score.
    - The label is decided on the score rounded to the 2 decimals that are
      displayed, so a score shown as "0.70" is never labelled Medium.
    - The explanation describes each component as strong / moderate / weak,
      using the same 0.70 / 0.40 cut-offs as the label (no new thresholds).

ASSUMPTIONS
    - Called for an evaluated day: the z-score is a number, not NaN.
    - The top contributor is the overall top contributor from
      `decomposition.top_contributors` (None if decomposition was skipped).

LIMITATIONS
    - It is a HEURISTIC, not a probability. It is not calibrated: a score of
      0.8 does not mean "80% chance the explanation is right". That is why it
      is shown as a level with a score, never as "80%".
    - The weights and caps are judgement calls; they are configurable but
      were not fitted to data.
    - TF-IDF similarities in this project are mostly 0.10-0.31, so with a cap
      of 0.5 the evidence component rarely reaches "strong".
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from src.config import ConfidenceSettings, Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceConfidence:
    """Result of `evidence_confidence`.

    score is unrounded; `display()` and the label use 2 decimals.
    The three strengths are each in [0, 1].
    """

    score: float
    label: str
    anomaly_strength: float
    contribution_strength: float
    evidence_strength: float
    explanation: str

    def display(self) -> str:
        """E.g. "Evidence confidence: High (0.82)" - a level, never a percentage."""
        return f"Evidence confidence: {self.label} ({self.score:.2f})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clip01(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def confidence_label(score: float, config: ConfidenceSettings) -> str:
    """High / Medium / Low, decided on the score rounded to 2 decimals.

    Rounding first keeps the label consistent with the displayed number:
    0.6996 is shown as "0.70" and is therefore High.
    """
    shown = round(score, 2)
    if shown >= config.high_threshold:
        return "High"
    if shown >= config.medium_threshold:
        return "Medium"
    return "Low"


def _strength_word(value: float, config: ConfidenceSettings) -> str:
    """strong / moderate / weak - the label cut-offs reused for one component."""
    return {"High": "strong", "Medium": "moderate", "Low": "weak"}[confidence_label(value, config)]


def best_similarity(evidence: pd.DataFrame) -> float | None:
    """Highest similarity among retrieved notes, or None for "no evidence found"."""
    if evidence.empty:
        return None
    return float(evidence["similarity"].max())


def _explain(
    z_score: float,
    top_contributor: Mapping | None,
    similarity: float | None,
    strengths: tuple[float, float, float],
    config: ConfidenceSettings,
) -> str:
    """One sentence naming each component, e.g.
    "Strong anomaly (z = -8.4), concentrated in region West (57% of the change),
    supported by a moderately relevant note (similarity 0.31)."
    """
    anomaly, contribution, evidence = strengths
    parts = [f"{_strength_word(anomaly, config).capitalize()} anomaly (z = {z_score:.1f})"]

    if top_contributor is None:
        parts.append("change too small to attribute to a segment")
    else:
        where = (f"{top_contributor['dimension']} {top_contributor['category']} "
                 f"({top_contributor['contribution_pct']:.0f}% of the change)")
        parts.append({
            "strong": f"concentrated in {where}",
            "moderate": f"partly concentrated in {where}",
            "weak": f"spread across segments (largest: {where})",
        }[_strength_word(contribution, config)])

    if evidence == 0 or similarity is None:
        parts.append("no supporting evidence found")
    else:
        parts.append({
            "strong": "supported by a highly relevant note",
            "moderate": "supported by a moderately relevant note",
            "weak": "only weakly supported by a note",
        }[_strength_word(evidence, config)] + f" (similarity {similarity:.2f})")

    return ", ".join(parts) + "."


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------


def evidence_confidence(
    z_score: float,
    top_contributor: Mapping | None,
    similarity: float | None,
    settings: Settings,
) -> EvidenceConfidence:
    """Score how well a finding is supported.

    Args:
        z_score: Robust z-score of the analysed day (sign is ignored).
        top_contributor: First item of `top_contributors(...)` - a dict with
            dimension, category and contribution_pct - or None when the
            decomposition was skipped.
        similarity: Best similarity among retrieved notes (`best_similarity`),
            or None when no relevant evidence was found.
        settings: Uses `settings.confidence` (weights, caps, label thresholds).

    Returns:
        An `EvidenceConfidence` with score, label, the three strengths and an
        explanation.

    Raises:
        ValueError: z_score or the contribution is NaN.

    Example (default settings):
        z = 4.2, top contribution 46%, best similarity 0.35
        -> strengths 0.70, 0.46, 0.70
        -> score 0.4 x 0.70 + 0.3 x 0.46 + 0.3 x 0.70 = 0.628 -> Medium (0.63)
    """
    config = settings.confidence
    if z_score is None or math.isnan(z_score):
        raise ValueError("Evidence confidence needs a z-score; the day was not evaluated.")

    anomaly = _clip01(abs(z_score) / config.z_cap)

    if top_contributor is None:
        contribution = 0.0
    else:
        pct = float(top_contributor["contribution_pct"])
        if math.isnan(pct):
            raise ValueError("The top contributor's contribution_pct is NaN.")
        contribution = _clip01(pct / 100.0)

    evidence = 0.0 if similarity is None else _clip01(similarity / config.evidence_cap)

    score = (config.weight_anomaly * anomaly
             + config.weight_contribution * contribution
             + config.weight_evidence * evidence)
    strengths = (anomaly, contribution, evidence)
    return EvidenceConfidence(
        score=score,
        label=confidence_label(score, config),
        anomaly_strength=anomaly,
        contribution_strength=contribution,
        evidence_strength=evidence,
        explanation=_explain(z_score, top_contributor, similarity, strengths, config),
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    from src.anomaly_detection import detect_all_levels
    from src.config import INJECTED_ANOMALIES_PATH, get_settings
    from src.decomposition import decompose, top_contributors
    from src.preprocessing import clean_data, load_data
    from src.retrieval import build_index, build_query, load_notes, retrieve

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    ccfg = settings.confidence
    kpi_df = clean_data(load_data())
    note_index = build_index(load_notes())
    detections = detect_all_levels(kpi_df, settings)
    flagged = detections[detections["is_anomaly"]]

    print(f"Weights: anomaly {ccfg.weight_anomaly}, contribution {ccfg.weight_contribution}, "
          f"evidence {ccfg.weight_evidence} | caps: |z| {ccfg.z_cap}, similarity "
          f"{ccfg.evidence_cap} | labels: High >= {ccfg.high_threshold}, "
          f"Medium >= {ccfg.medium_threshold}")

    # Same day selection and query as the Phase 8 smoke check (the pipeline
    # will own this logic in Phase 12). The answer key is used only to pick
    # which period to look at and to print the true note.
    answer_key = pd.read_csv(INJECTED_ANOMALIES_PATH, parse_dates=["start_date", "end_date"])
    print(f"\n  {'id':<6} {'note':<5} {'analysed level':<20} {'z':>6}  {'top contributor':<22}"
          f"{'sim':>5}   {'A':>4} {'C':>4} {'E':>4}  score  label")
    labels: dict[str, int] = {}
    for anomaly in answer_key.itertuples(index=False):
        days = flagged.loc[flagged["date"].between(anomaly.start_date, anomaly.end_date), "date"]
        if days.empty:
            print(f"  {anomaly.anomaly_id:<6} not flagged - no confidence computed")
            continue
        first, last = days.min(), days.max()
        day_rows = flagged[flagged["date"] == first]
        strongest = day_rows.loc[day_rows["z_score"].abs().idxmax()]

        decomposition = decompose(kpi_df, first, settings)
        contributors = top_contributors(decomposition)
        if contributors:
            direction = "decline" if decomposition.absolute_change < 0 else "increase"
            categories = [item["category"] for item in contributors]
        else:
            segments = day_rows[day_rows["dimension"].notna()]
            ranked = (segments if not segments.empty else day_rows)
            ranked = ranked.assign(abs_z=ranked["z_score"].abs()).sort_values(
                "abs_z", ascending=False)
            direction = ranked["direction"].iloc[0]
            categories = ranked["category"].dropna().tolist()
        evidence = retrieve(note_index, build_query(settings.kpi, direction, categories),
                            first, settings, end=last)

        top = contributors[0] if contributors else None
        sim = best_similarity(evidence)
        result = evidence_confidence(strongest["z_score"], top, sim, settings)
        labels[result.label] = labels.get(result.label, 0) + 1

        top_text = (f"{top['category']} {top['contribution_pct']:.0f}%" if top else "skipped")
        sim_text = f"{sim:.2f}" if sim is not None else "-"
        print(f"  {anomaly.anomaly_id:<6} {'yes' if anomaly.has_note else '-':<5} "
              f"{strongest['level']:<20} {strongest['z_score']:>6.1f}  {top_text:<22}"
              f"{sim_text:>5}   {result.anomaly_strength:4.2f} "
              f"{result.contribution_strength:4.2f} {result.evidence_strength:4.2f}  "
              f"{result.score:5.2f}  {result.label}")
        print(f"         {result.explanation}")

    print("\nLabels: " + ", ".join(f"{name}: {count}" for name, count in sorted(labels.items())))
    print("A = anomaly strength, C = contribution strength, E = evidence strength")
