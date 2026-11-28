"""Tests for src/confidence.py - the Evidence Confidence score.

Spec test 13: the score is within [0, 1], labels follow the thresholds, and
the evidence component is 0 when no evidence exists.
"""

from __future__ import annotations

import pytest

from src.confidence import confidence_label, evidence_confidence

WEST = {"dimension": "region", "category": "West", "contribution_pct": 46.0}


def test_score_follows_the_formula(default_settings):
    """Worked example from the docstring: 0.4 x 0.70 + 0.3 x 0.46 + 0.3 x 0.70."""
    result = evidence_confidence(4.2, WEST, 0.35, default_settings)

    assert result.anomaly_strength == pytest.approx(0.70)       # 4.2 / 6
    assert result.contribution_strength == pytest.approx(0.46)  # 46 / 100
    assert result.evidence_strength == pytest.approx(0.70)      # 0.35 / 0.5
    assert result.score == pytest.approx(0.628)
    assert result.label == "Medium"
    assert result.display() == "Evidence confidence: Medium (0.63)"


def test_components_are_capped_so_score_stays_in_range(default_settings):
    """Extreme inputs cannot push any component or the score outside [0, 1]."""
    huge = {"dimension": "channel", "category": "Retail", "contribution_pct": 250.0}
    top = evidence_confidence(-50.0, huge, 0.9, default_settings)   # negative z: sign ignored
    assert (top.anomaly_strength, top.contribution_strength, top.evidence_strength) == (1, 1, 1)
    assert top.score == pytest.approx(1.0)
    assert top.label == "High"

    offsetting = {"dimension": "product", "category": "Product D", "contribution_pct": -30.0}
    bottom = evidence_confidence(0.0, offsetting, 0.0, default_settings)
    assert bottom.score == pytest.approx(0.0)
    assert bottom.label == "Low"


def test_no_evidence_gives_zero_evidence_component(default_settings):
    """No retrieved note -> evidence strength 0, and the explanation says so."""
    result = evidence_confidence(6.0, WEST, None, default_settings)

    assert result.evidence_strength == 0.0
    assert result.score == pytest.approx(0.4 * 1.0 + 0.3 * 0.46)   # 0.538
    assert "no supporting evidence found" in result.explanation

    # A skipped decomposition (no top contributor) likewise contributes 0.
    skipped = evidence_confidence(6.0, None, None, default_settings)
    assert skipped.contribution_strength == 0.0
    assert skipped.score == pytest.approx(0.4)
    assert "too small to attribute" in skipped.explanation


def test_labels_follow_thresholds(default_settings):
    """High >= 0.70, Medium >= 0.40, Low below - judged on the displayed 2 decimals."""
    config = default_settings.confidence
    assert confidence_label(0.70, config) == "High"
    assert confidence_label(0.6996, config) == "High"     # displayed as 0.70
    assert confidence_label(0.6949, config) == "Medium"   # displayed as 0.69
    assert confidence_label(0.40, config) == "Medium"
    assert confidence_label(0.3949, config) == "Low"


def test_explanation_and_invalid_input(default_settings):
    """The explanation names every component; an unevaluated day is refused."""
    result = evidence_confidence(4.2, WEST, 0.35, default_settings)
    assert result.explanation == (
        "Strong anomaly (z = 4.2), partly concentrated in region West "
        "(46% of the change), supported by a highly relevant note (similarity 0.35)."
    )

    with pytest.raises(ValueError, match="z-score"):
        evidence_confidence(float("nan"), WEST, 0.35, default_settings)
