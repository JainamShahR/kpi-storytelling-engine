"""Tests for src/narrative.py - prompt, Ollama client and <think> stripping.

The LLM is always MOCKED: `requests.get` / `requests.post` are replaced by
fakes, so these tests never need a running Ollama.
"""

from __future__ import annotations

import pytest
import requests

from src import narrative
from src.config import load_settings
from src.narrative import (
    MODE_FALLBACK,
    MODE_LLM,
    PROMPT_VERSION,
    UNKNOWN_CAUSE_SENTENCE,
    LLMError,
    build_messages,
    check_ollama,
    extract_numbers,
    generate_narrative,
    generate_text,
    strip_thinking,
    template_narrative,
    verify_citations,
    verify_numbers,
)

FACTS = {"kpi": "Revenue", "actual": "8.97M", "relative_change": "27.1%", "evidence": []}


class FakeResponse:
    """Just enough of `requests.Response` for the client code."""

    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> object:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def test_think_blocks_are_stripped():
    """Spec test 18: Qwen3 reasoning never reaches the narrative."""
    assert strip_thinking("<think>\nLet me check the facts.\n</think>\n\nRevenue fell.") == (
        "Revenue fell."
    )
    # Opening tag consumed by the chat template: only "</think>" is left.
    assert strip_thinking("reasoning here</think>Revenue fell.") == "Revenue fell."
    # Text without thinking is unchanged (apart from surrounding whitespace).
    assert strip_thinking("  Revenue fell [N-012].  ") == "Revenue fell [N-012]."


def test_prompt_holds_rules_and_facts():
    """System message = fixed versioned rules; user message = the FACTS JSON."""
    messages = build_messages(FACTS)

    assert PROMPT_VERSION == "v4"
    assert "Do not mention the z-score" in messages[0]["content"]  # v4 rule
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "[N-012]" in messages[0]["content"]                  # citation rule
    assert '"actual": "8.97M"' in messages[1]["content"]        # facts copied verbatim
    assert "unknown" in UNKNOWN_CAUSE_SENTENCE and "not supported" in UNKNOWN_CAUSE_SENTENCE


def test_evidence_instruction_is_chosen_in_code():
    """Only the instruction for this case reaches the model (prompt v3)."""
    no_evidence = build_messages(FACTS)[1]["content"]
    assert UNKNOWN_CAUSE_SENTENCE in no_evidence

    with_note = {**FACTS, "evidence": [{"note_id": "N-119", "date": "2025-09-09",
                                        "topic": "Logistics partner issues",
                                        "description": "Shipment backlog in West."}]}
    with_evidence = build_messages(with_note)[1]["content"]
    assert UNKNOWN_CAUSE_SENTENCE not in with_evidence
    assert "Do not say that the cause is unknown" in with_evidence

    # The system rules never contain the unknown sentence, so the model
    # cannot apply it to the wrong case.
    assert UNKNOWN_CAUSE_SENTENCE not in build_messages(with_note)[0]["content"]


def test_check_ollama_reports_missing_model(monkeypatch):
    """Installed models are compared with Ollama's ':latest' rule."""
    tags = {"models": [{"name": "qwen3:4b"}, {"name": "llama3.2:latest"}]}
    monkeypatch.setattr(narrative.requests, "get", lambda url, timeout: FakeResponse(tags))

    missing = check_ollama(load_settings(env={"OLLAMA_MODEL": "qwen3:8b"}))
    assert missing.available and not missing.model_installed
    assert missing.message == "Model qwen3:8b not found. Run: ollama pull qwen3:8b"

    assert check_ollama(load_settings(env={"OLLAMA_MODEL": "qwen3:4b"})).ready
    assert check_ollama(load_settings(env={"OLLAMA_MODEL": "llama3.2"})).ready  # no tag = latest


def test_check_ollama_when_server_is_down(monkeypatch, default_settings):
    """A refused connection becomes a clear status, not an exception."""
    def refuse(url, timeout):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(narrative.requests, "get", refuse)
    status = check_ollama(default_settings)

    assert not status.available and not status.ready
    assert "not reachable" in status.message


def test_generate_text_request_and_reply(monkeypatch, default_settings):
    """The request disables thinking and streaming; the reply is cleaned."""
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, payload=json, timeout=timeout)
        return FakeResponse({"message": {"role": "assistant",
                                         "content": "<think>hmm</think>Revenue fell 27.1%."}})

    monkeypatch.setattr(narrative.requests, "post", fake_post)
    reply = generate_text(FACTS, default_settings)

    assert reply.text == "Revenue fell 27.1%."
    assert reply.model == "qwen3:8b"
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["timeout"] == 60.0
    payload = sent["payload"]
    assert payload["stream"] is False and payload["think"] is False
    assert payload["options"] == {"temperature": 0.0, "num_predict": 400}

    # A reply without message.content is refused with a clear reason.
    monkeypatch.setattr(narrative.requests, "post",
                        lambda url, json, timeout: FakeResponse({"error": "oops"}))
    with pytest.raises(LLMError, match="Malformed"):
        generate_text(FACTS, default_settings)


def test_answer_cut_off_at_the_token_cap_is_refused(monkeypatch, default_settings):
    """done_reason 'length' means the text stopped mid-sentence: not trusted."""
    cut_off = {"message": {"role": "assistant", "content": "Revenue declined by 27.1% to"},
               "done_reason": "length"}
    monkeypatch.setattr(narrative.requests, "post",
                        lambda url, json, timeout: FakeResponse(cut_off))

    with pytest.raises(LLMError, match="LLM_MAX_TOKENS=400"):
        generate_text(FACTS, default_settings)


# ---------------------------------------------------------------------------
# Phase 11 - fact checks, template, fallback
# ---------------------------------------------------------------------------


def test_extract_numbers_ignores_dates_and_note_ids():
    """Spec test 14: dates and note ids are not numbers; units are normalised."""
    text = ("On 2025-03-12 revenue was 7.50M, 25.0% below plan [N-012]; "
            "1,150,000 was lost, about 757.69K per region or 8.97 million in total.")
    # pytest.approx: 757.69 x 1,000 is not exact in floating point.
    assert extract_numbers(text) == pytest.approx(
        [7_500_000.0, 25.0, 1_150_000.0, 757_690.0, 8_970_000.0])
    # Signs are ignored (the facts carry the direction separately).
    assert extract_numbers("z = -17.0, change -57.0%") == [17.0, 57.0]


def test_verify_numbers_catches_an_invented_number(demo_facts):
    """Spec test 15: a number that is not in the facts is reported as written."""
    good = "Revenue fell 27.1% to 8.97M against 12.31M, z-score 17.0; Retail explains 55%."
    assert verify_numbers(good, demo_facts) == []

    # Other spellings of the same values are accepted ("27.1 %", "8,970,000") ...
    assert verify_numbers("Revenue fell 27.1 % to 8,970,000.", demo_facts) == []
    # ... but an invented 30.0% or a rounded 8.9M (0.8% off) is not.
    assert verify_numbers("Revenue fell 30.0% to 8.9M.", demo_facts) == ["30.0%", "8.9M"]


def test_verify_citations_problems(demo_facts):
    """Spec test 16: fake ids, missing citations and a missing 'unknown' are caught."""
    assert verify_citations("A note reports a backlog in West [N-119].", demo_facts) == []

    fake = verify_citations("A note reports a backlog [N-999].", demo_facts)
    assert fake == ["cites note(s) that were not retrieved: N-999"]

    assert verify_citations("Revenue fell sharply.", demo_facts) == [
        "evidence was retrieved but no note is cited"]

    no_evidence = {**demo_facts, "evidence": []}
    assert verify_citations("The cause is unknown.", no_evidence) == []
    assert verify_citations("Revenue fell; a storm hit West.", no_evidence) == [
        "no evidence was retrieved, but the text does not say the cause is unknown "
        "or not supported"]

    # Failures seen in Phase 10: "unknown" despite citations, and a stray bracket.
    contradiction = verify_citations(f"Backlog in West [N-119]. {UNKNOWN_CAUSE_SENTENCE}",
                                     demo_facts)
    assert contradiction == ["says the cause is unknown although evidence was retrieved"]
    stray = verify_citations("Cause unknown [evidence: []]", no_evidence)
    assert stray == ["square brackets used for something other than a citation: [evidence: []"]


def test_template_passes_its_own_checks(demo_facts):
    """Spec test 17: the fallback text is built from the facts, so it always verifies."""
    no_evidence = {**demo_facts, "evidence": [], "top_contributors": [],
                   "decomposition_note": "The total change is +1.2% of the baseline."}
    for facts in (demo_facts, no_evidence):
        text = template_narrative(facts)
        assert verify_numbers(text, facts) == []
        assert verify_citations(text, facts) == []

    with_evidence = template_narrative(demo_facts)
    assert with_evidence.startswith(
        "Revenue on 2025-09-07 (Sunday) was 8.97M, 27.1% below the 12.31M expected from "
        "the last four Sundays. This is a critical anomaly")
    assert "z-score" not in with_evidence                       # no jargon in the story
    assert "[N-119] The logistics partner serving West" in with_evidence   # note quoted
    assert "not confirmed as the cause" in with_evidence         # no overclaiming
    assert template_narrative(no_evidence).endswith("the cause is unknown.")

    # A segment-level story names the segment, so it is not read as the company total.
    segment = template_narrative({**demo_facts, "level": "channel=Retail"})
    assert segment.startswith("Revenue for channel=Retail on 2025-09-07 (Sunday) was 8.97M")
    assert "Across the company that day" in segment
    assert verify_numbers(segment, demo_facts) == []

    # A share above 100% is explained, not left as a puzzle.
    over = {**demo_facts, "top_contributors": [
        {"dimension": "channel", "category": "Online", "contribution_pct": "107%",
         "pct_change": "-20.0%"}]}
    assert "more than the whole change" in template_narrative(over)


TAGS_OK = {"models": [{"name": "qwen3:8b"}]}
GOOD_TEXT = ("Revenue fell 27.1% to 8.97M against the expected 12.31M (z-score 17.0). "
             "A note reports a shipment backlog in West [N-119].")


def _raise(exc):
    def fake(*args, **kwargs):
        raise exc
    return fake


@pytest.mark.parametrize(
    ("env", "fake_get", "fake_post", "expected_reason"),
    [
        ({"LLM_ENABLED": "false"}, _raise(AssertionError("must not call Ollama")), None,
         "LLM disabled"),
        ({}, _raise(requests.ConnectionError("refused")), None, "not reachable"),
        ({}, lambda url, timeout: FakeResponse({"models": []}), None,
         "Model qwen3:8b not found. Run: ollama pull qwen3:8b"),
        ({}, None, _raise(requests.Timeout("read timed out")), "did not answer within 60 s"),
        ({}, None, lambda url, json, timeout: FakeResponse("boom", status_code=500),
         "HTTP 500"),
        ({}, None, lambda url, json, timeout: FakeResponse(
            {"message": {"content": "Revenue fell 30.0% [N-119]."}}),
         "Number check failed: not in the facts: 30.0%"),
        ({}, None, lambda url, json, timeout: FakeResponse(
            {"message": {"content": "Revenue fell 27.1% [N-999]."}}),
         "Citation check failed: cites note(s) that were not retrieved: N-999"),
    ],
    ids=["disabled", "unreachable", "model-missing", "timeout", "bad-status",
         "invented-number", "fake-citation"],
)
def test_every_failure_falls_back_with_its_reason(
        monkeypatch, demo_facts, env, fake_get, fake_post, expected_reason):
    """Spec 15.3: each failure gives the template text and records why."""
    monkeypatch.setattr(narrative.requests, "get",
                        fake_get or (lambda url, timeout: FakeResponse(TAGS_OK)))
    monkeypatch.setattr(narrative.requests, "post",
                        fake_post or _raise(AssertionError("post not expected")))

    result = generate_narrative(demo_facts, load_settings(env=env))

    assert result.mode == MODE_FALLBACK
    assert expected_reason in result.fallback_reason
    assert result.text == template_narrative(demo_facts)


def test_verified_llm_answer_is_used(monkeypatch, demo_facts, default_settings):
    """An answer that passes both checks is shown as the Local LLM narrative."""
    monkeypatch.setattr(narrative.requests, "get", lambda url, timeout: FakeResponse(TAGS_OK))
    monkeypatch.setattr(narrative.requests, "post", lambda url, json, timeout: FakeResponse(
        {"message": {"content": GOOD_TEXT}, "done_reason": "stop"}))

    result = generate_narrative(demo_facts, default_settings)

    assert result.mode == MODE_LLM
    assert result.text == GOOD_TEXT
    assert result.fallback_reason == ""
    assert result.model == "qwen3:8b"
