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
    PROMPT_VERSION,
    UNKNOWN_CAUSE_SENTENCE,
    LLMError,
    build_messages,
    check_ollama,
    generate_text,
    strip_thinking,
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

    assert PROMPT_VERSION == "v3"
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
