"""Narrative: turn the computed FACTS into a short explanation with a local LLM.

WHAT (so far - Phase 10)
    - A controlled, versioned prompt (`PROMPT_VERSION`, `SYSTEM_PROMPT`).
    - `check_ollama`: is the local Ollama server running, and is the
      configured model installed?
    - `generate_text`: one non-streaming chat call to Ollama/Qwen, with the
      Qwen3 "thinking" output removed.
    Phase 11 adds the automatic fact checks and the deterministic template
    fallback (`generate_narrative`).

WHY
    The analytics are deterministic; the LLM only WORDS them. A local model
    (Ollama + Qwen) is free, needs no API key, and keeps company numbers on
    the machine. The prompt restricts the model to the FACTS, and Phase 11
    verifies every number and citation it writes.

HOW
    - Ollama runs on http://localhost:11434 (OLLAMA_URL). Endpoints used:
        GET  /api/tags   - installed models (models[].name, e.g. "qwen3:8b")
        POST /api/chat   - {"model", "messages", "stream": false,
                            "think": false, "options": {"temperature": 0}}
      The reply text is message.content (Ollama API docs).
    - "think": false asks Qwen3 not to reason before answering. Older Ollama
      versions may ignore it, so `strip_thinking` always removes any
      <think>...</think> block from the text as well.
    - Temperature 0 = always pick the most likely next token, so the wording
      is as repeatable as possible.
    - num_predict (LLM_MAX_TOKENS, default 400) caps the answer length; a
      reply cut off at the cap is refused, because half a sentence cannot
      be trusted.
    - Model choice on CPU-only laptops: use an INSTRUCT variant
      (e.g. qwen3:4b-instruct). The plain qwen3:4b tag is a thinking-only
      model: it ignores "think": false and wrote 1,021 reasoning tokens
      (191 s) for "say hello" in Phase 10.
    - Models are NEVER downloaded from the app. If the model is missing, the
      message says which command to run (e.g. "ollama pull qwen3:8b").

ASSUMPTIONS
    - Ollama is installed and started separately by the user.
    - A model name without a tag means ":latest" (Ollama's rule).

LIMITATIONS
    - Even with temperature 0, the wording can change with the model version.
    - A small local model can still ignore instructions; that is exactly why
      the output is checked automatically (Phase 11).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import requests

from src.config import Settings

logger = logging.getLogger(__name__)

#: Bump this whenever SYSTEM_PROMPT changes, so results can be traced to the
#: exact prompt that produced them.
#:   v1 - the 7 rules of spec Section 14.
#:   v2 - (Phase 10, after the first real runs) rule 2: report a note as what
#:        it says, not as a proven cause ("due to" overstated a note); rule 5:
#:        square brackets only for citations (the model wrote "[evidence: []]");
#:        rule 6: an exact "cause is unknown" sentence (the model wrote "No
#:        evidence supports..." without "unknown" / "not supported").
#:   v3 - (Phase 10) the model added the "unknown" sentence even WITH three
#:        cited notes: a small model does not follow "if evidence is empty"
#:        reliably. The branch now lives in CODE: `build_messages` appends
#:        only the instruction that applies. Also: numbers as digits ("90%",
#:        not "Ninety percent"), and no causal words the note does not use.
PROMPT_VERSION = "v3"

#: Sentence required when no evidence was retrieved. It contains both
#: "unknown" and "not supported", the phrases the citation check looks for.
UNKNOWN_CAUSE_SENTENCE = "The cause is unknown: it is not supported by the available business evidence."

SYSTEM_PROMPT = f"""\
You are a business analyst. Write a short explanation of one KPI movement for managers, \
using ONLY the FACTS JSON you are given.

Rules:
1. Use only the facts and evidence in FACTS. Add no outside knowledge.
2. Do not invent causes. Mention a cause only if a note in "evidence" states it, and \
report it as what the note says (for example "a note reports a shipment backlog in \
West [N-119]"), not as a proven cause. Do not add causal words such as "due to" or \
"caused by" that the note itself does not use.
3. Do not calculate, round or invent numbers. Copy every number exactly as written in \
FACTS (for example "8.97M", "27.1%", "19.5"). Always write numbers with digits, never \
in words (write "90%", not "ninety percent").
4. Keep statistical findings (actual vs expected, z-score, severity, contributors) separate \
from business evidence (the notes).
5. When you mention a note, cite its id in square brackets, for example [N-012]. Use \
square brackets for nothing else.
6. The user message ends with an instruction about the evidence. Follow it exactly.
7. Write at most 4 sentences in professional business language. No headings, no bullet \
points, no preamble.

Field guide: "direction" says whether the KPI was below the expected value (decline) or \
above it (increase); the amounts and percentages are written without a sign. \
"contribution_pct" is a category's share of the total change; shares from different \
dimensions overlap and must not be added together."""

#: Short timeout for the availability check: a running local server answers
#: /api/tags at once, and the app should not hang for a minute if it is down.
STATUS_TIMEOUT_SECONDS = 5.0

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """The LLM call returned something unusable (bad status, malformed or empty reply).

    `reason` is a short, user-facing explanation (shown as the fallback reason).
    Connection problems and timeouts are NOT wrapped: they stay
    `requests.ConnectionError` / `requests.Timeout`, so the caller can report
    them precisely.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class OllamaStatus:
    """Result of `check_ollama`."""

    available: bool                 # server reachable and answered /api/tags
    model_installed: bool           # configured model is in the list
    model: str
    message: str                    # one line for the UI
    installed_models: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.available and self.model_installed


@dataclass(frozen=True)
class LLMReply:
    """Result of `generate_text`."""

    text: str
    latency_ms: float
    model: str


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def evidence_instruction(facts: dict) -> str:
    """The one evidence instruction that applies - decided in code, not by the LLM.

    A small model does not reliably follow "IF evidence is empty, THEN ...":
    with prompt v2 it added the "cause is unknown" sentence even after citing
    three notes. So the branch is taken here and the model only sees the
    instruction for its case.
    """
    if facts.get("evidence"):
        return ("Evidence is available: mention the notes that are relevant and cite each "
                "one you mention. Do not say that the cause is unknown.")
    return f'No evidence was found: end with exactly this sentence: "{UNKNOWN_CAUSE_SENTENCE}"'


def build_messages(facts: dict) -> list[dict[str, str]]:
    """Chat messages for Ollama: the fixed rules, the FACTS as JSON, and the
    evidence instruction for this case."""
    user = (
        "FACTS:\n"
        + json.dumps(facts, indent=2, ensure_ascii=False)
        + "\n\n"
        + evidence_instruction(facts)
        + "\nWrite the explanation now."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def strip_thinking(text: str) -> str:
    """Remove Qwen3 reasoning: every <think>...</think> block.

    If only a closing tag is left (the opening tag was part of the chat
    template), everything before it is reasoning and is dropped too.
    """
    cleaned = _THINK_BLOCK.sub("", text)
    closing = cleaned.lower().rfind("</think>")
    if closing != -1:
        cleaned = cleaned[closing + len("</think>"):]
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------


def _with_tag(model: str) -> str:
    """Ollama's naming rule: no tag means ':latest'."""
    return model if ":" in model else f"{model}:latest"


def check_ollama(settings: Settings) -> OllamaStatus:
    """Is Ollama reachable, and is the configured model installed?

    Never raises for the expected failures; the answer is in the returned
    status, with a message the UI can show as is.
    """
    llm = settings.llm
    try:
        response = requests.get(llm.tags_url, timeout=STATUS_TIMEOUT_SECONDS)
        response.raise_for_status()
        models = [str(item["name"]) for item in response.json()["models"]]
    except requests.ConnectionError:
        message = (f"Ollama is not reachable at {llm.ollama_url}. "
                   "Start Ollama (open the app or run: ollama serve).")
        logger.warning(message)
        return OllamaStatus(False, False, llm.model, message)
    except requests.Timeout:
        message = f"Ollama at {llm.ollama_url} did not answer within {STATUS_TIMEOUT_SECONDS:.0f} s."
        logger.warning(message)
        return OllamaStatus(False, False, llm.model, message)
    except requests.HTTPError as exc:
        message = f"Ollama returned an error for /api/tags: {exc}."
        logger.warning(message)
        return OllamaStatus(False, False, llm.model, message)
    except (ValueError, KeyError, TypeError) as exc:   # not JSON / unexpected shape
        message = f"Unexpected answer from Ollama /api/tags: {exc!r}."
        logger.warning(message)
        return OllamaStatus(False, False, llm.model, message)

    installed = _with_tag(llm.model) in {_with_tag(name) for name in models}
    if installed:
        message = f"Local LLM available ({llm.model})"
    else:
        message = f"Model {llm.model} not found. Run: ollama pull {llm.model}"
        logger.warning(message)
    return OllamaStatus(True, installed, llm.model, message, models)


def generate_text(facts: dict, settings: Settings) -> LLMReply:
    """One non-streaming chat call to the local model; returns the cleaned text.

    Raises:
        requests.ConnectionError: Ollama is not reachable.
        requests.Timeout: no answer within OLLAMA_TIMEOUT_SECONDS.
        LLMError: bad HTTP status, malformed reply, or empty text.
    """
    llm = settings.llm
    payload = {
        "model": llm.model,
        "messages": build_messages(facts),
        "stream": False,
        "think": False,
        # num_predict caps the answer length (LLM_MAX_TOKENS).
        "options": {"temperature": llm.temperature, "num_predict": llm.max_tokens},
    }
    started = time.perf_counter()
    response = requests.post(llm.chat_url, json=payload, timeout=llm.timeout_seconds)
    latency_ms = (time.perf_counter() - started) * 1000

    if response.status_code != 200:
        raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
    try:
        data = response.json()
        raw = data["message"]["content"]
    except (ValueError, KeyError, TypeError) as exc:
        raise LLMError(f"Malformed reply from Ollama: {exc!r}") from exc
    if not isinstance(raw, str):
        raise LLMError("Malformed reply from Ollama: message.content is not text.")
    # done_reason "length" = the answer hit num_predict and was cut off mid-text.
    if data.get("done_reason") == "length":
        raise LLMError(f"The answer was cut off at LLM_MAX_TOKENS={llm.max_tokens} tokens.")

    text = strip_thinking(raw)
    if not text:
        raise LLMError("The model returned an empty answer.")
    logger.info("LLM reply from %s in %.0f ms (prompt %s).", llm.model, latency_ms, PROMPT_VERSION)
    return LLMReply(text=text, latency_ms=latency_ms, model=llm.model)


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    import pandas as pd

    from src.anomaly_detection import detect_anomalies
    from src.confidence import best_similarity, evidence_confidence
    from src.config import INJECTED_ANOMALIES_PATH, get_settings
    from src.decomposition import decompose, top_contributors
    from src.pipeline import build_facts
    from src.preprocessing import aggregate_kpi, clean_data, load_data
    from src.retrieval import build_index, build_query, load_notes, retrieve

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    kpi_df = clean_data(load_data())
    note_index = build_index(load_notes())
    company = detect_anomalies(aggregate_kpi(kpi_df, kpi=settings.kpi), settings).set_index("date")

    def facts_for(day: pd.Timestamp) -> dict:
        """Company-total facts for one day (Phase 12 will own this flow)."""
        row = company.loc[day]
        decomposition = decompose(kpi_df, day, settings)
        contributors = top_contributors(decomposition)
        direction = str(row["direction"])
        evidence = retrieve(note_index, build_query(settings.kpi, direction,
                                                    [c["category"] for c in contributors]),
                            day, settings)
        confidence = evidence_confidence(row["z_score"], contributors[0] if contributors else None,
                                         best_similarity(evidence), settings)
        return build_facts({**row.to_dict(), "date": day}, "Company total", contributors,
                           decomposition.message, evidence, confidence, settings)

    # Two examples: the demo day (with evidence) and the first injected anomaly
    # WITHOUT a note that is flagged on the company total ("cause unknown").
    answer_key = pd.read_csv(INJECTED_ANOMALIES_PATH, parse_dates=["start_date", "end_date"])
    demo_day = answer_key.loc[answer_key["is_demo"], "start_date"].iloc[0]
    no_note = answer_key[~answer_key["has_note"]]
    flagged_no_note = [day for day in no_note["start_date"] if bool(company.loc[day, "is_anomaly"])]
    no_note_day = flagged_no_note[0] if flagged_no_note else no_note["start_date"].iloc[0]

    status = check_ollama(settings)
    print(f"Prompt version: {PROMPT_VERSION}  |  model: {settings.llm.model}  |  "
          f"LLM enabled: {settings.llm.enabled}")
    print(f"Ollama status : {status.message}")
    if status.available:
        print(f"Installed     : {', '.join(status.installed_models) or 'none'}")

    for label, day in (("Demo day (evidence expected)", demo_day),
                       ("No-note anomaly (cause unknown expected)", no_note_day)):
        facts = facts_for(day)
        print(f"\n=== {label}: {day:%Y-%m-%d} ===")
        print(json.dumps(facts, indent=2))
        if not settings.llm.enabled:
            print("LLM disabled (LLM_ENABLED=false) - skipped.")
        elif not status.ready:
            print("LLM not ready - skipped (Phase 11 will use the template fallback here).")
        else:
            try:
                reply = generate_text(facts, settings)
            except (requests.ConnectionError, requests.Timeout, LLMError) as exc:
                print(f"LLM call failed: {exc}")
            else:
                print(f"\nLLM narrative ({reply.model}, {reply.latency_ms:.0f} ms):\n{reply.text}")
