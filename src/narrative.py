"""Narrative: turn the computed FACTS into a short explanation with a local LLM.

WHAT
    - A controlled, versioned prompt (`PROMPT_VERSION`, `SYSTEM_PROMPT`).
    - `check_ollama`: is the local Ollama server running, and is the
      configured model installed?
    - `generate_text`: one non-streaming chat call to Ollama/Qwen, with the
      Qwen3 "thinking" output removed.
    - Automatic fact checks on every LLM answer (Phase 11):
      `extract_numbers`, `verify_numbers`, `verify_citations`.
    - `template_narrative`: a deterministic explanation built from the same
      facts, used whenever the LLM is unavailable or its answer fails a check.
    - `generate_narrative`: the one entry point - LLM if possible and
      verified, otherwise the template, always with the reason recorded.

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
from datetime import date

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
#:   v4 - (Phase 12, dashboard review) write for a business manager: severity
#:        in words ("a critical anomaly"), no z-score in the story - it stays
#:        in the KPI panel for analysts. Matches the reworked template.
PROMPT_VERSION = "v4"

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
FACTS (for example "8.97M", "27.1%", "55%"). Always write numbers with digits, never \
in words (write "90%", not "ninety percent").
4. Keep statistical findings (actual vs expected, severity, contributors) separate \
from business evidence (the notes).
5. When you mention a note, cite its id in square brackets, for example [N-012]. Use \
square brackets for nothing else.
6. The user message ends with an instruction about the evidence. Follow it exactly.
7. Write at most 4 sentences in professional business language for a manager. No headings, \
no bullet points, no preamble.
8. Describe how unusual the change is with the severity in words (for example "a critical \
anomaly"). Do not mention the z-score: it is for analysts and is shown elsewhere.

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


# ---------------------------------------------------------------------------
# Fact checks (Phase 11)
# ---------------------------------------------------------------------------
# The LLM is told to copy numbers and cite notes; these checks VERIFY that it
# did. They are deliberately simple rules, so every rejection can be explained.

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NOTE_ID = re.compile(r"\bN-\d+\b")
#: A number as the facts display it: optional thousands commas, optional
#: decimals, optional unit - "%", "K"/"M" (as in "8.97M") or the words
#: "thousand"/"million" (the model sometimes spells the unit out).
_NUMBER = re.compile(
    r"(?<![\w.])"                          # not inside a word or another number
    r"(\d{1,3}(?:,\d{3})+|\d+)"            # integer part: 1,150,000 or 1150000
    r"(\.\d+)?"                            # decimals: .97
    r"(?:\s?(%|[KM]\b|thousand\b|million\b))?",
    flags=re.IGNORECASE,
)
_UNIT_FACTOR = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}
_BRACKETS = re.compile(r"\[([^\]]*)\]")
_CITATION_LIST = re.compile(r"N-\d+(?:\s*,\s*N-\d+)*")

#: Phrases that count as "the text admits the cause is not known" (spec 15.1).
UNCERTAINTY_PHRASES = ("unknown", "not supported", "insufficient")


def _find_numbers(text: str) -> list[tuple[str, float]]:
    """(as written, value) for every number, after removing dates and note ids.

    Units are normalised so equal amounts compare equal: "8.97M",
    "8.97 million" and "8,970,000" all become 8_970_000. Percentages stay in
    percent ("27.1%" -> 27.1). Signs are ignored: the facts carry direction
    separately, so "-57.0%" and "57.0%" are the same number here.
    """
    cleaned = _NOTE_ID.sub(" ", _DATE.sub(" ", text))
    found = []
    for match in _NUMBER.finditer(cleaned):
        integer, decimals, unit = match.groups()
        value = float(integer.replace(",", "") + (decimals or ""))
        value *= _UNIT_FACTOR.get((unit or "").lower(), 1.0)
        found.append((match.group(0).strip(), value))
    return found


def extract_numbers(text: str) -> list[float]:
    """Every number in `text` as a value, ignoring dates (2025-03-12) and note ids (N-012).

    Example:
        "On 2025-03-12 revenue was 7.50M, 25.0% below plan [N-012]; 1,150,000 lost."
        -> [7500000.0, 25.0, 1150000.0]
    """
    return [value for _, value in _find_numbers(text)]


def _all_text(value: object) -> list[str]:
    """Every string inside the (nested) facts: values, list items, note texts."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _all_text(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _all_text(item)]
    return []


def _close(a: float, b: float, tolerance: float) -> bool:
    """Equal within a RELATIVE tolerance: |a - b| <= tolerance x the larger value."""
    return a == b or abs(a - b) <= tolerance * max(abs(a), abs(b))


def verify_numbers(text: str, facts: dict, tolerance: float = 0.005) -> list[str]:
    """Numbers in `text` that do not appear in the facts (or the note texts).

    Args:
        text: The generated narrative.
        facts: The FACTS dict the narrative was generated from.
        tolerance: Relative tolerance (NUMBER_TOLERANCE, default 0.5%), so
            "25%" matches "25.0%". Note: "9M" would also match "8.97M"
            (0.3% apart) - the tolerance accepts light rounding.

    Returns:
        The unsupported numbers as written in the text ([] = check passed).
    """
    allowed = [value for text_part in _all_text(facts) for value in extract_numbers(text_part)]
    return [raw for raw, value in _find_numbers(text)
            if not any(_close(value, fact, tolerance) for fact in allowed)]


def verify_citations(text: str, facts: dict) -> list[str]:
    """Problems with the citations in `text` ([] = check passed).

    Spec 15.1:
      - every cited id must be one of the retrieved notes;
      - if evidence exists, at least one note must be cited;
      - if there is no evidence, the text must admit it ("unknown",
        "not supported" or "insufficient").
    Added after the Phase 10 runs:
      - with evidence, the text must not ALSO say "the cause is unknown"
        (prompt v2 produced exactly that contradiction);
      - square brackets are only for citations (v1 wrote "[evidence: []]").
    """
    retrieved = {str(note["note_id"]) for note in facts.get("evidence", [])}
    cited = list(dict.fromkeys(_NOTE_ID.findall(text)))
    lowered = text.lower()
    problems = []

    invented = [note_id for note_id in cited if note_id not in retrieved]
    if invented:
        problems.append(f"cites note(s) that were not retrieved: {', '.join(invented)}")
    for inner in _BRACKETS.findall(text):
        if not _CITATION_LIST.fullmatch(inner.strip()):
            problems.append(f"square brackets used for something other than a citation: [{inner}]")

    if retrieved:
        if not cited:
            problems.append("evidence was retrieved but no note is cited")
        if "cause is unknown" in lowered:
            problems.append("says the cause is unknown although evidence was retrieved")
    elif not any(phrase in lowered for phrase in UNCERTAINTY_PHRASES):
        problems.append("no evidence was retrieved, but the text does not say the cause "
                        "is unknown or not supported")
    return problems


# ---------------------------------------------------------------------------
# Deterministic template (Phase 11)
# ---------------------------------------------------------------------------

#: Last sentence of the template when there is no evidence (spec 15.2 wording).
TEMPLATE_NO_EVIDENCE = "No relevant business evidence was found; the cause is unknown."

#: Severity in plain words for a business reader; the z-score itself stays in
#: the KPI panel, where analysts look for it.
_SEVERITY_WORDS = {
    "Critical": "a critical anomaly, far outside the normal day-to-day range",
    "High": "a high-severity anomaly, well outside the normal day-to-day range",
    "Moderate": "a moderate anomaly, just outside the normal day-to-day range",
}


def _weekday(iso_date: str) -> str:
    """'2025-09-07' -> 'Sunday' ('' if the date cannot be read)."""
    try:
        return date.fromisoformat(iso_date).strftime("%A")
    except ValueError:
        return ""


def template_narrative(facts: dict) -> str:
    """The story built only from the computed facts - no LLM involved.

    Written for a business reader: what happened, how unusual it is, where it
    happened, and what the notes say - without statistical jargon, and
    without presenting a keyword match as a proven cause. Every number is
    copied from FACTS, so it passes `verify_numbers` and `verify_citations`
    by construction (tested). Example (demo day):

        "Revenue on 2025-09-07 (Sunday) was 8.97M, 27.1% below the 12.31M
         expected from the last four Sundays. This is a critical anomaly, far
         outside the normal day-to-day range, under the configured
         statistical rule. The largest share of the change comes from Retail
         (channel view, 55% of the change); in the other views, West (54%)
         and Product B (46%). Business notes from the same days (matched by
         keywords, not confirmed as the cause): [N-121] The supplier reported
         a production problem; ..."
    """
    # 1. What happened. Name the series when a segment is analysed, so it is
    #    never mistaken for the company total.
    level = facts.get("level", "Company total")
    subject = facts["kpi"] if level == "Company total" else f"{facts['kpi']} for {level}"
    weekday = _weekday(facts["date"])
    when = f"{facts['date']} ({weekday})" if weekday else facts["date"]
    side = {"decline": "below", "increase": "above"}.get(facts["direction"], "away from")
    reference = f"the last four {weekday}s" if weekday else "the same weekday in the last four weeks"
    sentences = [
        f"{subject} on {when} was {facts['actual']}, {facts['relative_change']} {side} the "
        f"{facts['expected']} expected from {reference}."
    ]

    # 2. How unusual - in words.
    if facts["anomaly_status"].startswith("flagged"):
        words = _SEVERITY_WORDS.get(facts["severity"], "an anomaly")
        sentences.append(f"This is {words}, under the configured statistical rule.")
    else:
        sentences.append("This day is not flagged as an anomaly under the configured "
                         "statistical rule.")

    # 3. Where. The decomposition always explains the COMPANY change.
    contributors = facts.get("top_contributors", [])
    if contributors:
        top, others = contributors[0], contributors[1:]
        opener = ("The largest share of the change comes from" if level == "Company total"
                  else "Across the company that day, the largest share of the change came from")
        text = (f"{opener} {top['category']} ({top['dimension']} view, "
                f"{top['contribution_pct']} of the change)")
        if float(top["contribution_pct"].rstrip("%")) > 100:
            text += ", more than the whole change, because other categories moved the other way"
        if others:
            text += "; in the other views, " + " and ".join(
                f"{item['category']} ({item['contribution_pct']})" for item in others)
        sentences.append(text + ".")
    elif facts.get("decomposition_note"):
        sentences.append("The company-wide change is too small to attribute to a segment "
                         "reliably.")

    # 4. Why - quote the notes and say how they were found; never call a
    #    keyword match "the cause".
    evidence = facts.get("evidence", [])
    if evidence:
        quoted = " ".join(f"[{note['note_id']}] {note['description']}" for note in evidence)
        sentences.append("Business notes from the same days (matched by keywords, not "
                         f"confirmed as the cause): {quoted}")
    else:
        sentences.append(TEMPLATE_NO_EVIDENCE)
    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Generation with fallback (Phase 11)
# ---------------------------------------------------------------------------

MODE_LLM = "Local LLM"
MODE_FALLBACK = "Deterministic fallback"


@dataclass(frozen=True)
class NarrativeResult:
    """What the UI shows: the text, which mode produced it, and why.

    fallback_reason is "" for an accepted LLM answer. latency_ms and model are
    filled whenever the LLM was actually called (also when its answer was
    rejected). rejected_text keeps a rejected LLM answer for inspection.
    """

    text: str
    mode: str
    fallback_reason: str = ""
    latency_ms: float | None = None
    model: str | None = None
    rejected_text: str = ""


def _fallback(facts: dict, reason: str, *, latency_ms: float | None = None,
              model: str | None = None, rejected_text: str = "") -> NarrativeResult:
    logger.warning("Using the deterministic fallback: %s", reason)
    return NarrativeResult(template_narrative(facts), MODE_FALLBACK, reason,
                           latency_ms, model, rejected_text)


def generate_narrative(facts: dict, settings: Settings) -> NarrativeResult:
    """LLM narrative if possible and verified; otherwise the template, with the reason.

    Fallback reasons (spec 15.3): LLM disabled, Ollama not reachable, request
    timed out, model not installed, bad HTTP status / malformed reply, number
    check failed, citation check failed. Only these specific failures are
    caught - anything else is a bug and is allowed to surface.
    """
    llm = settings.llm
    if not llm.enabled:
        return _fallback(facts, "LLM disabled (LLM_ENABLED=false).")

    status = check_ollama(settings)
    if not status.ready:   # not reachable, no answer, or model not installed
        return _fallback(facts, status.message)

    try:
        reply = generate_text(facts, settings)
    except requests.ConnectionError:
        return _fallback(facts, f"Ollama is not reachable at {llm.ollama_url}.")
    except requests.Timeout:
        return _fallback(facts, f"Ollama did not answer within {llm.timeout_seconds:.0f} s "
                                "(OLLAMA_TIMEOUT_SECONDS).")
    except LLMError as exc:
        return _fallback(facts, exc.reason)

    unsupported = verify_numbers(reply.text, facts, llm.number_tolerance)
    if unsupported:
        return _fallback(facts, "Number check failed: not in the facts: " + ", ".join(unsupported),
                         latency_ms=reply.latency_ms, model=reply.model, rejected_text=reply.text)
    problems = verify_citations(reply.text, facts)
    if problems:
        return _fallback(facts, "Citation check failed: " + "; ".join(problems),
                         latency_ms=reply.latency_ms, model=reply.model, rejected_text=reply.text)

    return NarrativeResult(reply.text, MODE_LLM, "", reply.latency_ms, reply.model)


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

    # 1. The fact checks on texts seen in Phase 10 (prompt v1-v3), so their
    #    verdicts can be compared with the manual review in docs/phase_log.md.
    demo_facts = facts_for(demo_day)
    no_note_facts = facts_for(no_note_day)
    phase10_texts = [
        ("v2 demo: 'unknown' after 3 citations", demo_facts,
         "Revenue declined by 27.1% to 8.97M [N-121] [N-119] [N-120]. The cause is unknown: "
         "it is not supported by the available business evidence."),
        ("v1 no-note: stray bracket, no 'unknown'", no_note_facts,
         "Revenue increased by 7.1% to 11.40M. No evidence supports the cause of this change "
         "[evidence: []]"),
        ("invented number", demo_facts, "Revenue declined by 30.0% to 8.97M [N-119]."),
    ]
    print("\n=== Fact checks on known texts ===")
    for label, facts, text in phase10_texts:
        print(f"  {label:<42} numbers: {verify_numbers(text, facts) or 'ok'}  |  "
              f"citations: {verify_citations(text, facts) or 'ok'}")

    # 2. The template passes its own checks on both days.
    print("\n=== Deterministic template ===")
    for label, facts in (("Demo day", demo_facts), ("No-note day", no_note_facts)):
        text = template_narrative(facts)
        print(f"\n{label}: {text}")
        print(f"  checks -> numbers: {verify_numbers(text, facts) or 'ok'}  |  "
              f"citations: {verify_citations(text, facts) or 'ok'}")

    # 3. The real thing: LLM if available and verified, otherwise the template.
    print("\n=== generate_narrative (LLM + checks + fallback) ===")
    for label, day, facts in (("Demo day", demo_day, demo_facts),
                              ("No-note day", no_note_day, no_note_facts)):
        result = generate_narrative(facts, settings)
        latency = f"{result.latency_ms / 1000:.0f} s" if result.latency_ms else "-"
        print(f"\n{label} {day:%Y-%m-%d} | mode: {result.mode} | latency: {latency}")
        if result.fallback_reason:
            print(f"  fallback reason: {result.fallback_reason}")
        if result.rejected_text:
            print(f"  rejected LLM text: {result.rejected_text}")
        print(f"  narrative: {result.text}")
