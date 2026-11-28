"""Evidence retrieval: find the business notes that may explain an anomaly.

WHAT
    Given an anomaly (its dates, direction and top contributing segments),
    returns at most TOP_K business notes ranked by TF-IDF cosine similarity -
    or an empty table, which the rest of the pipeline reads as
    "no relevant evidence found".

WHY
    Detection and decomposition say WHAT changed and WHERE. The notes are the
    only source for WHY. Retrieval picks the few notes worth showing to the
    reader and to the LLM, so the narrative can cite evidence instead of
    guessing. This is the "R" (retrieval) in RAG.

HOW
    1. Fit a TfidfVectorizer ONCE on every note's text
       (topic + description + region + product + channel), with English stop
       words and unigrams + bigrams.
    2. DATE FILTER FIRST: keep only notes dated within RETRIEVAL_WINDOW_DAYS of
       the anomaly period. TF-IDF only sees words; it cannot know that a note
       from six months ago is irrelevant, however similar its wording.
    3. Build the query from deterministic results only: KPI name, direction
       words and the top contributing categories, e.g.
       "revenue decline drop delay shortage outage disruption West Product B Retail".
    4. Rank the remaining notes by cosine similarity, drop those below
       MIN_SIMILARITY and return the top TOP_K.
    5. Nothing left -> empty table -> "no relevant evidence found".

    TF-IDF in one line: a word weighs a lot in a note if it is frequent in that
    note but rare across all notes. Cosine similarity compares two such
    vectors: 1 = same words in the same proportions, 0 = no word in common.

    Product names: scikit-learn's default tokenizer keeps only tokens of 2+
    characters, so the "B" of "Product B" is dropped, and "a" is an English
    stop word. Every product would become just "product". `normalise_text`
    therefore rewrites "Product B" as the single token "product_b", in the
    notes and in the query alike.

ASSUMPTIONS
    - Notes have the columns note_id, date (YYYY-MM-DD), region, product,
      channel, topic, description.
    - A relevant note mentions the affected segment and/or words related to
      the direction of the change.

LIMITATIONS
    - TF-IDF matches words, not meaning: "trucks arriving late" shares no word
      with the query word "delay". Embeddings would catch that; they are a
      listed future improvement, not part of v1.
    - The vectorizer is fitted on all notes at once, so the word weights (IDF)
      also use notes written after the anomaly. That leaks no answers (only
      word statistics), but a production system would refit as notes arrive.
    - The `anomaly_id` column is NEVER read here: `load_notes` does not load
      it and `build_index` keeps only NOTE_COLUMNS. The link between a note
      and an anomaly is used by the evaluation only.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import BUSINESS_NOTES_PATH, Settings

logger = logging.getLogger(__name__)

#: The only note columns retrieval may read. `anomaly_id` is deliberately absent.
NOTE_COLUMNS = ["note_id", "date", "region", "product", "channel", "topic", "description"]

#: The columns that form a note's searchable text.
TEXT_COLUMNS = ["topic", "description", "region", "product", "channel"]

#: Columns of every retrieval result (an empty result has them too).
RESULT_COLUMNS = [
    "note_id", "date", "topic", "description", "region", "product", "channel", "similarity",
]

#: Words added to the query for each direction of change (spec Section 11).
DIRECTION_WORDS = {
    "decline": "decline drop delay shortage outage disruption",
    "increase": "increase growth campaign promotion sale",
}

#: "Product B" -> one token. Case-sensitive on purpose: product names are
#: capitalised, so ordinary text such as "the product a customer bought" is
#: never rewritten.
_PRODUCT_NAME = re.compile(r"\bProduct ([A-Z])\b")


@dataclass
class NoteIndex:
    """The searchable notes: built once by `build_index`, reused for every query.

    notes       - the notes (NOTE_COLUMNS only, `date` as Timestamp), row i of
                  `matrix` belongs to row i of this table
    vectorizer  - the fitted TfidfVectorizer (vocabulary + IDF weights)
    matrix      - one TF-IDF row vector per note (sparse)
    """

    notes: pd.DataFrame
    vectorizer: TfidfVectorizer
    matrix: Any


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------


def normalise_text(text: str) -> str:
    """Rewrite product names as single tokens: "Product B" -> "product_b".

    Without this, the default tokenizer turns "Product A", "Product B",
    "Product C" and "Product D" into the same word "product", and a query
    about Product B would match notes about every product equally.
    """
    return _PRODUCT_NAME.sub(lambda match: f"product_{match.group(1).lower()}", text)


# ---------------------------------------------------------------------------
# Loading and indexing
# ---------------------------------------------------------------------------


def load_notes(path: str | Path = BUSINESS_NOTES_PATH) -> pd.DataFrame:
    """Read the business notes CSV - without the `anomaly_id` column.

    Only NOTE_COLUMNS are loaded, so the evaluation-only link to the answer
    key never even enters memory here. Empty cells stay empty strings.

    Raises:
        FileNotFoundError: the file does not exist (message says how to create it).
        ValueError: the file is empty or misses a required column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Business notes file not found: {path}. Create it with: python generate_data.py"
        )
    try:
        return pd.read_csv(path, usecols=NOTE_COLUMNS, dtype=str, keep_default_na=False)
    except ValueError as exc:  # also covers pandas' EmptyDataError
        raise ValueError(f"Cannot read business notes from {path}: {exc}") from exc


def build_index(notes: pd.DataFrame) -> NoteIndex:
    """Fit the TF-IDF vectorizer once on all notes.

    Args:
        notes: Business notes with at least NOTE_COLUMNS. Any other column
            (such as `anomaly_id`) is dropped before anything else happens.

    Returns:
        A `NoteIndex` to pass to `retrieve`.

    Raises:
        ValueError: a required column is missing, there are no notes, or a
            date is not in YYYY-MM-DD format.
    """
    missing = [column for column in NOTE_COLUMNS if column not in notes.columns]
    if missing:
        raise ValueError(f"Business notes are missing the column(s): {', '.join(missing)}.")
    if notes.empty:
        raise ValueError("There are no business notes to index.")

    clean = notes[NOTE_COLUMNS].copy()  # anomaly_id (if present) is dropped here
    clean[TEXT_COLUMNS] = clean[TEXT_COLUMNS].fillna("").astype(str)
    clean["note_id"] = clean["note_id"].astype(str)
    try:
        clean["date"] = pd.to_datetime(clean["date"], format="%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Business note dates must be YYYY-MM-DD: {exc}") from exc
    clean = clean.reset_index(drop=True)

    # One text per note: topic + description + its segment names.
    texts = clean[TEXT_COLUMNS].apply(" ".join, axis=1).map(normalise_text)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    logger.info("Indexed %d notes (%d terms).", len(clean), len(vectorizer.vocabulary_))
    return NoteIndex(notes=clean, vectorizer=vectorizer, matrix=matrix)


# ---------------------------------------------------------------------------
# Query and retrieval
# ---------------------------------------------------------------------------


def build_query(kpi: str, direction: str, categories: Iterable[str]) -> str:
    """Query text from deterministic results only.

    Example:
        build_query("revenue", "decline", ["West", "Product B", "Retail"])
        -> "revenue decline drop delay shortage outage disruption West Product B Retail"

    Args:
        kpi: KPI name, e.g. "revenue".
        direction: "decline" or "increase" (from detection / decomposition).
        categories: Top contributing categories; duplicates and blanks are dropped.

    Raises:
        ValueError: unknown direction.
    """
    if direction not in DIRECTION_WORDS:
        raise ValueError(
            f"direction must be one of {sorted(DIRECTION_WORDS)}, got {direction!r}."
        )
    unique = list(dict.fromkeys(category for category in categories if category))
    return " ".join([kpi, DIRECTION_WORDS[direction], *unique])


def empty_result() -> pd.DataFrame:
    """The "no relevant evidence found" result: no rows, the usual columns."""
    return pd.DataFrame(columns=RESULT_COLUMNS)


def retrieve(
    index: NoteIndex,
    query: str,
    start: str | pd.Timestamp,
    settings: Settings,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Top notes for an anomaly period: date filter first, then cosine ranking.

    Args:
        index: Output of `build_index`.
        query: Output of `build_query`.
        start: First day of the anomaly period.
        settings: Uses `retrieval.window_days`, `min_similarity` and `top_k`.
        end: Last day of the period (defaults to `start`, a single day).

    Returns:
        At most TOP_K rows with RESULT_COLUMNS, best first (ties broken by
        note id, so the order is deterministic). An empty table means
        "no relevant evidence found".

    Raises:
        ValueError: `end` is before `start`.
    """
    start = pd.Timestamp(start)
    end = start if end is None else pd.Timestamp(end)
    if end < start:
        raise ValueError(f"end ({end:%Y-%m-%d}) is before start ({start:%Y-%m-%d}).")
    config = settings.retrieval

    # Step 1 - date filter. Only notes in [start - window, end + window] compete.
    window = pd.Timedelta(days=config.window_days)
    in_window = index.notes["date"].between(start - window, end + window).to_numpy()
    positions = np.flatnonzero(in_window)
    if positions.size == 0:
        logger.info("No business notes dated within %d days of %s to %s.",
                    config.window_days, f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}")
        return empty_result()

    # Step 2 - rank by cosine similarity between the query and each note.
    # The query is transformed with the SAME fitted vocabulary; words the notes
    # never use (e.g. "revenue") simply get no weight.
    query_vector = index.vectorizer.transform([normalise_text(query)])
    similarity = cosine_similarity(query_vector, index.matrix[positions]).ravel()
    candidates = index.notes.iloc[positions].assign(similarity=similarity)

    # Step 3 - drop weak matches, keep the best TOP_K.
    relevant = candidates[candidates["similarity"] >= config.min_similarity]
    ranked = relevant.sort_values(
        ["similarity", "note_id"], ascending=[False, True], kind="stable"
    )
    result = ranked.head(config.top_k)[RESULT_COLUMNS].reset_index(drop=True)
    if result.empty:
        logger.info("No note in the date window reached similarity %.2f.",
                    config.min_similarity)
    return result


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    from src.anomaly_detection import detect_all_levels
    from src.config import INJECTED_ANOMALIES_PATH, get_settings
    from src.decomposition import decompose, top_contributors
    from src.preprocessing import clean_data, load_data

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    kpi_df = clean_data(load_data())
    note_index = build_index(load_notes())
    detections = detect_all_levels(kpi_df, settings)
    flagged = detections[detections["is_anomaly"]]

    rcfg = settings.retrieval
    print(f"Indexed {len(note_index.notes)} notes; vocabulary "
          f"{len(note_index.vectorizer.vocabulary_):,} terms (unigrams + bigrams)")
    print(f"Retrieval: top {rcfg.top_k}, +/-{rcfg.window_days} days, "
          f"min similarity {rcfg.min_similarity}")
    print(f"Product names as tokens: {normalise_text('Stock of Product B is low')!r}")

    def query_for(day: pd.Timestamp) -> tuple[str, list[str]]:
        """The query the pipeline would build for a flagged day (no answer key)."""
        result = decompose(kpi_df, day, settings)
        if not result.skipped:
            direction = "decline" if result.absolute_change < 0 else "increase"
            categories = [item["category"] for item in top_contributors(result)]
        else:
            # Company change too small to decompose: use the flagged segments,
            # strongest first.
            rows = flagged[flagged["date"] == day]
            segments = rows[rows["dimension"].notna()]
            rows = segments if not segments.empty else rows
            rows = rows.assign(abs_z=rows["z_score"].abs()).sort_values("abs_z", ascending=False)
            direction = rows["direction"].iloc[0]
            categories = rows["category"].dropna().tolist()
        return build_query(settings.kpi, direction, categories), categories

    # Scoring only: the answer key and the note -> anomaly link are read HERE,
    # never by the retrieval functions above.
    answer_key = pd.read_csv(INJECTED_ANOMALIES_PATH, parse_dates=["start_date", "end_date"])
    links = pd.read_csv(BUSINESS_NOTES_PATH, usecols=["note_id", "anomaly_id"],
                        dtype=str, keep_default_na=False)
    linked = links[links["anomaly_id"] != ""]
    note_for = dict(zip(linked["anomaly_id"], linked["note_id"]))

    print("\nInjected anomalies - query built from detection/decomposition, "
          "first flagged day to last")
    print(f"  {'id':<6} {'true':<6} {'flagged days':<17} {'query segments':<30} result")
    with_note = hit1 = hit3 = without_note = no_evidence = 0
    not_detected: list[str] = []
    for anomaly in answer_key.itertuples(index=False):
        days = flagged.loc[flagged["date"].between(anomaly.start_date, anomaly.end_date), "date"]
        if days.empty:
            not_detected.append(anomaly.anomaly_id)
            continue
        first, last = days.min(), days.max()
        query, categories = query_for(first)
        found = retrieve(note_index, query, first, settings, end=last)
        ids = found["note_id"].tolist()
        shown = ", ".join(f"{n} {s:.2f}" for n, s in zip(found["note_id"], found["similarity"]))
        true_note = note_for.get(anomaly.anomaly_id)

        if true_note is None:
            verdict = "no evidence (correct)" if found.empty else "evidence returned (wrong)"
            if not anomaly.is_demo:
                without_note += 1
                no_evidence += int(found.empty)
        else:
            rank = ids.index(true_note) + 1 if true_note in ids else None
            verdict = f"rank {rank}" if rank else "NOT in top results"
            if not anomaly.is_demo:
                with_note += 1
                hit1 += int(rank == 1)
                hit3 += int(rank is not None and rank <= 3)
        if anomaly.is_demo:
            verdict += " (demo)"
        period = f"{first:%Y-%m-%d}..{last:%m-%d}"
        print(f"  {anomaly.anomaly_id:<6} {true_note or '-':<6} {period:<17} "
              f"{' / '.join(categories):<30} {verdict:<26} [{shown or 'no evidence'}]")

    print(f"\nRegular anomalies WITH a note, detected : {with_note}  |  "
          f"Hit@1: {hit1}  |  Hit@3: {hit3}")
    print(f"Regular anomalies WITHOUT a note, detected: {without_note}  |  "
          f"'no evidence' returned: {no_evidence}")
    print("Demo case: three true notes on the same days, so only one can be rank 1.")
    print(f"Not detected (no flagged day, not queried): {', '.join(not_detected) or 'none'}")
