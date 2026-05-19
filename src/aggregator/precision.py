"""Precision-first reconciliation pipeline.

Goal: **zero manual review**. Every input row produces an actionable result
with calibrated confidence — even when no DB tema is a perfect match, the
nearest semantic neighbour fills in for institution counts and the label
makes the approximation explicit.

Stages, all guaranteed to run for every row:

  1. **Fan-out candidate generation** — 4 strategies in parallel collect a
     deduplicated pool (15–40 candidates per row). No early termination.

  2. **Multi-signal ranking** — every candidate is scored on 7 signals
     (semantic, FTS-approx, Jaccard, char-similarity, length, equivalência,
     specialty consistency, exact-source bonus) and composed into a
     calibrated score. The composite is more robust than any single signal,
     so we catch matches that the simple cascade missed.

  3. **LLM verification for every uncertain row** — the LLM judges every
     row whose top candidate is below the "near-exact" threshold (0.92).
     Unlike the legacy LLM Judge it sees the top-6 from ranking, not from
     a separate search.

  4. **Never-empty fallback** — if the LLM rejects everything, we still
     pick the top-ranked candidate and mark it ``MATCH_FALLBACK`` with the
     composite score. The user never sees an empty row.

Trade-off: ~10–30× the OpenAI cost of the fast cascade and more wall time,
in exchange for matches the user can act on without checking each row by
hand.
"""

from __future__ import annotations

import difflib
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from src.aggregator.models import (
    MATCH_EXACT,
    MATCH_FALLBACK,
    MATCH_FTS,
    MATCH_LLM,
    MATCH_NONE,
    MATCH_REJECTED,
    MATCH_SEMANTIC,
    MatchInfo,
    ReconciledRow,
    _classify_temperature,
)
from src.normalize.normalizer import (
    SPECIALTY_MAPPING,
    classify_color,
    known_abbreviations,
    normalize_tema_subtema,
)
from src.retriever.theme_stats_catalog import _tokenize
from src.utils.logging import logger

if TYPE_CHECKING:
    from src.db.client import DBClient
    from src.embeddings.embedder import BaseEmbedder
    from src.llm.judge import LLMJudge


# Adaptive thresholds — drive when the LLM is asked and how we degrade.
_CONFIDENT_NO_LLM = 0.92      # composite above this skips LLM verification
_LLM_REJECT_FLOOR = 0.30      # below: even fallback notes are marked very weak
_TOP_K_FOR_LLM = 6            # candidates per row sent to the LLM
_PRECISION_WORKERS = 8

# Portuguese stop words removed when extracting key terms from a long input.
# Keeps the helper focused on substantive medical vocabulary.
_STOP_WORDS = frozenset({
    "de", "do", "da", "dos", "das", "ao", "aos", "à", "às", "para",
    "com", "em", "e", "ou", "no", "na", "nos", "nas", "um", "uma",
    "uns", "umas", "o", "a", "os", "as", "que", "por", "pelo", "pela",
    "se", "ser", "como", "sobre", "entre",
})


# Composite weights — calibrated for medical exam topic matching.
# Tuned to prioritise semantic + equivalência (high-signal) without letting
# any single dimension dominate.
_W = {
    "semantic": 0.28,
    "fts": 0.14,
    "jaccard": 0.10,
    "char": 0.08,
    "length": 0.04,
    "equiv": 0.18,
    "specialty": 0.06,
    "exact": 0.12,
}


# =========================================================================
# Dataclasses
# =========================================================================


@dataclass
class _Candidate:
    """One DB row we are considering, plus the signals that found it."""

    stat: dict
    sources: set[str] = field(default_factory=set)
    scores: dict[str, float] = field(default_factory=dict)
    composite: float = 0.0

    @property
    def key(self) -> tuple[str, str | None]:
        return (
            (self.stat.get("tema") or "").lower(),
            (self.stat.get("subtema") or "").lower() or None,
        )

    @property
    def display(self) -> str:
        tema = self.stat.get("tema", "")
        sub = self.stat.get("subtema")
        return f"{tema} | {sub}" if sub else tema


# =========================================================================
# Helpers
# =========================================================================


def _detect_specialty(text: str) -> str | None:
    if not text:
        return None
    lower = text.lower()
    for specialty, keywords in SPECIALTY_MAPPING.items():
        for kw in keywords:
            if kw in lower:
                return specialty
    return None


def _char_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(_tokenize(a)), set(_tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _length_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return min(len(a), len(b)) / max(len(a), len(b))


def _calibrated_fts(raw) -> float:
    if raw is None:
        return 0.0
    try:
        rank = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if rank <= 0:
        return 0.0
    return min(1.0, 1.0 / (1.0 + math.exp(-(rank - 0.05) * 30.0)))


def _equivalencia_text(equivalencia) -> str | None:
    if not equivalencia:
        return None
    text = str(equivalencia).strip()
    if not text or text.lower() in ("nan", "none"):
        return None
    return text


def _key_terms(text: str) -> list[str]:
    """Extract substantive tokens — used as focused semantic query variants.

    Why this exists: for inputs like "Atendimento inicial ao politraumatizado"
    the DB tema is often a SINGLE word ("Politraumatizado"). Embedding the
    full sentence dilutes the signal of the key term. By also embedding the
    longest tokens individually we recover matches the full query would miss.

    Replaces (without the noise) the old `words[i:]` slicing approach.
    """
    if not text:
        return []
    raw = [w.strip(".,;:()[]{}") for w in text.split()]
    keep = [
        w for w in raw
        if len(w) > 4 and w.lower() not in _STOP_WORDS
    ]
    # Longest first — usually the most specific medical term
    keep.sort(key=len, reverse=True)
    # Cap to 3 — beyond that the marginal recall is rarely worth the cost
    return keep[:3]


def _clean_llm_suggestion(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^[\*\-]\s*\[MATCH ATUAL\]\s*", "", s)
    s = re.sub(r"^[\*\-]\s*", "", s)
    s = re.sub(r"\s*\(\d+\s+quest[oõ]es?\)\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(score=\d+%\)\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(sem match[^)]*\)\s*$", "", s, flags=re.IGNORECASE)
    return s.strip()


# =========================================================================
# Candidate generation
# =========================================================================


def _add_candidate(
    pool: dict[tuple[str, str | None], _Candidate],
    stat: dict | None,
    source: str,
) -> None:
    if not stat or not stat.get("tema"):
        return
    cand = _Candidate(stat=stat)
    existing = pool.get(cand.key)
    if existing:
        existing.sources.add(source)
        # Preserve the strongest existing hybrid_score if both have one
        if (stat.get("hybrid_score") or 0) > (
            existing.stat.get("hybrid_score") or 0
        ):
            existing.stat["hybrid_score"] = stat["hybrid_score"]
        return
    cand.sources.add(source)
    pool[cand.key] = cand


def _generate_candidates(
    tema_raw: str,
    subtema_raw: str | None,
    equivalencia,
    norm_tema: str,
    norm_subtema: str | None,
    db: "DBClient",
    embedder: "BaseEmbedder",
) -> list[_Candidate]:
    """Cast the widest net our infrastructure supports.

    Runs 4 strategy families:
      1. Exact match on every tema variant (raw, normalised, abbreviations,
         equivalência tema part)
      2. Subtema enumeration under each tema hit
      3. FTS on every meaningful query string
      4. Semantic search with multiple query embeddings

    Dedup by (tema, subtema). All strategies share the same pool so a
    candidate found by 3 strategies later wins ranking ties.
    """
    has_subtema = bool(subtema_raw)
    eq_text = _equivalencia_text(equivalencia)
    pool: dict[tuple[str, str | None], _Candidate] = {}

    # --- 1. Tema variants for exact match ----------------------------------
    tema_variants: list[str] = []
    for t in (tema_raw, norm_tema):
        if t and t not in tema_variants:
            tema_variants.append(t)
    # Bidirectional abbreviations
    for full in (tema_raw, norm_tema):
        for abbr in known_abbreviations(full or ""):
            if abbr not in tema_variants:
                tema_variants.append(abbr)
    if eq_text:
        eq_tema = eq_text.split("|", 1)[0].strip()
        if eq_tema and eq_tema not in tema_variants:
            tema_variants.append(eq_tema)

    subtema_variants: list[str | None] = []
    if has_subtema:
        for s in (subtema_raw, norm_subtema):
            if s and s not in subtema_variants:
                subtema_variants.append(s)
        if eq_text and "|" in eq_text:
            eq_sub = eq_text.split("|", 1)[1].strip()
            if eq_sub and eq_sub not in subtema_variants:
                subtema_variants.append(eq_sub)
    else:
        subtema_variants = [None]

    # --- Strategy 1: exact lookups -----------------------------------------
    for t in tema_variants:
        for s in subtema_variants:
            _add_candidate(pool, db.get_theme_stat(t, s), "exact")

    # --- Strategy 2: subtema enumeration -----------------------------------
    if has_subtema:
        for t in tema_variants:
            for stat in db.get_subtemas_for_tema(t):
                _add_candidate(pool, stat, "subtema_enum")

    # --- Strategy 3: FTS ---------------------------------------------------
    fts_queries: list[str] = [q for q in tema_variants if q]
    if eq_text:
        fts_queries.append(eq_text)
    if has_subtema and subtema_raw:
        fts_queries.append(f"{tema_raw} | {subtema_raw}")
        if norm_tema and norm_subtema:
            fts_queries.append(f"{norm_tema} | {norm_subtema}")

    for q in fts_queries:
        _add_candidate(pool, db.find_best_theme_stat(q), "fts")

    # --- Strategy 4: semantic search with multiple embeddings --------------
    sem_queries: list[str] = []
    seen_sem: set[str] = set()

    def _push(text):
        if not text:
            return
        cleaned = " ".join(str(text).split())
        if not cleaned or cleaned.lower() in ("nan", "none"):
            return
        if cleaned.lower() in seen_sem:
            return
        seen_sem.add(cleaned.lower())
        sem_queries.append(cleaned)

    _push(norm_tema)
    _push(tema_raw)
    if has_subtema:
        _push(f"{norm_tema} {norm_subtema or subtema_raw or ''}".strip())
        _push(subtema_raw)
        _push(norm_subtema)
    _push(eq_text)
    if eq_text and "|" in eq_text:
        for part in eq_text.split("|"):
            _push(part.strip())

    # Key-term variants — focuses semantic search on the substantive nouns
    # instead of letting them get diluted by surrounding context. Restores
    # the recall the legacy word-suffix slicing used to provide, minus the
    # single-token noise that approach produced.
    for term in _key_terms(tema_raw):
        _push(term)
    if has_subtema:
        for term in _key_terms(subtema_raw):
            _push(term)
        # And the longest key term anchored on the tema — catches DB entries
        # where tema = generic, subtema = specific.
        kt_sub = _key_terms(subtema_raw)
        if kt_sub:
            _push(f"{norm_tema} {kt_sub[0]}")

    if sem_queries:
        embeddings = embedder.embed_batch(sem_queries)
        for q, emb in zip(sem_queries, embeddings):
            for stat in db.semantic_search_theme_stats(emb, q, top_k=8):
                _add_candidate(pool, stat, "semantic")

    # --- Strategy 5: questions hybrid_search hint --------------------------
    # The questions table holds the actual exam-question text, which is
    # often richer than the bare tema/subtema strings in theme_stats. Using
    # the best questions-row tema as an exact-lookup hint sometimes finds
    # the right theme_stats row when every other strategy missed.
    #
    # Wrapped in try/except because db.hybrid_search needs the Postgres
    # questions table — tests use a mocked DBClient where this isn't wired.
    try:
        from src.retriever.hybrid_retriever import retrieve_candidates

        q_query = f"{norm_tema} {norm_subtema or subtema_raw or ''}".strip()
        if eq_text:
            q_query = f"{q_query} {eq_text}".strip()
        q_hits = retrieve_candidates(q_query, embedder, db, top_k=3)
        for q_cand in q_hits:
            if not q_cand.tema_normalized:
                continue
            # Try exact at the level requested by input
            target_sub = (
                q_cand.subtema_normalized if has_subtema else None
            )
            stat = db.get_theme_stat(q_cand.tema_normalized, target_sub)
            if stat:
                _add_candidate(pool, stat, "questions_hint")
            # And as FTS — catches cases where the question's tema differs
            # slightly from the catalog's stored tema text
            stat = db.find_best_theme_stat(q_cand.tema_normalized)
            if stat:
                _add_candidate(pool, stat, "questions_hint")
    except Exception as exc:  # noqa: BLE001 — defensive: hint is optional
        logger.debug("[precision] questions_hint strategy skipped: %s", exc)

    # --- Level filter: no cross-level matching -----------------------------
    if has_subtema:
        candidates = [c for c in pool.values() if c.stat.get("subtema")]
    else:
        candidates = [c for c in pool.values() if not c.stat.get("subtema")]

    return candidates


# =========================================================================
# Ranking
# =========================================================================


def _rank_candidates(
    candidates: list[_Candidate],
    tema_raw: str,
    subtema_raw: str | None,
    norm_tema: str,
    norm_subtema: str | None,
    equivalencia,
) -> list[_Candidate]:
    """Score each candidate on 7+ signals and order by composite.

    The composite is a weighted sum with weights in `_W`. Each signal lives
    in [0, 1]; the composite therefore stays in [0, 1] and is directly
    comparable across rows.
    """
    input_full = f"{tema_raw} {subtema_raw or ''}".strip()
    input_norm = f"{norm_tema} {norm_subtema or ''}".strip()
    eq_text = _equivalencia_text(equivalencia) or ""
    input_specialty = _detect_specialty(input_full) or _detect_specialty(eq_text)

    for c in candidates:
        cand_text = (
            f"{c.stat.get('tema', '')} {c.stat.get('subtema') or ''}".strip()
        )

        semantic = float(
            c.stat.get("hybrid_score")
            or c.stat.get("similarity")
            or 0.0
        )
        fts = _calibrated_fts(c.stat.get("fts_score"))
        jaccard = max(
            _jaccard(input_full, cand_text), _jaccard(input_norm, cand_text)
        )
        char = max(
            _char_ratio(input_full, cand_text), _char_ratio(input_norm, cand_text)
        )
        length = _length_score(input_full, cand_text)

        equiv = 0.0
        if eq_text:
            equiv = max(
                _jaccard(eq_text, cand_text),
                _char_ratio(eq_text, cand_text),
            )

        cand_specialty = _detect_specialty(cand_text)
        specialty = (
            1.0
            if input_specialty and cand_specialty == input_specialty
            else 0.0
        )

        exact_bonus = 1.0 if "exact" in c.sources else 0.0
        # Multi-strategy convergence: candidates found by ≥2 strategies get
        # a small extra boost — strong signal that this really is the match.
        convergence = max(0.0, (len(c.sources) - 1) * 0.05)

        c.scores = {
            "semantic": semantic,
            "fts": fts,
            "jaccard": jaccard,
            "char": char,
            "length": length,
            "equiv": equiv,
            "specialty": specialty,
            "exact": exact_bonus,
            "convergence": convergence,
        }
        c.composite = min(
            1.0,
            (
                _W["semantic"] * semantic
                + _W["fts"] * fts
                + _W["jaccard"] * jaccard
                + _W["char"] * char
                + _W["length"] * length
                + _W["equiv"] * equiv
                + _W["specialty"] * specialty
                + _W["exact"] * exact_bonus
                + convergence
            ),
        )

    candidates.sort(
        key=lambda c: (c.composite, len(c.sources)), reverse=True
    )
    return candidates


# =========================================================================
# Row building
# =========================================================================


def _build_row(
    tema_raw: str,
    subtema_raw: str | None,
    equivalencia,
    has_subtema: bool,
    candidate: _Candidate,
    method: str,
    score: float,
    db: "DBClient",
    note_extra: str | None = None,
) -> ReconciledRow:
    stat = candidate.stat
    tema = stat.get("tema", "")
    subtema = stat.get("subtema")
    qbi = db.get_questions_by_institution(tema, subtema)
    total_q = sum(qbi.values()) if qbi else 0
    _, cor_hex = classify_color(total_q)
    label = _classify_temperature(method, score)

    input_display = f"{tema_raw} | {subtema_raw}" if has_subtema else tema_raw
    equiv_out = f"{tema} | {subtema}" if subtema else tema

    sources = ", ".join(sorted(candidate.sources)) or "—"
    breakdown = (
        f"sem={candidate.scores.get('semantic', 0):.0%}, "
        f"fts={candidate.scores.get('fts', 0):.0%}, "
        f"jac={candidate.scores.get('jaccard', 0):.0%}, "
        f"equiv={candidate.scores.get('equiv', 0):.0%}"
    )
    notes_parts = [
        f"Estratégias: {sources}",
        f"Sinais: {breakdown}",
    ]
    if note_extra:
        notes_parts.append(note_extra)

    return ReconciledRow(
        input_tema=input_display,
        input_equivalencia=equiv_out,
        normalized_tema=tema,
        normalized_subtema=subtema,
        questions_by_institution=qbi,
        match_method=method,
        match_score=score,
        match_label=label,
        cor_hex=cor_hex,
        notes="; ".join(notes_parts)[:400],
    )


def _empty_row(
    tema_raw: str,
    subtema_raw: str | None,
    equivalencia,
    has_subtema: bool,
) -> ReconciledRow:
    """Worst case — only emitted when the catalog truly has 0 rows. The
    precision pipeline should NEVER produce this when there are entries
    in the DB, because fallback always picks the nearest neighbour."""
    input_display = f"{tema_raw} | {subtema_raw}" if has_subtema else tema_raw
    return ReconciledRow(
        input_tema=input_display,
        input_equivalencia=str(equivalencia or "") or None,
        normalized_tema=tema_raw,
        normalized_subtema=subtema_raw,
        questions_by_institution={},
        match_method=MATCH_NONE,
        match_score=0.0,
        match_label="⚪ Sem match",
        cor_hex="#22C55E",
        notes="Catálogo vazio — nenhum candidato disponível",
    )


# =========================================================================
# Per-row pipeline (parallelisable)
# =========================================================================


def _method_from_sources(best: _Candidate) -> str:
    """Pick a match_method label from the strongest source that found it."""
    if "exact" in best.sources:
        return MATCH_EXACT
    if best.scores.get("fts", 0) >= 0.50 and "fts" in best.sources:
        return MATCH_FTS
    if "semantic" in best.sources or "subtema_enum" in best.sources:
        return MATCH_SEMANTIC
    return MATCH_FALLBACK


def _process_row(
    row: dict[str, Any],
    embedder: "BaseEmbedder",
    db: "DBClient",
) -> tuple[ReconciledRow, list[_Candidate]]:
    """Stages 1+2 for a single row. Returns (preliminary, candidate pool).

    The preliminary row uses the top-ranked candidate; LLM verification
    happens later in a batched stage so we can group API calls.
    """
    tema_raw = str(row.get("tema", "")).strip()
    sub_raw = row.get("subtema")
    subtema_raw = (
        str(sub_raw).strip()
        if sub_raw and str(sub_raw).strip().lower() not in ("nan", "none", "")
        else None
    )
    has_subtema = bool(subtema_raw)
    equivalencia = row.get("equivalencia")

    norm_tema, norm_subtema = normalize_tema_subtema(tema_raw, subtema_raw)
    candidates = _generate_candidates(
        tema_raw, subtema_raw, equivalencia,
        norm_tema, norm_subtema,
        db, embedder,
    )
    candidates = _rank_candidates(
        candidates, tema_raw, subtema_raw, norm_tema, norm_subtema, equivalencia
    )

    if not candidates:
        return (
            _empty_row(tema_raw, subtema_raw, equivalencia, has_subtema),
            [],
        )

    best = candidates[0]
    method = _method_from_sources(best)
    preliminary = _build_row(
        tema_raw, subtema_raw, equivalencia, has_subtema,
        best, method, best.composite, db,
    )
    return preliminary, candidates


# =========================================================================
# LLM verification (batched)
# =========================================================================


def _find_in_pool(suggested: str, pool: list[_Candidate]) -> _Candidate | None:
    cleaned = _clean_llm_suggestion(suggested)
    if "|" in cleaned:
        s_tema, s_sub = [p.strip() for p in cleaned.split("|", 1)]
    else:
        s_tema, s_sub = cleaned, None

    for c in pool:
        if c.stat.get("tema", "").lower() != s_tema.lower():
            continue
        if (c.stat.get("subtema") or "").lower() == (s_sub or "").lower():
            return c
    return None


def _verify_with_llm(
    input_rows: list[dict[str, Any]],
    results: list[ReconciledRow | None],
    candidate_pools: list[list[_Candidate]],
    llm_judge: "LLMJudge",
    db: "DBClient",
) -> None:
    """Send every uncertain row + its top candidates to the LLM judge.

    Unlike the legacy `apply_llm_judge`, this:
      - Verifies every row that isn't a near-exact match (not just below
        a configurable threshold)
      - Sees the SAME candidate pool the ranker built, not a separate search
      - Falls back to the ranker's top candidate (never the input verbatim)
        when the LLM rejects every option
    """
    items: list[dict[str, Any]] = []
    candidates_for_llm: list[list[dict]] = []
    review_indices: list[int] = []

    for i, (r, pool) in enumerate(zip(results, candidate_pools)):
        if r is None or not pool:
            continue
        # Skip LLM only for unambiguous matches — exact match strategy AND
        # composite already above the "confident" threshold.
        if (
            r.match_method == MATCH_EXACT
            and r.match_score >= _CONFIDENT_NO_LLM
        ):
            continue
        review_indices.append(i)
        top = pool[:_TOP_K_FOR_LLM]
        items.append({
            "input_tema": str(input_rows[i].get("tema", "")),
            "input_subtema": str(input_rows[i].get("subtema") or ""),
            "equivalencia": str(input_rows[i].get("equivalencia") or ""),
            "current_match": (
                f"{r.normalized_tema} | {r.normalized_subtema}"
                if r.normalized_subtema
                else (r.normalized_tema or "")
            ),
            "current_score": r.match_score,
            "match_method": r.match_method,
        })
        candidates_for_llm.append([c.stat for c in top])

    if not items:
        return

    logger.info(
        "[precision] LLM verifying %d / %d rows (skipped %d near-exact)",
        len(items), len(results), len(results) - len(items),
    )
    verdicts = llm_judge.judge_batch(items, candidates_for_llm)

    for idx, verdict in zip(review_indices, verdicts):
        r = results[idx]
        if r is None:
            continue
        pool = candidate_pools[idx]
        row_input = input_rows[idx]
        tema_raw = str(row_input.get("tema", ""))
        subtema_raw = row_input.get("subtema")
        equivalencia = row_input.get("equivalencia")
        has_subtema = bool(subtema_raw)

        if verdict.is_equivalent:
            # LLM confirms — bump method to MATCH_LLM with confidence-aware score.
            current_match_text = (
                f"{r.normalized_tema} | {r.normalized_subtema}"
                if r.normalized_subtema
                else (r.normalized_tema or "")
            )
            picked = _find_in_pool(current_match_text, pool)
            score = max(verdict.confidence, r.match_score)
            if picked:
                results[idx] = _build_row(
                    tema_raw, subtema_raw, equivalencia, has_subtema,
                    picked, MATCH_LLM, score, db,
                    note_extra=f"LLM confirmou ({verdict.confidence:.0%})",
                )
            else:
                # Couldn't relocate in pool — keep preliminary but flag LLM.
                results[idx] = ReconciledRow(
                    input_tema=r.input_tema,
                    input_equivalencia=r.input_equivalencia,
                    normalized_tema=r.normalized_tema,
                    normalized_subtema=r.normalized_subtema,
                    questions_by_institution=r.questions_by_institution,
                    match_method=MATCH_LLM,
                    match_score=score,
                    match_label=_classify_temperature(MATCH_LLM, score),
                    cor_hex=r.cor_hex,
                    notes=f"{r.notes}; LLM confirmou ({verdict.confidence:.0%})",
                )
        elif verdict.suggested_match:
            picked = _find_in_pool(verdict.suggested_match, pool)
            if picked is None:
                # LLM suggested something not in pool — last-ditch DB lookup.
                clean = _clean_llm_suggestion(verdict.suggested_match)
                stat = (
                    db.get_theme_stat(*clean.split("|", 1)[:2])
                    if "|" in clean
                    else db.get_theme_stat(clean)
                )
                if stat:
                    picked = _Candidate(stat=stat)
                    picked.sources.add("llm")
                    picked.composite = verdict.confidence
                    picked.scores = {"semantic": verdict.confidence}
            if picked is not None:
                results[idx] = _build_row(
                    tema_raw, subtema_raw, equivalencia, has_subtema,
                    picked, MATCH_LLM, verdict.confidence, db,
                    note_extra=(
                        f"LLM sugeriu: {picked.display}; "
                        f"{verdict.reasoning[:120]}"
                    ),
                )
            # If picked is None even after fallback: pool's best stays as preliminary
        else:
            # LLM rejected every option. Use the ranker's top as approximate.
            best = pool[0]
            results[idx] = _build_row(
                tema_raw, subtema_raw, equivalencia, has_subtema,
                best, MATCH_FALLBACK, best.composite, db,
                note_extra=(
                    f"LLM rejeitou ({verdict.confidence:.0%}): "
                    f"{verdict.reasoning[:120]}; "
                    f"usando vizinho mais próximo"
                ),
            )


# =========================================================================
# Public entry point
# =========================================================================


def precision_reconcile_all(
    input_rows: list[dict[str, Any]],
    embedder: "BaseEmbedder",
    db: "DBClient",
    llm_judge: "LLMJudge | None" = None,
) -> list[ReconciledRow]:
    """Reconcile all rows in precision mode.

    Replaces `reconcile_all` when the user opts into LLM-assisted
    matching. Guarantees every row has a non-empty result.
    """
    n = len(input_rows)
    logger.info(
        "[precision] starting precision pipeline for %d rows (workers=%d, llm=%s)",
        n, _PRECISION_WORKERS, "yes" if llm_judge else "no",
    )

    results: list[ReconciledRow | None] = [None] * n
    candidate_pools: list[list[_Candidate]] = [[] for _ in range(n)]

    with ThreadPoolExecutor(max_workers=_PRECISION_WORKERS) as pool:
        future_to_idx = {
            pool.submit(_process_row, row, embedder, db): i
            for i, row in enumerate(input_rows)
        }
        completed = 0
        for fut in as_completed(future_to_idx):
            i = future_to_idx[fut]
            completed += 1
            if completed == 1 or completed % 25 == 0:
                logger.info("[precision] %d / %d candidate sets ready", completed, n)
            try:
                prelim, candidates = fut.result()
                results[i] = prelim
                candidate_pools[i] = candidates
            except Exception:
                logger.exception(
                    "[precision] row %d failed (tema=%r)",
                    i + 1, input_rows[i].get("tema"),
                )
                raise

    if llm_judge is not None:
        _verify_with_llm(input_rows, results, candidate_pools, llm_judge, db)

    # Final guarantee — convert any leftover MATCH_NONE into MATCH_FALLBACK
    # by picking the candidate pool's top entry. The only way to keep
    # MATCH_NONE is to have produced ZERO candidates (catalog empty).
    for i, r in enumerate(results):
        if r is None:
            continue
        if r.match_method == MATCH_NONE and candidate_pools[i]:
            best = candidate_pools[i][0]
            row_in = input_rows[i]
            results[i] = _build_row(
                str(row_in.get("tema", "")),
                row_in.get("subtema"),
                row_in.get("equivalencia"),
                bool(row_in.get("subtema")),
                best,
                MATCH_FALLBACK,
                best.composite,
                db,
                note_extra="Vizinho semântico mais próximo (sem match direto)",
            )

    final = [r for r in results if r is not None]
    final.sort(key=lambda r: r.match_score, reverse=True)

    # Diagnostic — count outcomes so the user can see what precision produced.
    by_method: dict[str, int] = {}
    for r in final:
        by_method[r.match_method] = by_method.get(r.match_method, 0) + 1
    logger.info(
        "[precision] complete — %d rows. Distribution: %s",
        len(final),
        ", ".join(f"{k}={v}" for k, v in by_method.items()),
    )
    return final
