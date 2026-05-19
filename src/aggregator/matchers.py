"""Tema and subtema matching strategies.

The cascade is **equivalência → exact → FTS → semantic**, in that order:

  1. **Equivalência** is the user's own pointer to the canonical name in the
     DB. When it exists we trust it as a near-exact signal — trying it as a
     direct DB lookup first short-circuits the whole pipeline for the
     happy path.
  2. **Exact match** on tema / tema+subtema.
  3. **Full-text search** ranked by the engine's own score (ts_rank, or a
     token-IDF approximation when the catalog is in-memory).
  4. **Semantic search** using vector similarity, with three meaningful
     query variants (tema, tema+subtema, subtema) — never word-prefix
     slicing, which produced near-noise queries before.

`db` here may be either the real DBClient or — during a reconcile — a
DBClient with an in-memory ThemeStatsCatalog swapped in. Both expose the
same `get_theme_stat`, `find_best_theme_stat`, `semantic_search_theme_stats`
methods so the code path stays identical.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.normalize.normalizer import classify_color, known_abbreviations
from src.utils.logging import logger

if TYPE_CHECKING:
    from src.db.client import DBClient
    from src.embeddings.embedder import BaseEmbedder

from src.aggregator.models import (
    MATCH_EXACT,
    MATCH_FTS,
    MATCH_NONE,
    MATCH_SEMANTIC,
    MIN_ACCEPTABLE_SCORE,
    MatchInfo,
    ReconciledRow,
    _classify_temperature,
)

# FTS confidence — when a row comes from FTS we trust ts_rank_cd if it is
# present, otherwise fall back to these calibrated floors so the cascade
# stays comparable to the original.
_FTS_BASELINE = 0.72
_FTS_FLOOR = 0.55


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _calibrated_fts_score(stat: dict, fallback: float) -> float:
    """Convert ts_rank_cd into our [0,1] confidence band.

    The DB's ts_rank_cd is bounded by [0, 1] but heavily skewed toward zero;
    we use a logistic squash that gives 0.72 at rank ≈ 0.05 (typical hit)
    and approaches 1.0 only for very rare-token matches. Falls back to a
    calibrated baseline when the engine didn't expose the rank.
    """
    raw = stat.get("fts_score")
    if raw is None:
        return fallback
    try:
        rank = float(raw)
    except (TypeError, ValueError):
        return fallback
    if rank <= 0:
        return fallback
    # Logistic squash centred on 0.05 (a typical ts_rank_cd "good" value)
    import math

    squashed = 1.0 / (1.0 + math.exp(-(rank - 0.05) * 30.0))
    return max(_FTS_FLOOR, min(0.95, squashed))


def _parse_equivalencia(equivalencia: str | None) -> tuple[str, str | None] | None:
    """Return (tema, subtema_or_None) when equivalencia is a clean pointer."""
    if not equivalencia:
        return None
    text = str(equivalencia).strip()
    if not text or text.lower() in ("nan", "none"):
        return None
    if "|" in text:
        parts = [p.strip() for p in text.split("|", 1)]
        tema = parts[0]
        subtema = parts[1] if len(parts) > 1 and parts[1] else None
        return tema, subtema
    return text, None


def _semantic_variants(
    *parts: str | None, anchor: str | None = None
) -> list[str]:
    """Build a small, focused set of semantic queries.

    Drops the old word-prefix slicing (`words[i:]`) which produced
    near-noise queries like a single trailing word. Instead we keep:
      - the full anchored query (anchor + parts)
      - parts individually
      - dedup, strip empties
    Order matters: earlier entries are tried first and the cascade can
    short-circuit on a strong hit.
    """
    seen: set[str] = set()
    out: list[str] = []

    def _add(text: str | None) -> None:
        if not text:
            return
        cleaned = " ".join(text.split())
        if not cleaned or cleaned.lower() in ("nan", "none"):
            return
        if cleaned.lower() in seen:
            return
        seen.add(cleaned.lower())
        out.append(cleaned)

    if anchor:
        full = " ".join(p for p in (anchor, *parts) if p)
        _add(full)
    for p in parts:
        _add(p)
    if anchor and not parts:
        _add(anchor)
    return out


# ---------------------------------------------------------------------------
# Step 1 – Resolve TEMA (tema vs tema)
# ---------------------------------------------------------------------------


def resolve_tema(
    tema_raw: str,
    norm_tema: str,
    candidate_tema: str | None,
    equivalencia: str | None,
    db: DBClient,
    embedder: BaseEmbedder | None = None,
) -> tuple[str | None, MatchInfo]:
    """Resolve the canonical tema for an input row.

    Order: equivalência → exact → FTS → semantic. Returns
    `(resolved_tema, MatchInfo)`. When all strategies fail we return
    `(None, MatchInfo())`.
    """
    # 0. Equivalência first — user-provided pointer to the canonical name.
    eq = _parse_equivalencia(equivalencia)
    if eq is not None:
        eq_tema, eq_subtema = eq
        # Try exact match on the equivalencia tema itself.
        if db.get_theme_stat(eq_tema, None) or db.get_subtemas_for_tema(eq_tema):
            logger.debug("[resolve_tema] equivalência exact: '%s'", eq_tema)
            return eq_tema, MatchInfo(
                MATCH_EXACT, 1.0, _classify_temperature(MATCH_EXACT, 1.0)
            )
        # FTS on the FULL equivalencia text (carries more user context than
        # tema alone). find_best_theme_stat handles the pipe split internally,
        # so passing "Tema | Subtema" gives a stronger query than just the tema.
        full_eq_text = (
            f"{eq_tema} | {eq_subtema}" if eq_subtema else eq_tema
        )
        stat = db.find_best_theme_stat(full_eq_text)
        if stat:
            resolved = stat.get("tema", "")
            score = _calibrated_fts_score(stat, _FTS_BASELINE + 0.08)
            logger.debug(
                "[resolve_tema] equivalência FTS: '%s' (score=%.2f)", resolved, score
            )
            return resolved, MatchInfo(
                MATCH_FTS, score, _classify_temperature(MATCH_FTS, score)
            )

    # 1. Exact match — try each candidate tema text we have, plus any
    # abbreviations that expand to the normalised tema. Catches the case
    # where the user typed the full form but the DB only has the abbrev
    # (e.g. user types "Hipertensão arterial sistêmica", DB has "HAS").
    exact_candidates: list[str] = []
    for t in (candidate_tema, norm_tema, tema_raw):
        if t and t not in exact_candidates:
            exact_candidates.append(t)
    for full_form in (norm_tema, tema_raw):
        for abbr in known_abbreviations(full_form or ""):
            if abbr not in exact_candidates:
                exact_candidates.append(abbr)

    for t in exact_candidates:
        if db.get_theme_stat(t, None) or db.get_subtemas_for_tema(t):
            logger.debug("[resolve_tema] exact tema='%s'", t)
            return t, MatchInfo(
                MATCH_EXACT, 1.0, _classify_temperature(MATCH_EXACT, 1.0)
            )

    # 2. FTS fallback.
    fts_inputs = [tema_raw, norm_tema]
    for i, q in enumerate(fts_inputs):
        if not q:
            continue
        stat = db.find_best_theme_stat(q)
        if stat:
            resolved = stat.get("tema", "")
            fallback = _FTS_BASELINE - (i * 0.05)
            score = _calibrated_fts_score(stat, fallback)
            logger.debug(
                "[resolve_tema] FTS: '%s' (query='%s' score=%.2f)",
                resolved,
                q[:50],
                score,
            )
            return resolved, MatchInfo(
                MATCH_FTS, score, _classify_temperature(MATCH_FTS, score)
            )

    # 3. Semantic fallback.
    if embedder:
        resolved, score = _semantic_resolve_tema(
            tema_raw, norm_tema, equivalencia, db, embedder
        )
        if resolved:
            logger.debug(
                "[resolve_tema] semantic: '%s' (score=%.3f)", resolved, score
            )
            return resolved, MatchInfo(
                MATCH_SEMANTIC, score, _classify_temperature(MATCH_SEMANTIC, score)
            )

    logger.debug("[resolve_tema] no match for tema_raw='%s'", tema_raw[:50])
    return None, MatchInfo()


def _semantic_resolve_tema(
    tema_raw: str,
    norm_tema: str,
    equivalencia: str | None,
    db: DBClient,
    embedder: BaseEmbedder,
    threshold: float = 0.55,
) -> tuple[str | None, float]:
    """Semantic search using a small focused query set.

    Variants tried, in order:
      - normalised tema (most likely to match the DB vocabulary)
      - equivalencia (user's pointer; carries domain info)
      - raw tema (last resort, preserves user spelling)
    The pre-warmed embedder cache makes embed_batch effectively free.
    """
    eq = _parse_equivalencia(equivalencia)
    eq_text = " ".join(filter(None, [eq[0], eq[1]])) if eq else None
    queries = _semantic_variants(norm_tema, eq_text, tema_raw)
    if not queries:
        return None, 0.0

    embeddings = embedder.embed_batch(queries)
    best_tema: str | None = None
    best_score = 0.0

    for q, emb in zip(queries, embeddings):
        results = db.semantic_search_theme_stats(
            query_embedding=emb,
            query_text=q,
            top_k=7,
        )
        if results:
            score = results[0].get("hybrid_score", 0) or 0
            if score > best_score:
                best_tema = results[0]["tema"]
                best_score = score
                if best_score >= MIN_ACCEPTABLE_SCORE:
                    break

    if best_score >= threshold:
        return best_tema, best_score
    return None, 0.0


# ---------------------------------------------------------------------------
# Step 2a – Tema-only: find tema-level stat
# ---------------------------------------------------------------------------


def find_stat_tema_only(resolved_tema: str, db: DBClient) -> tuple[dict | None, int]:
    """Return (stat, num_questions) for the tema-level row (subtema IS NULL).

    No cross-level fallback: tema-level input only matches tema-level rows.
    """
    stat = db.get_theme_stat(resolved_tema, None)
    if stat:
        return stat, stat["num_questions"]
    return None, 0


# ---------------------------------------------------------------------------
# Step 2b – Tema+subtema: find subtema-level stat under resolved tema
# ---------------------------------------------------------------------------


def find_stat_with_subtema(
    resolved_tema: str,
    subtema_raw: str,
    norm_subtema: str | None,
    candidate_subtema: str | None,
    db: DBClient,
    embedder: BaseEmbedder | None = None,
    equivalencia: str | None = None,
) -> tuple[dict | None, MatchInfo]:
    """Match subtema under an already-resolved tema."""
    # 0. Equivalência with a subtema chunk → direct exact lookup.
    eq = _parse_equivalencia(equivalencia)
    if eq is not None and eq[1]:
        stat = db.get_theme_stat(resolved_tema, eq[1])
        if stat:
            return stat, MatchInfo(
                MATCH_EXACT, 1.0, _classify_temperature(MATCH_EXACT, 1.0)
            )

    # 1. Exact match.
    for sub in [candidate_subtema, norm_subtema, subtema_raw]:
        if not sub:
            continue
        stat = db.get_theme_stat(resolved_tema, sub)
        if stat:
            return stat, MatchInfo(
                MATCH_EXACT, 1.0, _classify_temperature(MATCH_EXACT, 1.0)
            )

    # 2. FTS — restricted to results that share the resolved tema.
    fts_inputs = [subtema_raw, norm_subtema]
    for i, sub in enumerate(fts_inputs):
        if not sub:
            continue
        stat = db.find_best_theme_stat(f"{resolved_tema} | {sub}")
        if stat and stat.get("tema", "").lower() == resolved_tema.lower():
            fallback = _FTS_BASELINE - (i * 0.05)
            score = _calibrated_fts_score(stat, fallback)
            return stat, MatchInfo(
                MATCH_FTS, score, _classify_temperature(MATCH_FTS, score)
            )

    # 3. Semantic — anchor on resolved_tema, vary the subtema-side text.
    if embedder and subtema_raw:
        norm_sub_clean = norm_subtema if norm_subtema != subtema_raw else None
        queries = _semantic_variants(
            subtema_raw, norm_sub_clean, anchor=resolved_tema
        )
        if not queries:
            return None, MatchInfo()

        embeddings = embedder.embed_batch(queries)
        best_result: dict | None = None
        best_score = 0.0
        for q, emb in zip(queries, embeddings):
            results = db.semantic_search_theme_stats(
                query_embedding=emb,
                query_text=q,
                top_k=5,
            )
            for r in results:
                if (
                    r.get("tema", "").lower() == resolved_tema.lower()
                    and r.get("subtema")
                ):
                    score = r.get("hybrid_score", 0) or 0
                    if score > best_score and score >= 0.55:
                        best_result = r
                        best_score = score
            if best_score >= MIN_ACCEPTABLE_SCORE:
                break

        if best_result:
            return best_result, MatchInfo(
                MATCH_SEMANTIC,
                best_score,
                _classify_temperature(MATCH_SEMANTIC, best_score),
            )

    return None, MatchInfo()


# ---------------------------------------------------------------------------
# Retry low-score rows with variant queries
# ---------------------------------------------------------------------------


def retry_low_score(
    row: dict,
    original: ReconciledRow,
    embedder: BaseEmbedder,
    db: DBClient,
) -> ReconciledRow | None:
    """Aggressive retry for rows whose initial score is below threshold.

    Tries (in order):
      - exact match on equivalência (free upgrade when user pointed correctly)
      - FTS variants
      - broader semantic search with top_k=7
    Returns a new ReconciledRow only when the score strictly improved.
    """
    tema_raw = str(row.get("tema", "")).strip()
    subtema_raw = row.get("subtema")
    equivalencia = row.get("equivalencia")
    has_subtema = subtema_raw and str(subtema_raw).strip().lower() != "nan"

    # --- Strategy 0: equivalência exact lookup (free hit) ---
    eq = _parse_equivalencia(equivalencia)
    if eq is not None:
        eq_tema, eq_sub = eq
        if eq_sub and has_subtema:
            stat = db.get_theme_stat(eq_tema, eq_sub)
            if stat:
                return _build_reconciled_row(
                    tema_raw, subtema_raw, equivalencia, has_subtema,
                    stat, MATCH_EXACT, 1.0, db,
                    note=f"Retry via equivalência exata: {eq_tema} | {eq_sub}",
                )
        elif not has_subtema:
            stat = db.get_theme_stat(eq_tema, None)
            if stat:
                return _build_reconciled_row(
                    tema_raw, subtema_raw, equivalencia, has_subtema,
                    stat, MATCH_EXACT, 1.0, db,
                    note=f"Retry via equivalência exata: {eq_tema}",
                )

    # --- Build variant list for FTS + semantic ---
    variants: list[str] = []
    if eq is not None:
        eq_text = " | ".join(filter(None, eq))
        variants.append(eq_text)
        if eq[1]:
            variants.append(eq[1])
        variants.append(eq[0])

    if has_subtema:
        sub = str(subtema_raw).strip()
        variants.append(f"{tema_raw} {sub}")
        variants.append(sub)
    if tema_raw and tema_raw not in variants:
        variants.append(tema_raw)

    # Dedup preserving order
    seen: set[str] = set()
    variants = [v for v in variants if v and not (v.lower() in seen or seen.add(v.lower()))]
    if not variants:
        return None

    # --- Strategy 1: Semantic search ---
    embeddings = embedder.embed_batch(variants)

    best_tema: str | None = None
    best_subtema: str | None = None
    best_score = original.match_score
    best_query: str | None = None

    for query, emb in zip(variants, embeddings):
        results = db.semantic_search_theme_stats(
            query_embedding=emb,
            query_text=query,
            top_k=7,
        )
        for r in results:
            score = r.get("hybrid_score", 0) or 0
            if has_subtema and not r.get("subtema"):
                continue
            if not has_subtema and r.get("subtema"):
                continue
            if score > best_score:
                best_score = score
                best_tema = r["tema"]
                best_subtema = r.get("subtema")
                best_query = query
        if best_score >= MIN_ACCEPTABLE_SCORE:
            break

    # --- Strategy 2: FTS ---
    if best_score < MIN_ACCEPTABLE_SCORE:
        for v in variants:
            stat = db.find_best_theme_stat(v)
            if not stat:
                continue
            if has_subtema and not stat.get("subtema"):
                continue
            if not has_subtema and stat.get("subtema"):
                continue
            fts_score = _calibrated_fts_score(stat, 0.65)
            if fts_score > best_score:
                best_score = fts_score
                best_tema = stat["tema"]
                best_subtema = stat.get("subtema")
                best_query = f"FTS: {v}"
            if best_score >= MIN_ACCEPTABLE_SCORE:
                break

    if not best_tema or best_score <= original.match_score:
        return None

    # Find the actual stat at the matched level.
    stat = None
    if has_subtema and best_subtema:
        stat = db.get_theme_stat(best_tema, best_subtema)
    elif not has_subtema:
        stat, _ = find_stat_tema_only(best_tema, db)
    if not stat:
        return None

    return _build_reconciled_row(
        tema_raw, subtema_raw, equivalencia, has_subtema,
        stat, MATCH_SEMANTIC, best_score, db,
        note=f"Retry via '{(best_query or '')[:50]}'; "
        f"Fonte: {stat.get('institution', 'N/A')}",
    )


def _build_reconciled_row(
    tema_raw: str,
    subtema_raw: str | None,
    equivalencia: str | None,
    has_subtema: bool,
    stat: dict,
    method: str,
    score: float,
    db: DBClient,
    *,
    note: str,
) -> ReconciledRow:
    """Shared builder so retry strategies stay DRY."""
    qbi = db.get_questions_by_institution(stat["tema"], stat.get("subtema"))
    total_q = sum(qbi.values()) if qbi else 0
    _, cor_hex = classify_color(total_q)
    info = MatchInfo(method, score, _classify_temperature(method, score))
    input_display = f"{tema_raw} | {subtema_raw}" if has_subtema else tema_raw

    return ReconciledRow(
        input_tema=input_display,
        input_equivalencia=equivalencia,
        normalized_tema=stat["tema"],
        normalized_subtema=stat.get("subtema"),
        questions_by_institution=qbi,
        match_method=info.method,
        match_score=info.score,
        match_label=info.label,
        cor_hex=cor_hex,
        notes=note,
    )
