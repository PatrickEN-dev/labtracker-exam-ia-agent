"""In-memory index over theme_stats.

Drop-in replacement for the read-only methods of ThemeStatsRepository used by
the matching pipeline. Replaces ~10 DB round-trips per row with O(1) hash
lookups and vectorised cosine similarity in NumPy.

Why this matters: the original cascade (exact → FTS → semantic) issued a
network call for every step. With this catalog the only DB call left during
matching is the original Postgres FTS (`find_best_fts`) — and even that is
short-circuited by the in-memory exact map for the common case.

Cosine + ts_rank approximation is done in NumPy with the same alpha/beta
weights as the SQL `semantic_search_theme_stats` function, so ranking stays
comparable to the previous implementation.
"""

from __future__ import annotations

import math
import re
import threading
import unicodedata
from typing import TYPE_CHECKING

import numpy as np

from src.utils.logging import logger

if TYPE_CHECKING:
    from src.db.repositories.theme_stats import ThemeStatsRepository


_TOKEN_RE = re.compile(r"[\wÀ-ÿ]+", flags=re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(c for c in nfkd if not unicodedata.combining(c))
    return _TOKEN_RE.findall(stripped)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class ThemeStatsCatalog:
    """Read-only in-memory index over `theme_stats` + `theme_stats_all`.

    Why both tables: in the original DB schema `theme_stats_all` is the
    canonical aggregated table (one row per institution × tema/subtema; ~7.5k
    rows across all 27 institutions) while `theme_stats` is the smaller
    incrementally-ingested table that also carries the embedding vectors used
    by semantic search.

    Each method picks the right source the way the original `DBClient` did:
      - exact/FTS/semantic match     → theme_stats (has embeddings)
      - question counts (`get_questions_by_institution`) → theme_stats_all
        (canonical, complete coverage), with theme_stats as fallback
      - reverse coverage list (`get_all_theme_stats`) → theme_stats_all

    A `fallback_repo` reference (the original ThemeStatsRepository) is kept
    so the FTS path can fall through to Postgres `ts_rank_cd` for queries
    where the in-memory token-IDF approximation misses Portuguese stems.
    """

    def __init__(
        self,
        rows: list[dict],
        embeddings: np.ndarray | None,
        *,
        theme_stats_all_rows: list[dict] | None = None,
        fallback_repo=None,
    ) -> None:
        self._rows = rows
        self._embeddings = embeddings  # (N, dim) normalised, or None
        # Track which rows have valid embeddings so we can filter the matmul output.
        self._has_embedding = np.array(
            [bool(r.get("embedding") is not None) for r in rows], dtype=bool
        )
        self._fallback = fallback_repo  # for DB FTS fallback (stem-aware)

        # Exact lookup: (tema_lower, subtema_lower_or_None, institution_or_None)
        self._exact: dict[tuple[str, str | None, str | None], dict] = {}
        # (tema_lower, subtema_lower_or_None) ignoring institution — first row wins
        self._exact_any_inst: dict[tuple[str, str | None], dict] = {}
        # tema_lower → subtema-level rows
        self._subtemas_by_tema: dict[str, list[dict]] = {}
        # (tema_lower, subtema_lower_or_None) → {institution: count} from theme_stats
        self._inst_counts: dict[tuple[str, str | None], dict[str, int]] = {}
        # Same shape, from theme_stats_all (preferred source)
        self._inst_counts_all: dict[tuple[str, str | None], dict[str, int]] = {}
        # Aggregated rows for reverse-coverage from theme_stats
        self._all_aggregated: list[dict] = []
        # Same, but from theme_stats_all (preferred when populated)
        self._all_aggregated_all: list[dict] = []
        # Pre-tokenised text for FTS-approximate scoring (theme_stats only — those
        # are the rows the matcher cascade matches against)
        self._tokens: list[set[str]] = []
        self._idf: dict[str, float] = {}

        self._build_indexes()
        if theme_stats_all_rows:
            self._build_aggregated_from_all(theme_stats_all_rows)

    # ------------------------------------------------------------------ build

    @classmethod
    def build(
        cls,
        repo: "ThemeStatsRepository",
    ) -> "ThemeStatsCatalog":
        """Load both DB tables into memory.

        Critical: pulls from BOTH `theme_stats` (which has embeddings, used for
        matching) and `theme_stats_all` (canonical aggregated counts used for
        institution columns in the Excel). Loading only `theme_stats` would
        produce spreadsheets where 26 of the 27 institution columns show 0 —
        which is exactly the regression this method exists to prevent.
        """
        with repo._conn.lock():
            cursor = repo._conn.conn.execute(
                """
                SELECT id, institution, ranking, category, tema, subtema,
                       percentage, num_questions, cor, cor_hex, embedding
                FROM theme_stats
                """
            )
            raw = cursor.fetchall()

        rows = []
        vectors: list[list[float]] = []
        dim: int | None = None
        for r in raw:
            row = dict(r)
            emb = row.get("embedding")
            parsed_vec: list[float] | None = None
            if emb is not None:
                try:
                    parsed_vec = _parse_pgvector(emb)
                    if dim is None:
                        dim = len(parsed_vec)
                except (ValueError, TypeError):
                    parsed_vec = None
            row["embedding"] = parsed_vec
            rows.append(row)
            if parsed_vec is not None:
                vectors.append(parsed_vec)
            else:
                vectors.append([0.0] * (dim or 1))

        embeddings = (
            _normalize_rows(np.asarray(vectors, dtype=np.float32))
            if vectors and dim is not None
            else None
        )

        # Also load the canonical theme_stats_all table. Wrapped in try/except
        # because some environments may not have run the table migration yet.
        theme_stats_all_rows: list[dict] = []
        try:
            with repo._conn.lock():
                tsa_cursor = repo._conn.conn.execute(
                    """
                    SELECT institution, ranking, category, tema, subtema,
                           percentage, num_questions, cor, cor_hex
                    FROM theme_stats_all
                    """
                )
                theme_stats_all_rows = [dict(r) for r in tsa_cursor.fetchall()]
        except Exception as exc:  # noqa: BLE001 — gracefully degrade
            logger.warning(
                "[catalog] theme_stats_all not loaded (%s) — institution "
                "counts will use theme_stats only and may be incomplete",
                exc,
            )

        logger.info(
            "[catalog] built in-memory index: theme_stats=%d (dim=%s), theme_stats_all=%d",
            len(rows),
            dim,
            len(theme_stats_all_rows),
        )
        return cls(
            rows,
            embeddings,
            theme_stats_all_rows=theme_stats_all_rows,
            fallback_repo=repo,
        )

    def _build_aggregated_from_all(self, rows: list[dict]) -> None:
        """Populate the theme_stats_all-derived indexes.

        These take precedence over the theme_stats-derived ones in
        `get_questions_by_institution` and `get_all_theme_stats` because
        theme_stats_all is the canonical source for per-institution counts.
        """
        agg: dict[tuple[str, str | None], dict] = {}
        for row in rows:
            tema = row.get("tema") or ""
            subtema = row.get("subtema") or None
            inst = row.get("institution")
            if not tema or not inst:
                continue
            key = (tema.lower(), (subtema or "").lower() or None)
            num_q = int(row.get("num_questions") or 0)

            counts = self._inst_counts_all.setdefault(key, {})
            counts[inst] = counts.get(inst, 0) + num_q

            bucket = agg.setdefault(
                key,
                {
                    "tema": tema,
                    "subtema": subtema,
                    "num_questions": 0,
                    "cor_hex": row.get("cor_hex") or "#22C55E",
                },
            )
            bucket["num_questions"] += num_q

        self._all_aggregated_all = sorted(
            agg.values(), key=lambda r: r["num_questions"], reverse=True
        )

    def _build_indexes(self) -> None:
        df: dict[str, int] = {}
        for i, row in enumerate(self._rows):
            tema = (row.get("tema") or "").lower()
            subtema_raw = row.get("subtema")
            subtema = subtema_raw.lower() if subtema_raw else None
            inst = row.get("institution")

            key_full = (tema, subtema, inst)
            self._exact[key_full] = row

            key_any = (tema, subtema)
            self._exact_any_inst.setdefault(key_any, row)

            if subtema is not None:
                self._subtemas_by_tema.setdefault(tema, []).append(row)

            # Tokenise tema + subtema for FTS-like scoring
            text = " ".join(filter(None, [row.get("tema"), row.get("subtema")]))
            tokens = set(_tokenize(text))
            self._tokens.append(tokens)
            for t in tokens:
                df[t] = df.get(t, 0) + 1

        # Subtema lists ordered by num_questions desc
        for tema_lower, subtemas in self._subtemas_by_tema.items():
            subtemas.sort(key=lambda r: r.get("num_questions", 0) or 0, reverse=True)

        # Compute IDF for token-based FTS approximation
        n = max(len(self._rows), 1)
        self._idf = {
            t: math.log((n + 1) / (df_t + 1)) + 1.0 for t, df_t in df.items()
        }

        # Aggregate by (tema, subtema) across institutions
        agg: dict[tuple[str, str | None], dict] = {}
        for row in self._rows:
            tema = row.get("tema") or ""
            subtema_raw = row.get("subtema")
            subtema = subtema_raw or None
            key = (tema.lower(), (subtema or "").lower() or None)
            bucket = agg.setdefault(
                key,
                {
                    "tema": tema,
                    "subtema": subtema,
                    "num_questions": 0,
                    "cor_hex": row.get("cor_hex") or "#22C55E",
                },
            )
            bucket["num_questions"] += int(row.get("num_questions") or 0)
            counts = self._inst_counts.setdefault(key, {})
            counts[row["institution"]] = counts.get(row["institution"], 0) + int(
                row.get("num_questions") or 0
            )
        self._all_aggregated = sorted(
            agg.values(), key=lambda r: r["num_questions"], reverse=True
        )

    # -------------------------------------------------------- public API

    def get_theme_stat(
        self,
        tema: str,
        subtema: str | None = None,
        institution: str | None = None,
    ) -> dict | None:
        key_lower = (tema.lower(), (subtema or "").lower() or None)
        if institution is not None:
            return self._exact.get((*key_lower, institution))
        return self._exact_any_inst.get(key_lower)

    def get_subtemas_for_tema(
        self, tema: str, institution: str | None = None
    ) -> list[dict]:
        subtemas = self._subtemas_by_tema.get(tema.lower(), [])
        if institution is None:
            return subtemas
        return [s for s in subtemas if s.get("institution") == institution]

    def get_questions_by_institution(
        self, tema: str, subtema: str | None = None
    ) -> dict[str, int]:
        """{institution: num_questions} for the given tema/subtema.

        Source order matches the original DBClient implementation:
          1. theme_stats_all — canonical, covers all 27 institutions
          2. theme_stats — fallback when theme_stats_all hasn't been loaded
             or doesn't have the row
          3. Token-overlap on theme_stats — catches name variations like
             "AVC" vs "Acidente vascular cerebral"

        Returning only theme_stats data (as an earlier revision did) would
        zero out 26 of 27 institution columns in the output Excel — that is
        the regression this method is shaped to avoid.
        """
        key = (tema.lower(), (subtema or "").lower() or None)

        # 1. Canonical aggregated table (preferred)
        direct = self._inst_counts_all.get(key)
        if direct:
            return dict(direct)

        # 2. Fallback to theme_stats — useful when theme_stats_all is empty
        direct = self._inst_counts.get(key)
        if direct:
            return dict(direct)

        # 3. Token-overlap fallback — scans theme_stats_all if available,
        # otherwise theme_stats.
        q_tokens = set(_tokenize(tema))
        if subtema:
            q_tokens |= set(_tokenize(subtema))
        if not q_tokens:
            return {}

        threshold = max(1, len(q_tokens) // 2)
        has_subtema = subtema is not None

        # Prefer aggregated index — iterates the canonical table when present
        scan_source: list[tuple[set[str], dict]] = []
        if self._inst_counts_all:
            # Build a one-time tokenisation of theme_stats_all keys
            if not hasattr(self, "_tokens_all"):
                self._tokens_all = [
                    (set(_tokenize(t + " " + (s or ""))),
                     {"tema": t, "subtema": s})
                    for (t, s) in self._inst_counts_all.keys()
                ]
            scan_source = self._tokens_all  # type: ignore[assignment]

        result: dict[str, int] = {}
        if scan_source:
            for doc_tokens, meta in scan_source:
                if has_subtema and meta["subtema"] is None:
                    continue
                if not has_subtema and meta["subtema"] is not None:
                    continue
                if len(q_tokens & doc_tokens) < threshold:
                    continue
                key2 = (meta["tema"], meta["subtema"])
                for inst, n in self._inst_counts_all.get(key2, {}).items():
                    result[inst] = result.get(inst, 0) + n
            if result:
                return result

        # Final fallback: scan theme_stats rows
        for i, doc_tokens in enumerate(self._tokens):
            if not doc_tokens:
                continue
            row = self._rows[i]
            if has_subtema and not row.get("subtema"):
                continue
            if not has_subtema and row.get("subtema"):
                continue
            shared = q_tokens & doc_tokens
            if len(shared) < threshold:
                continue
            inst = row["institution"]
            result[inst] = result.get(inst, 0) + int(row.get("num_questions") or 0)

        return result

    def get_all_theme_stats(self) -> list[dict]:
        """Aggregated (tema, subtema) list, preferring theme_stats_all.

        Matches the original DBClient priority: theme_stats_all (canonical
        across institutions) → theme_stats (fallback when the canonical
        table is empty).
        """
        if self._all_aggregated_all:
            return list(self._all_aggregated_all)
        return list(self._all_aggregated)

    def find_best_theme_stat(
        self, query: str, institution: str | None = None
    ) -> dict | None:
        """Exact-first, then token-overlap, then DB FTS as fallback.

        The in-memory token-IDF approximation is fast but does not handle
        Portuguese stems the way `to_tsvector('portuguese', ...)` does — so
        "infecções" ≠ "infecção" in this layer. When the in-memory pass
        finds nothing, we fall through to the original Postgres FTS via the
        `fallback_repo` reference. This preserves the stem-aware matching
        the legacy DBClient provided.
        """
        if "|" in query:
            parts = [p.strip() for p in query.split("|", 1)]
            exact = self.get_theme_stat(parts[0], parts[1], institution)
            if exact:
                return exact

        exact = self.get_theme_stat(query, None, institution)
        if exact:
            return exact

        q_tokens = set(_tokenize(query))
        if q_tokens:
            best_score = 0.0
            best_idx = -1
            for i, doc_tokens in enumerate(self._tokens):
                if not doc_tokens:
                    continue
                if (
                    institution is not None
                    and self._rows[i].get("institution") != institution
                ):
                    continue
                shared = q_tokens & doc_tokens
                if not shared:
                    continue
                score = sum(self._idf.get(t, 0.0) for t in shared)
                score /= max(len(q_tokens), 1)
                # Brevity boost — shorter docs with same overlap are stronger
                score *= 1.0 + 1.0 / max(len(doc_tokens), 1)
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx >= 0:
                return self._rows[best_idx]

        # In-memory FTS missed — try Postgres FTS for stem-aware matches.
        if self._fallback is not None:
            try:
                return self._fallback.find_best_fts(query, institution)
            except Exception as exc:  # noqa: BLE001 — fallback is best-effort
                logger.debug("[catalog] DB FTS fallback failed: %s", exc)
        return None

    # --- repository-compatible aliases (so this can be installed as
    # db.theme_stats during a reconcile via DBClient.use_theme_stats) ---

    def get_exact(
        self,
        tema: str,
        subtema: str | None = None,
        institution: str | None = None,
    ) -> dict | None:
        return self.get_theme_stat(tema, subtema, institution)

    def find_best_fts(
        self, query: str, institution: str | None = None
    ) -> dict | None:
        return self.find_best_theme_stat(query, institution)

    def get_all(self) -> list[dict]:
        return self.get_all_theme_stats()

    def semantic_search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.7,
        beta: float = 0.3,
    ) -> list[dict]:
        return self.semantic_search_theme_stats(
            query_embedding, query_text, top_k, alpha, beta
        )

    def clear_cache(self) -> None:
        # The catalog is immutable per reconcile; nothing to clear.
        pass

    # ------------------------------------------------------------------

    def semantic_search_theme_stats(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.7,
        beta: float = 0.3,
    ) -> list[dict]:
        if self._embeddings is None or not query_embedding:
            return []

        vec = np.asarray(query_embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return []
        vec = vec / norm

        sims = self._embeddings @ vec  # (N,)
        sims = np.where(self._has_embedding, sims, -np.inf)

        # FTS-approximate score per row, normalised to [0, 1]
        q_tokens = set(_tokenize(query_text))
        if q_tokens:
            fts_scores = np.zeros(len(self._rows), dtype=np.float32)
            for i, doc_tokens in enumerate(self._tokens):
                if not doc_tokens:
                    continue
                shared = q_tokens & doc_tokens
                if not shared:
                    continue
                score = sum(self._idf.get(t, 0.0) for t in shared) / max(
                    len(q_tokens), 1
                )
                fts_scores[i] = score
            # Squash to [0, 1]
            max_score = fts_scores.max() if fts_scores.size else 0.0
            if max_score > 0:
                fts_scores = fts_scores / max_score
        else:
            fts_scores = np.zeros(len(self._rows), dtype=np.float32)

        hybrid = alpha * sims + beta * fts_scores
        # NaN safety: rows without an embedding are -inf above; preserve
        hybrid = np.where(self._has_embedding, hybrid, -np.inf)

        k = min(top_k * 3, len(self._rows))
        if k <= 0:
            return []
        top_idx = np.argpartition(-hybrid, kth=k - 1)[:k]
        # Sort top_k properly
        top_idx = top_idx[np.argsort(-hybrid[top_idx])][:top_k]

        results: list[dict] = []
        for idx in top_idx:
            score = float(hybrid[idx])
            if not np.isfinite(score) or score <= 0:
                continue
            row = dict(self._rows[idx])
            row.pop("embedding", None)
            row["similarity"] = float(sims[idx])
            row["fts_score"] = float(fts_scores[idx])
            row["hybrid_score"] = score
            results.append(row)
        return results


_VECTOR_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _parse_pgvector(value) -> list[float]:
    """psycopg returns pgvector as `str` like '[0.1,0.2,...]' (or sometimes
    a list, depending on driver version). Normalise to list[float].
    """
    if isinstance(value, list):
        return [float(x) for x in value]
    if isinstance(value, str):
        return [float(m.group(0)) for m in _VECTOR_RE.finditer(value)]
    raise TypeError(f"unsupported pgvector type: {type(value)!r}")
