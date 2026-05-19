"""Repository for theme_stats (and the theme_stats_all view).

Owns reads/writes for medical theme statistics, plus the per-row caches used
in the reconciliation pipeline (exact-tema, FTS, semantic search, etc.).
"""

from __future__ import annotations

from typing import Any

from src.db.connection import ConnectionManager
from src.utils.logging import logger


class ThemeStatsRepository:
    def __init__(self, conn: ConnectionManager) -> None:
        self._conn = conn
        self._theme_stat_cache: dict[
            tuple[str, str | None, str | None], dict | None
        ] = {}
        self._subtemas_cache: dict[tuple[str, str | None], list[dict]] = {}
        self._all_cache: list[dict] | None = None
        self._fts_cache: dict[tuple[str, str | None], dict | None] = {}
        self._semantic_cache: dict[tuple[str, int, float, float], list[dict]] = {}
        self._inst_questions_cache: dict[tuple[str, str | None], dict[str, int]] = {}

    def clear_cache(self) -> None:
        self._theme_stat_cache.clear()
        self._subtemas_cache.clear()
        self._all_cache = None
        self._fts_cache.clear()
        self._semantic_cache.clear()
        self._inst_questions_cache.clear()

    # -- writes ---------------------------------------------------------------

    def upsert(self, rows: list[dict[str, Any]]) -> int:
        count = 0
        with self._conn.lock():
            with self._conn.conn.transaction():
                for r in rows:
                    self._conn.conn.execute(
                        """
                        INSERT INTO theme_stats
                            (institution, ranking, category, tema, subtema,
                             percentage, num_questions, cor, cor_hex, source_file)
                        VALUES
                            (%(institution)s, %(ranking)s, %(category)s,
                             %(tema)s, %(subtema)s, %(percentage)s,
                             %(num_questions)s, %(cor)s, %(cor_hex)s,
                             %(source_file)s)
                        ON CONFLICT (institution, category, tema, subtema)
                        DO UPDATE SET
                            ranking = EXCLUDED.ranking,
                            percentage = EXCLUDED.percentage,
                            num_questions = EXCLUDED.num_questions,
                            cor = EXCLUDED.cor,
                            cor_hex = EXCLUDED.cor_hex
                        """,
                        r,
                    )
                    count += 1
        return count

    # -- embedding upkeep -----------------------------------------------------

    def pending_embeddings(self) -> list[dict]:
        return list(
            self._conn.conn.execute(
                "SELECT id, tema, subtema FROM theme_stats WHERE embedding IS NULL"
            ).fetchall()
        )

    def all_for_embedding(self) -> list[dict]:
        with self._conn.lock():
            rows = self._conn.conn.execute(
                "SELECT id, tema, subtema FROM theme_stats"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_embedding(self, stat_id: int, embedding: list[float]) -> None:
        self._conn.conn.execute(
            "UPDATE theme_stats SET embedding = %s::vector WHERE id = %s",
            (str(embedding), stat_id),
        )

    def update_embeddings_batch(
        self, updates: list[tuple[int, list[float]]]
    ) -> None:
        if not updates:
            return
        with self._conn.lock():
            with self._conn.conn.transaction():
                with self._conn.conn.cursor() as cur:
                    cur.executemany(
                        "UPDATE theme_stats SET embedding = %s::vector WHERE id = %s",
                        [(str(emb), stat_id) for stat_id, emb in updates],
                    )

    # -- reads / matching -----------------------------------------------------

    def get_exact(
        self,
        tema: str,
        subtema: str | None = None,
        institution: str | None = None,
    ) -> dict | None:
        cache_key = (tema.lower(), (subtema or "").lower() or None, institution)
        if cache_key in self._theme_stat_cache:
            return self._theme_stat_cache[cache_key]

        with self._conn.lock():
            if cache_key in self._theme_stat_cache:
                return self._theme_stat_cache[cache_key]

            if subtema:
                sql = (
                    "SELECT * FROM theme_stats "
                    "WHERE lower(tema) = lower(%s) AND lower(subtema) = lower(%s)"
                )
                params: tuple = (tema, subtema)
            else:
                sql = (
                    "SELECT * FROM theme_stats "
                    "WHERE lower(tema) = lower(%s) AND subtema IS NULL"
                )
                params = (tema,)

            if institution:
                sql += " AND institution = %s"
                params = (*params, institution)

            sql += " LIMIT 1"
            row = self._conn.conn.execute(sql, params).fetchone()
            result = dict(row) if row else None
            self._theme_stat_cache[cache_key] = result
        return result

    def find_best_fts(
        self, query: str, institution: str | None = None
    ) -> dict | None:
        """Exact-first, then FTS lookup."""
        cache_key = (query.lower(), institution)
        if cache_key in self._fts_cache:
            return self._fts_cache[cache_key]

        with self._conn.lock():
            if cache_key in self._fts_cache:
                return self._fts_cache[cache_key]

            if "|" in query:
                parts = [p.strip() for p in query.split("|", 1)]
                exact = self.get_exact(parts[0], parts[1], institution)
                if exact:
                    self._fts_cache[cache_key] = exact
                    return exact

            exact = self.get_exact(query, None, institution)
            if exact:
                self._fts_cache[cache_key] = exact
                return exact

            sql = (
                "SELECT * FROM theme_stats "
                "WHERE fts @@ plainto_tsquery('portuguese', %s)"
            )
            params: list = [query]
            if institution:
                sql += " AND institution = %s"
                params.append(institution)
            sql += " ORDER BY num_questions DESC LIMIT 1"

            row = self._conn.conn.execute(sql, params).fetchone()
            result = dict(row) if row else None
            self._fts_cache[cache_key] = result
        return result

    def get_subtemas_for_tema(
        self, tema: str, institution: str | None = None
    ) -> list[dict]:
        cache_key = (tema.lower(), institution)
        if cache_key in self._subtemas_cache:
            return self._subtemas_cache[cache_key]

        with self._conn.lock():
            if cache_key in self._subtemas_cache:
                return self._subtemas_cache[cache_key]
            sql = (
                "SELECT * FROM theme_stats "
                "WHERE lower(tema) = lower(%s) AND subtema IS NOT NULL"
            )
            params: list = [tema]
            if institution:
                sql += " AND institution = %s"
                params.append(institution)
            sql += " ORDER BY num_questions DESC"
            rows = self._conn.conn.execute(sql, params).fetchall()
            result = [dict(r) for r in rows]
            self._subtemas_cache[cache_key] = result
        return result

    def search_fts(self, query: str, limit: int = 10) -> list[dict]:
        rows = self._conn.conn.execute(
            "SELECT * FROM theme_stats "
            "WHERE fts @@ plainto_tsquery('portuguese', %s) "
            "ORDER BY num_questions DESC LIMIT %s",
            (query, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def semantic_search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.7,
        beta: float = 0.3,
    ) -> list[dict]:
        cache_key = (query_text.lower().strip(), top_k, alpha, beta)
        if cache_key in self._semantic_cache:
            return self._semantic_cache[cache_key]

        with self._conn.lock():
            if cache_key in self._semantic_cache:
                return self._semantic_cache[cache_key]
            try:
                rows = self._conn.conn.execute(
                    "SELECT * FROM semantic_search_theme_stats(%s::vector, %s, %s, %s, %s)",
                    (str(query_embedding), query_text, top_k, alpha, beta),
                ).fetchall()
                result = [dict(r) for r in rows]
            except Exception as exc:
                logger.error("[semantic_search] error: %s", exc, exc_info=True)
                result = []
            self._semantic_cache[cache_key] = result
        return result

    def _fetch_inst_counts(
        self, table: str, tema: str, subtema: str | None
    ) -> list[dict]:
        try:
            if subtema:
                rows = self._conn.conn.execute(
                    f"SELECT institution, num_questions FROM {table} "
                    "WHERE lower(tema) = lower(%s) AND lower(subtema) = lower(%s)",
                    (tema, subtema),
                ).fetchall()
            else:
                rows = self._conn.conn.execute(
                    f"SELECT institution, SUM(num_questions) AS num_questions "
                    f"FROM {table} WHERE lower(tema) = lower(%s) GROUP BY institution",
                    (tema,),
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("[inst_counts] error querying %s: %s", table, exc)
            return []

    def get_questions_by_institution(
        self, tema: str, subtema: str | None = None
    ) -> dict[str, int]:
        """{institution: num_questions} for a given tema/subtema pair.

        Lookup order: theme_stats_all view → theme_stats table → FTS fallback.
        """
        cache_key = (tema.lower(), (subtema or "").lower() or None)
        if cache_key in self._inst_questions_cache:
            return self._inst_questions_cache[cache_key]

        with self._conn.lock():
            if cache_key in self._inst_questions_cache:
                return self._inst_questions_cache[cache_key]

            rows = self._fetch_inst_counts("theme_stats_all", tema, subtema)
            if not rows:
                rows = self._fetch_inst_counts("theme_stats", tema, subtema)

            if not rows:
                try:
                    fts_rows = self._conn.conn.execute(
                        "SELECT institution, SUM(num_questions) AS num_questions "
                        "FROM theme_stats "
                        "WHERE fts @@ plainto_tsquery('portuguese', %s) "
                        "GROUP BY institution",
                        (tema,),
                    ).fetchall()
                    rows = [dict(r) for r in fts_rows]
                except Exception as exc:
                    logger.warning("[inst_counts] FTS fallback failed: %s", exc)

            result: dict[str, int] = {
                r["institution"]: int(r["num_questions"]) for r in rows
            }
            self._inst_questions_cache[cache_key] = result
        return result

    def get_all(self) -> list[dict]:
        """One row per unique (tema, subtema). Used for reverse-coverage."""
        if self._all_cache is not None:
            return self._all_cache
        with self._conn.lock():
            if self._all_cache is not None:
                return self._all_cache
            rows = self._conn.conn.execute(
                """
                SELECT tema, subtema,
                       SUM(num_questions) AS num_questions,
                       MAX(cor_hex) AS cor_hex
                FROM theme_stats_all
                GROUP BY tema, subtema
                ORDER BY num_questions DESC
                """
            ).fetchall()
            if not rows:
                rows = self._conn.conn.execute(
                    """
                    SELECT tema, subtema,
                           SUM(num_questions) AS num_questions,
                           MAX(cor_hex) AS cor_hex
                    FROM theme_stats
                    GROUP BY tema, subtema
                    ORDER BY num_questions DESC
                    """
                ).fetchall()
            self._all_cache = [dict(r) for r in rows]
        return self._all_cache
