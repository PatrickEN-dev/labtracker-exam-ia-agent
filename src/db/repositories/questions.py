"""Repository for the `questions` table.

Owns insert/update of question rows and embedding upkeep for them. The
hybrid_search SQL function lives here because its input is a question/tema
query and its output is a question-shaped row.
"""

from __future__ import annotations

import hashlib
from typing import Any

from src.db.connection import ConnectionManager
from src.utils.logging import logger


class QuestionsRepository:
    def __init__(self, conn: ConnectionManager) -> None:
        self._conn = conn

    # -- writes ---------------------------------------------------------------

    def upsert(self, questions: list[dict[str, Any]]) -> int:
        count = 0
        with self._conn.lock():
            with self._conn.conn.transaction():
                for q in questions:
                    content = q.get("raw_text", "")
                    chash = hashlib.sha256(content.encode()).hexdigest()
                    self._conn.conn.execute(
                        """
                        INSERT INTO questions
                            (institution, year, raw_text, tema_normalized,
                             subtema_normalized, source_file, content_hash)
                        VALUES
                            (%(institution)s, %(year)s, %(raw_text)s,
                             %(tema_normalized)s, %(subtema_normalized)s,
                             %(source_file)s, %(content_hash)s)
                        ON CONFLICT (content_hash) DO UPDATE SET
                            tema_normalized = EXCLUDED.tema_normalized,
                            subtema_normalized = EXCLUDED.subtema_normalized
                        """,
                        {**q, "content_hash": chash},
                    )
                    count += 1
        return count

    # -- embedding upkeep -----------------------------------------------------

    def pending_embeddings(self) -> list[dict]:
        return list(
            self._conn.conn.execute(
                "SELECT id, raw_text, tema_normalized, subtema_normalized "
                "FROM questions WHERE embedding IS NULL"
            ).fetchall()
        )

    def all_for_embedding(self) -> list[dict]:
        with self._conn.lock():
            rows = self._conn.conn.execute(
                "SELECT id, raw_text, tema_normalized, subtema_normalized "
                "FROM questions"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_embedding(self, question_id: int, embedding: list[float]) -> None:
        self._conn.conn.execute(
            "UPDATE questions SET embedding = %s::vector WHERE id = %s",
            (str(embedding), question_id),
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
                        "UPDATE questions SET embedding = %s::vector WHERE id = %s",
                        [(str(emb), qid) for qid, emb in updates],
                    )

    # -- search ---------------------------------------------------------------

    def hybrid_search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.7,
        beta: float = 0.3,
    ) -> list[dict]:
        logger.debug(
            "[hybrid_search] query_text='%s' top_k=%d alpha=%.2f beta=%.2f",
            query_text[:100],
            top_k,
            alpha,
            beta,
        )
        try:
            rows = self._conn.conn.execute(
                "SELECT * FROM hybrid_search(%s::vector, %s, %s, %s, %s)",
                (str(query_embedding), query_text, top_k, alpha, beta),
            ).fetchall()
            return list(rows)
        except Exception as exc:
            logger.error("[hybrid_search] error: %s", exc, exc_info=True)
            raise
