"""Tests for the in-memory ThemeStatsCatalog."""

from __future__ import annotations

import numpy as np

from src.retriever.theme_stats_catalog import ThemeStatsCatalog


def _make_rows() -> list[dict]:
    return [
        {
            "id": 1,
            "institution": "FAMERP",
            "tema": "Trauma",
            "subtema": None,
            "num_questions": 10,
            "cor_hex": "#EF4444",
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "id": 2,
            "institution": "FAMERP",
            "tema": "Trauma",
            "subtema": "Abordagem inicial",
            "num_questions": 7,
            "cor_hex": "#EF4444",
            "embedding": [0.9, 0.1, 0.0],
        },
        {
            "id": 3,
            "institution": "USP",
            "tema": "Trauma",
            "subtema": "Choque hemorrágico",
            "num_questions": 5,
            "cor_hex": "#F97316",
            "embedding": [0.7, 0.7, 0.0],
        },
        {
            "id": 4,
            "institution": "FAMERP",
            "tema": "Diabetes mellitus",
            "subtema": None,
            "num_questions": 8,
            "cor_hex": "#EF4444",
            "embedding": [0.0, 1.0, 0.0],
        },
        {
            "id": 5,
            "institution": "USP",
            "tema": "Trauma",
            "subtema": None,
            "num_questions": 3,
            "cor_hex": "#F97316",
            "embedding": [0.95, 0.05, 0.05],
        },
    ]


def _build_catalog() -> ThemeStatsCatalog:
    rows = _make_rows()
    vectors = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = vectors / norms
    return ThemeStatsCatalog(rows, embeddings)


class TestExactLookups:
    def test_tema_only(self):
        cat = _build_catalog()
        result = cat.get_theme_stat("Trauma")
        assert result is not None
        assert result["tema"] == "Trauma"
        assert result["subtema"] is None

    def test_case_insensitive(self):
        cat = _build_catalog()
        assert cat.get_theme_stat("trauma") is not None
        assert cat.get_theme_stat("TRAUMA") is not None

    def test_with_subtema(self):
        cat = _build_catalog()
        result = cat.get_theme_stat("Trauma", "Abordagem inicial")
        assert result is not None
        assert result["subtema"] == "Abordagem inicial"

    def test_missing_returns_none(self):
        cat = _build_catalog()
        assert cat.get_theme_stat("Cardiologia") is None

    def test_institution_filter(self):
        cat = _build_catalog()
        result = cat.get_theme_stat("Trauma", None, "USP")
        assert result["institution"] == "USP"


class TestSubtemaListing:
    def test_returns_only_subtema_rows(self):
        cat = _build_catalog()
        subtemas = cat.get_subtemas_for_tema("Trauma")
        assert all(s.get("subtema") for s in subtemas)
        assert len(subtemas) == 2

    def test_ordered_by_num_questions_desc(self):
        cat = _build_catalog()
        subtemas = cat.get_subtemas_for_tema("Trauma")
        assert subtemas[0]["num_questions"] >= subtemas[1]["num_questions"]

    def test_unknown_tema_empty(self):
        cat = _build_catalog()
        assert cat.get_subtemas_for_tema("Inexistente") == []


class TestQuestionsByInstitution:
    def test_aggregates_across_rows(self):
        cat = _build_catalog()
        counts = cat.get_questions_by_institution("Trauma")
        # tema-only rows for FAMERP=10 and USP=3
        assert counts == {"FAMERP": 10, "USP": 3}

    def test_subtema_scoped(self):
        cat = _build_catalog()
        counts = cat.get_questions_by_institution("Trauma", "Abordagem inicial")
        assert counts == {"FAMERP": 7}


class TestSemanticSearch:
    def test_finds_top_match_by_cosine(self):
        cat = _build_catalog()
        # Query vector aligned with the trauma rows
        query_emb = [1.0, 0.0, 0.0]
        results = cat.semantic_search_theme_stats(
            query_emb, "trauma", top_k=2
        )
        assert results
        assert results[0]["tema"] == "Trauma"

    def test_returns_hybrid_score(self):
        cat = _build_catalog()
        results = cat.semantic_search_theme_stats([1.0, 0.0, 0.0], "trauma", top_k=1)
        assert "hybrid_score" in results[0]
        assert 0 <= results[0]["hybrid_score"] <= 1.0

    def test_empty_query_returns_empty(self):
        cat = _build_catalog()
        assert cat.semantic_search_theme_stats([], "", top_k=5) == []


class TestFtsApproximation:
    def test_finds_by_token_overlap(self):
        cat = _build_catalog()
        # "abordagem" should locate the Trauma | Abordagem inicial row
        result = cat.find_best_theme_stat("abordagem inicial")
        assert result is not None
        assert result["subtema"] == "Abordagem inicial"

    def test_exact_match_short_circuits_token_overlap(self):
        cat = _build_catalog()
        result = cat.find_best_theme_stat("Trauma | Abordagem inicial")
        assert result["subtema"] == "Abordagem inicial"


class TestGetAll:
    def test_aggregates_by_tema_subtema(self):
        cat = _build_catalog()
        agg = cat.get_all_theme_stats()
        # 4 unique (tema, subtema) pairs across 5 rows (Trauma tema-only appears twice)
        keys = {(r["tema"], r["subtema"]) for r in agg}
        assert ("Trauma", None) in keys
        assert ("Trauma", "Abordagem inicial") in keys
        assert ("Diabetes mellitus", None) in keys

    def test_questions_summed_across_institutions(self):
        cat = _build_catalog()
        agg = cat.get_all_theme_stats()
        trauma_total = next(r for r in agg if r["tema"] == "Trauma" and r["subtema"] is None)
        # FAMERP=10 + USP=3 = 13
        assert trauma_total["num_questions"] == 13


class TestRepoCompatibilityAliases:
    """The catalog should be a drop-in for ThemeStatsRepository."""

    def test_get_exact_alias(self):
        cat = _build_catalog()
        assert cat.get_exact("Trauma") == cat.get_theme_stat("Trauma")

    def test_find_best_fts_alias(self):
        cat = _build_catalog()
        assert cat.find_best_fts("abordagem") is not None

    def test_semantic_search_alias(self):
        cat = _build_catalog()
        a = cat.semantic_search([1.0, 0.0, 0.0], "trauma", top_k=1)
        b = cat.semantic_search_theme_stats([1.0, 0.0, 0.0], "trauma", top_k=1)
        assert a == b

    def test_get_all_alias(self):
        cat = _build_catalog()
        assert cat.get_all() == cat.get_all_theme_stats()

    def test_clear_cache_is_noop(self):
        cat = _build_catalog()
        cat.clear_cache()  # should not raise


# ---------------------------------------------------------------------------
# Regression tests: theme_stats_all is the canonical source for counts
# ---------------------------------------------------------------------------


class TestThemeStatsAllPriority:
    """Without these tests, a previous refactor regressed the spreadsheet by
    loading only `theme_stats` (FAMERP-only seed) and ignoring
    `theme_stats_all` (canonical aggregated table with all 27 institutions).
    The result was Excel files with 26 of 27 institution columns zeroed.
    """

    def _catalog_with_both_tables(self):
        # theme_stats has only one institution's data (the embedding source)
        theme_stats_rows = [
            {
                "id": 1, "institution": "FAMERP", "tema": "Trauma",
                "subtema": None, "num_questions": 10, "cor_hex": "#EF4444",
                "embedding": [1.0, 0.0],
            },
        ]
        # theme_stats_all has the canonical data for ALL institutions
        theme_stats_all_rows = [
            {"institution": "FAMERP", "tema": "Trauma", "subtema": None,
             "num_questions": 10, "cor_hex": "#EF4444"},
            {"institution": "AMP", "tema": "Trauma", "subtema": None,
             "num_questions": 12, "cor_hex": "#EF4444"},
            {"institution": "USP SP", "tema": "Trauma", "subtema": None,
             "num_questions": 8, "cor_hex": "#EF4444"},
            {"institution": "UNICAMP", "tema": "Trauma", "subtema": None,
             "num_questions": 6, "cor_hex": "#EF4444"},
        ]
        vecs = np.asarray(
            [r["embedding"] for r in theme_stats_rows], dtype=np.float32
        )
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return ThemeStatsCatalog(
            theme_stats_rows,
            vecs / norms,
            theme_stats_all_rows=theme_stats_all_rows,
        )

    def test_returns_all_institutions_from_theme_stats_all(self):
        cat = self._catalog_with_both_tables()
        counts = cat.get_questions_by_institution("Trauma")
        # All 4 institutions in theme_stats_all are returned, not just FAMERP.
        assert set(counts.keys()) == {"FAMERP", "AMP", "USP SP", "UNICAMP"}
        assert counts["AMP"] == 12
        assert counts["USP SP"] == 8

    def test_falls_back_to_theme_stats_when_all_table_empty(self):
        theme_stats_rows = [
            {
                "id": 1, "institution": "FAMERP", "tema": "Trauma",
                "subtema": None, "num_questions": 10,
                "embedding": [1.0, 0.0],
            },
        ]
        vecs = np.asarray([[1.0, 0.0]], dtype=np.float32)
        cat = ThemeStatsCatalog(
            theme_stats_rows,
            vecs / np.linalg.norm(vecs, axis=1, keepdims=True),
            # No theme_stats_all_rows passed — falls back to theme_stats.
        )
        counts = cat.get_questions_by_institution("Trauma")
        assert counts == {"FAMERP": 10}

    def test_get_all_theme_stats_uses_canonical_table(self):
        cat = self._catalog_with_both_tables()
        agg = cat.get_all_theme_stats()
        trauma = next(r for r in agg if r["tema"] == "Trauma")
        # Sums across the 4 institutions = 10 + 12 + 8 + 6 = 36
        assert trauma["num_questions"] == 36


# ---------------------------------------------------------------------------
# Regression test: FTS falls back to Postgres for stem-aware matches
# ---------------------------------------------------------------------------


class TestFtsFallback:
    def test_falls_back_to_db_fts_when_inmemory_misses(self):
        from unittest.mock import MagicMock

        rows = [
            {
                "id": 1, "institution": "FAMERP", "tema": "Infecções respiratórias",
                "subtema": None, "num_questions": 5, "embedding": [1.0, 0.0],
            },
        ]
        vecs = np.asarray([[1.0, 0.0]], dtype=np.float32)
        # Build a fake fallback repo that pretends Postgres FTS would catch
        # the stem-related variant the in-memory pass misses.
        fallback = MagicMock()
        fallback.find_best_fts.return_value = {
            "tema": "Infecções respiratórias",
            "subtema": None,
            "num_questions": 5,
        }

        cat = ThemeStatsCatalog(
            rows,
            vecs / np.linalg.norm(vecs, axis=1, keepdims=True),
            fallback_repo=fallback,
        )

        # Singular form — in-memory tokeniser doesn't match plural form
        result = cat.find_best_theme_stat("Infecção respiratoria")
        assert result is not None
        # The fallback was invoked once for the miss
        fallback.find_best_fts.assert_called_once()
