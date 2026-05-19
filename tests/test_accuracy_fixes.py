"""Tests for the accuracy-focused fixes."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from src.aggregator.matchers import resolve_tema
from src.aggregator.models import (
    MATCH_EXACT,
    MATCH_FTS,
    MATCH_LLM,
    MATCH_REJECTED,
    _classify_temperature,
)
from src.normalize.normalizer import known_abbreviations
from src.retriever.theme_stats_catalog import ThemeStatsCatalog


# --- Reverse abbreviations -------------------------------------------------


class TestReverseAbbreviations:
    def test_full_form_returns_abbreviation(self):
        result = known_abbreviations("parada cardiorrespiratória")
        assert "pcr" in result

    def test_unknown_returns_empty(self):
        assert known_abbreviations("unknown topic") == []

    def test_case_insensitive(self):
        assert known_abbreviations("PARADA CARDIORRESPIRATÓRIA") == known_abbreviations(
            "parada cardiorrespiratória"
        )

    def test_handles_empty(self):
        assert known_abbreviations("") == []
        assert known_abbreviations(None) == []


# --- resolve_tema tries abbreviations --------------------------------------


class TestResolveTemaAbbreviationFallback:
    def test_full_form_finds_abbreviated_db_entry(self):
        """User types the full medical term, DB stores only the abbreviation."""
        db = MagicMock()
        db.get_subtemas_for_tema.return_value = []

        def exact_side(tema, sub=None, **kw):
            # DB only has "has" (lowercased abbreviation)
            if tema.lower() == "has" and sub is None:
                return {"tema": "HAS", "subtema": None}
            return None

        db.get_theme_stat.side_effect = exact_side
        db.find_best_theme_stat.return_value = None
        db.semantic_search_theme_stats.return_value = []

        embedder = MagicMock()
        embedder.embed_batch.return_value = [[0.0] * 4]

        resolved, info = resolve_tema(
            "Hipertensão arterial sistêmica",
            "hipertensão arterial sistêmica",
            None,
            None,
            db,
            embedder,
        )
        assert resolved is not None
        assert info.method == MATCH_EXACT


# --- MATCH_REJECTED label --------------------------------------------------


class TestRejectedLabel:
    def test_rejected_label_is_distinct(self):
        label = _classify_temperature(MATCH_REJECTED, 0.30)
        assert "Rejeitado" in label
        # Distinct from generic "frio"
        assert "Frio" not in label

    def test_rejected_overrides_score_temperature(self):
        # Even with score=0.85, MATCH_REJECTED shouldn't show as "quente".
        label = _classify_temperature(MATCH_REJECTED, 0.85)
        assert "Rejeitado" in label


# --- Catalog get_questions_by_institution: FTS fallback -------------------


class TestCatalogQuestionsByInstitutionFallback:
    def _build_catalog(self) -> ThemeStatsCatalog:
        rows = [
            {
                "id": 1,
                "institution": "FAMERP",
                "tema": "Acidente vascular cerebral",
                "subtema": None,
                "num_questions": 5,
                "embedding": [1.0, 0.0],
            },
            {
                "id": 2,
                "institution": "USP",
                "tema": "AVC isquêmico",
                "subtema": None,
                "num_questions": 3,
                "embedding": [0.9, 0.1],
            },
        ]
        vectors = np.asarray(
            [r["embedding"] for r in rows], dtype=np.float32
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return ThemeStatsCatalog(rows, vectors / norms)

    def test_exact_match_preferred(self):
        cat = self._build_catalog()
        counts = cat.get_questions_by_institution("Acidente vascular cerebral")
        assert counts == {"FAMERP": 5}

    def test_token_overlap_fallback_finds_related_rows(self):
        cat = self._build_catalog()
        # Query for the partial term "AVC" — falls back to overlap
        counts = cat.get_questions_by_institution("AVC")
        # Both rows share the token "avc" / "isquêmico" tokens
        # The exact key "avc" doesn't exist, so fallback kicks in
        assert counts.get("USP") == 3 or counts != {}


# --- Equivalencia FTS uses full text ---------------------------------------


class TestEquivalenciaFullText:
    def test_full_pipe_format_passed_to_fts(self):
        """find_best_theme_stat should receive the full 'tema | subtema' text."""
        db = MagicMock()
        db.get_theme_stat.return_value = None
        db.get_subtemas_for_tema.return_value = []
        db.semantic_search_theme_stats.return_value = []

        captured_queries: list[str] = []

        def fts_side(query, *args, **kwargs):
            captured_queries.append(query)
            if "|" in query:
                return {"tema": "Trauma", "subtema": "Abordagem inicial", "fts_score": 0.20}
            return None

        db.find_best_theme_stat.side_effect = fts_side

        embedder = MagicMock()
        embedder.embed_batch.return_value = [[0.0] * 4]

        resolved, info = resolve_tema(
            "Politraumatizado",
            "politraumatizado",
            None,
            "Trauma | Abordagem inicial",
            db,
            embedder,
        )
        # The first FTS query should be the FULL equivalencia text
        assert any("|" in q for q in captured_queries)
        assert info.method == MATCH_FTS
