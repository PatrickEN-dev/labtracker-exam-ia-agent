"""Tests for the precision pipeline.

Core guarantee being tested: NO row ever exits with MATCH_NONE when the
catalog has any candidates at all. Manual review should not be required.
"""

from __future__ import annotations

from unittest.mock import MagicMock
from dataclasses import dataclass

import numpy as np
import pytest

from src.aggregator.models import (
    MATCH_EXACT,
    MATCH_FALLBACK,
    MATCH_FTS,
    MATCH_LLM,
    MATCH_NONE,
    MATCH_SEMANTIC,
    ReconciledRow,
)
from src.aggregator.precision import (
    _Candidate,
    _build_row,
    _generate_candidates,
    _rank_candidates,
    precision_reconcile_all,
)
from src.retriever.theme_stats_catalog import ThemeStatsCatalog


# ---------------------------------------------------------------------------
# Catalog fixture — a small but realistic theme_stats snapshot
# ---------------------------------------------------------------------------


def _build_catalog() -> ThemeStatsCatalog:
    rows = [
        {
            "id": 1, "institution": "FAMERP", "tema": "Trauma",
            "subtema": None, "num_questions": 10, "cor_hex": "#EF4444",
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "id": 2, "institution": "FAMERP", "tema": "Trauma",
            "subtema": "Abordagem inicial", "num_questions": 7,
            "cor_hex": "#EF4444", "embedding": [0.95, 0.1, 0.0],
        },
        {
            "id": 3, "institution": "USP", "tema": "Trauma",
            "subtema": "Choque hemorrágico", "num_questions": 5,
            "cor_hex": "#F97316", "embedding": [0.8, 0.5, 0.1],
        },
        {
            "id": 4, "institution": "FAMERP", "tema": "Cardiologia",
            "subtema": None, "num_questions": 8, "cor_hex": "#EF4444",
            "embedding": [0.0, 1.0, 0.0],
        },
        {
            "id": 5, "institution": "USP", "tema": "HAS",
            "subtema": None, "num_questions": 4, "cor_hex": "#F97316",
            "embedding": [0.0, 0.9, 0.3],
        },
        {
            "id": 6, "institution": "UNICAMP", "tema": "Pneumonia",
            "subtema": None, "num_questions": 6, "cor_hex": "#EF4444",
            "embedding": [0.0, 0.0, 1.0],
        },
    ]
    vecs = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return ThemeStatsCatalog(rows, vecs / norms)


def _mock_embedder(query_embedding=(1.0, 0.0, 0.0)):
    emb = MagicMock()
    emb.embed_batch.side_effect = lambda texts: [list(query_embedding)] * len(texts)
    return emb


def _mock_db_with_catalog(catalog):
    """Build a db-like mock whose theme_stats methods come from the catalog."""
    db = MagicMock()
    db.get_theme_stat.side_effect = catalog.get_theme_stat
    db.find_best_theme_stat.side_effect = catalog.find_best_theme_stat
    db.get_subtemas_for_tema.side_effect = catalog.get_subtemas_for_tema
    db.semantic_search_theme_stats.side_effect = catalog.semantic_search_theme_stats
    db.get_questions_by_institution.side_effect = catalog.get_questions_by_institution
    return db


# ---------------------------------------------------------------------------
# Candidate generation — fan-out covers every strategy
# ---------------------------------------------------------------------------


class TestCandidateGeneration:
    def test_exact_match_added(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        cands = _generate_candidates(
            "Trauma", None, None, "trauma", None, db, embedder
        )
        keys = {c.key for c in cands}
        assert ("trauma", None) in keys

    def test_semantic_finds_off_text_candidates(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((0.0, 1.0, 0.0))  # aligned with Cardiologia / HAS
        cands = _generate_candidates(
            "DesconhecidoCardiaco", None, None, "desconhecidocardiaco", None,
            db, embedder,
        )
        # Should pick up something via the semantic pass
        assert any("semantic" in c.sources for c in cands)

    def test_dedup_across_strategies(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        cands = _generate_candidates(
            "Trauma", None, None, "trauma", None, db, embedder
        )
        # The Trauma row shouldn't appear twice even though exact + semantic
        # both find it.
        trauma_keys = [c for c in cands if c.key == ("trauma", None)]
        assert len(trauma_keys) == 1
        # ... but the sources set captures both strategies.
        assert "exact" in trauma_keys[0].sources

    def test_subtema_level_filter(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((0.95, 0.1, 0.0))
        cands = _generate_candidates(
            "Trauma", "Abordagem inicial",
            None, "trauma", "abordagem inicial",
            db, embedder,
        )
        # Every candidate must have a subtema (input is subtema-level)
        assert all(c.stat.get("subtema") for c in cands)


# ---------------------------------------------------------------------------
# Ranking — multi-signal composite
# ---------------------------------------------------------------------------


class TestRanking:
    def test_composite_in_zero_one(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        cands = _generate_candidates(
            "Trauma", None, None, "trauma", None, db, embedder
        )
        cands = _rank_candidates(cands, "Trauma", None, "trauma", None, None)
        for c in cands:
            assert 0.0 <= c.composite <= 1.0

    def test_exact_match_outranks_semantic_only(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        cands = _generate_candidates(
            "Trauma", None, None, "trauma", None, db, embedder
        )
        cands = _rank_candidates(cands, "Trauma", None, "trauma", None, None)
        assert cands[0].key == ("trauma", None)
        assert "exact" in cands[0].sources

    def test_equivalencia_boost(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((0.0, 1.0, 0.0))
        cands = _generate_candidates(
            "Pressao Alta", None, "Hipertensão", "pressao alta", None,
            db, embedder,
        )
        cands = _rank_candidates(
            cands, "Pressao Alta", None, "pressao alta", None, "Hipertensão"
        )
        # Some candidate should beat 0 because equivalência alone is informative
        assert cands[0].composite > 0.0


# ---------------------------------------------------------------------------
# Never-empty guarantee — the central promise of precision mode
# ---------------------------------------------------------------------------


class TestNeverEmpty:
    def test_completely_unknown_input_gets_fallback(self):
        """Input that has no exact/FTS/semantic match must still get a result."""
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((0.1, 0.1, 0.1))  # weak similarity to anything

        rows = [{"tema": "Tema completamente inventado xyz", "subtema": None}]
        results = precision_reconcile_all(rows, embedder, db, llm_judge=None)
        assert len(results) == 1
        # Either FALLBACK (catalog returned a weak candidate) or actually finds
        # one of the rows via token overlap. Either way: NEVER MATCH_NONE.
        assert results[0].match_method != MATCH_NONE
        # And there should be question counts attached
        assert isinstance(results[0].questions_by_institution, dict)

    def test_typo_in_known_tema_still_resolves(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        rows = [{"tema": "Truma", "subtema": None}]  # typo of Trauma
        results = precision_reconcile_all(rows, embedder, db, llm_judge=None)
        assert results[0].match_method != MATCH_NONE
        # Either exact (if normalised to Trauma) or fallback to Trauma row
        assert results[0].normalized_tema.lower() in ("trauma", "truma")

    def test_every_row_has_actionable_data(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((0.5, 0.5, 0.0))
        rows = [
            {"tema": "Trauma"},
            {"tema": "HAS"},
            {"tema": "Pneumonia"},
            {"tema": "Tópico inexistente abc"},
        ]
        results = precision_reconcile_all(rows, embedder, db, llm_judge=None)
        assert len(results) == 4
        for r in results:
            assert r.match_method != MATCH_NONE
            assert r.match_label  # never empty
            assert r.normalized_tema  # always points somewhere


# ---------------------------------------------------------------------------
# LLM verification path
# ---------------------------------------------------------------------------


@dataclass
class _FakeVerdict:
    is_equivalent: bool
    confidence: float
    suggested_match: str | None = None
    reasoning: str = ""


class TestLlmVerification:
    def test_llm_confirms_keeps_match_as_llm_method(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        llm = MagicMock()
        # LLM confirms the preliminary match
        llm.judge_batch.return_value = [
            _FakeVerdict(is_equivalent=True, confidence=0.95)
        ]

        rows = [{"tema": "Trauma 123"}]  # not exact → LLM should be invoked
        results = precision_reconcile_all(rows, embedder, db, llm_judge=llm)
        assert results[0].match_method in (MATCH_LLM, MATCH_EXACT)

    def test_llm_rejection_falls_back_not_match_none(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        llm = MagicMock()
        # LLM rejects everything in the pool
        llm.judge_batch.return_value = [
            _FakeVerdict(
                is_equivalent=False, confidence=0.95, suggested_match=None,
                reasoning="None of the candidates match",
            )
        ]

        rows = [{"tema": "Some non-exact input"}]
        results = precision_reconcile_all(rows, embedder, db, llm_judge=llm)
        # Critical: rejection produces FALLBACK, not MATCH_NONE
        assert results[0].match_method == MATCH_FALLBACK
        assert "vizinho" in results[0].notes.lower() or "rejeitou" in results[0].notes.lower()

    def test_llm_suggestion_routes_to_pool(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        llm = MagicMock()
        # LLM suggests a specific candidate from the pool
        llm.judge_batch.return_value = [
            _FakeVerdict(
                is_equivalent=False, confidence=0.90,
                suggested_match="HAS",
                reasoning="HAS é equivalente",
            )
        ]

        rows = [{"tema": "Pressão Alta"}]
        results = precision_reconcile_all(rows, embedder, db, llm_judge=llm)
        # Either LLM-suggested mapping took effect, or fallback kicked in
        assert results[0].match_method in (MATCH_LLM, MATCH_FALLBACK)


# ---------------------------------------------------------------------------
# Row building
# ---------------------------------------------------------------------------


class TestRowBuilding:
    def test_notes_capture_strategies(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        cand = _Candidate(stat={"tema": "Trauma", "subtema": None})
        cand.sources = {"exact", "semantic"}
        cand.scores = {"semantic": 0.9, "fts": 0.0, "jaccard": 0.7, "equiv": 0}
        cand.composite = 0.85
        row = _build_row(
            "Trauma", None, None, False, cand, MATCH_EXACT, 1.0, db
        )
        assert "exact" in row.notes
        assert "semantic" in row.notes

    def test_notes_capped(self):
        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        cand = _Candidate(stat={"tema": "Trauma", "subtema": None})
        cand.sources = {"semantic"}
        cand.scores = {"semantic": 0.5}
        cand.composite = 0.5
        long_extra = "x" * 1000
        row = _build_row(
            "Trauma", None, None, False, cand, MATCH_SEMANTIC, 0.5, db,
            note_extra=long_extra,
        )
        assert len(row.notes) <= 400


# ---------------------------------------------------------------------------
# Recall regression fixes
# ---------------------------------------------------------------------------


class TestKeyTermExtraction:
    """Regression tests for the loss of word-slicing in semantic queries.

    The legacy `_semantic_resolve_tema` generated progressively shorter
    queries by slicing from the end. That was noisy but caught key terms.
    The new `_key_terms` helper extracts the same info without the noise.
    """

    def test_extracts_substantive_terms(self):
        from src.aggregator.precision import _key_terms

        terms = _key_terms("Atendimento inicial ao politraumatizado")
        # Should preserve the medically substantive words
        assert "politraumatizado" in [t.lower() for t in terms]
        # And drop the stop word "ao"
        assert "ao" not in [t.lower() for t in terms]

    def test_orders_by_length(self):
        from src.aggregator.precision import _key_terms

        terms = _key_terms("Doença pulmonar obstrutiva crônica progressiva")
        # Longest first
        assert all(
            len(terms[i]) >= len(terms[i + 1]) for i in range(len(terms) - 1)
        )

    def test_caps_at_three(self):
        from src.aggregator.precision import _key_terms

        terms = _key_terms("uma duas tres quatro cinco seis sete medicas")
        assert len(terms) <= 3

    def test_filters_short_words(self):
        from src.aggregator.precision import _key_terms

        terms = _key_terms("de do da no ah uh xyz")
        # All short / stop-words → nothing kept
        assert terms == []

    def test_key_term_finds_single_word_tema(self):
        """The whole point of key-term extraction: a noisy input should still
        find a DB tema that matches just one of its substantive words.
        """
        # Build a catalog whose only tema is the key word, NOT the full phrase
        rows = [
            {
                "id": 1, "institution": "FAMERP", "tema": "Politraumatizado",
                "subtema": None, "num_questions": 5, "cor_hex": "#EF4444",
                "embedding": [0.9, 0.1, 0.0],
            },
        ]
        vecs = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        catalog = ThemeStatsCatalog(rows, vecs / norms)
        db = _mock_db_with_catalog(catalog)

        # An embedder that returns the same vector for any query — so the
        # full-phrase query and the key-term query both find the candidate.
        embedder = _mock_embedder((0.9, 0.1, 0.0))

        rows_in = [{"tema": "Atendimento inicial ao politraumatizado"}]
        results = precision_reconcile_all(rows_in, embedder, db, llm_judge=None)
        assert results[0].match_method != MATCH_NONE
        assert "politraumatizado" in results[0].normalized_tema.lower()


class TestQuestionsHintStrategy:
    """Strategy 5: even with a mocked db where hybrid_search isn't wired,
    candidate generation must not blow up."""

    def test_failure_in_questions_hint_does_not_break_pipeline(self):
        from src.aggregator.precision import _generate_candidates

        catalog = _build_catalog()
        db = _mock_db_with_catalog(catalog)
        # db.hybrid_search returns a MagicMock by default; retrieve_candidates
        # will choke on it. We need the pipeline to absorb the error silently.
        embedder = _mock_embedder((1.0, 0.0, 0.0))
        cands = _generate_candidates(
            "Trauma", None, None, "trauma", None, db, embedder
        )
        # We still got candidates from the other 4 strategies.
        assert len(cands) > 0
