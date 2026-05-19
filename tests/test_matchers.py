"""Tests focused on the matcher cascade improvements:

  - equivalência is tried as the first signal (exact > FTS > semantic)
  - calibrated FTS scores reflect ts_rank_cd when present
  - semantic variants use full/parts, not word-prefix slicing
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.aggregator.matchers import (
    _calibrated_fts_score,
    _parse_equivalencia,
    _semantic_variants,
    find_stat_with_subtema,
    resolve_tema,
    retry_low_score,
)
from src.aggregator.models import (
    MATCH_EXACT,
    MATCH_FTS,
    MATCH_NONE,
    MATCH_SEMANTIC,
    ReconciledRow,
)


# --- Helpers ---------------------------------------------------------------


def _empty_db():
    db = MagicMock()
    db.get_theme_stat.return_value = None
    db.get_subtemas_for_tema.return_value = []
    db.find_best_theme_stat.return_value = None
    db.semantic_search_theme_stats.return_value = []
    db.get_questions_by_institution.return_value = {}
    return db


def _mock_embedder():
    emb = MagicMock()
    emb.embed_batch.side_effect = lambda texts: [[0.1] * 4 for _ in texts]
    return emb


# --- _parse_equivalencia ---------------------------------------------------


class TestParseEquivalencia:
    def test_returns_none_when_empty(self):
        assert _parse_equivalencia(None) is None
        assert _parse_equivalencia("") is None
        assert _parse_equivalencia("   ") is None
        assert _parse_equivalencia("nan") is None
        assert _parse_equivalencia("None") is None

    def test_tema_only(self):
        assert _parse_equivalencia("Trauma") == ("Trauma", None)

    def test_tema_pipe_subtema(self):
        assert _parse_equivalencia("Trauma | Abordagem") == ("Trauma", "Abordagem")

    def test_strips_whitespace(self):
        assert _parse_equivalencia("  Trauma  |  Abordagem  ") == (
            "Trauma",
            "Abordagem",
        )


# --- _semantic_variants ----------------------------------------------------


class TestSemanticVariants:
    def test_no_word_prefix_slicing(self):
        """The old code generated noise queries like just 'inicial';
        the new builder must return only meaningful parts."""
        variants = _semantic_variants("abordagem inicial trauma", anchor="Trauma")
        # No single-word noise in the output
        assert all(len(v.split()) > 1 or len(v) > 4 for v in variants)

    def test_full_anchored_first(self):
        variants = _semantic_variants("inicial", anchor="Trauma")
        assert variants[0].startswith("Trauma")

    def test_dedup_case_insensitive(self):
        variants = _semantic_variants("Trauma", "trauma", "TRAUMA")
        assert len(variants) == 1

    def test_skips_nan_and_none(self):
        variants = _semantic_variants("nan", "None", "real")
        assert variants == ["real"]


# --- _calibrated_fts_score -------------------------------------------------


class TestCalibratedFtsScore:
    def test_uses_fallback_when_no_rank(self):
        assert _calibrated_fts_score({}, 0.65) == 0.65

    def test_uses_fallback_when_rank_zero(self):
        assert _calibrated_fts_score({"fts_score": 0}, 0.7) == 0.7

    def test_squashes_high_rank_high(self):
        score = _calibrated_fts_score({"fts_score": 0.5}, 0.5)
        assert score > 0.9

    def test_low_rank_above_floor(self):
        score = _calibrated_fts_score({"fts_score": 0.01}, 0.5)
        assert score >= 0.55


# --- resolve_tema: equivalência as primary signal --------------------------


class TestResolveTemaEquivalencia:
    def test_equivalencia_exact_match_short_circuits(self):
        """When equivalência points to a real tema, we accept it as exact."""
        db = _empty_db()
        db.get_theme_stat.side_effect = lambda t, s=None, **kw: (
            {"tema": "Trauma", "subtema": None} if t == "Trauma" else None
        )
        embedder = _mock_embedder()
        resolved, info = resolve_tema(
            "Politraumatizado", "politraumatizado", None, "Trauma", db, embedder
        )
        assert resolved == "Trauma"
        assert info.method == MATCH_EXACT
        assert info.score == 1.0

    def test_equivalencia_fts_when_exact_misses(self):
        db = _empty_db()
        # Exact misses everywhere; FTS returns a strong hit when called with "Trauma"
        def fts_side(query, *args, **kwargs):
            if query == "Trauma":
                return {"tema": "Trauma", "fts_score": 0.15}
            return None

        db.find_best_theme_stat.side_effect = fts_side
        embedder = _mock_embedder()
        resolved, info = resolve_tema(
            "queimadura grave", "queimadura grave", None, "Trauma", db, embedder
        )
        assert resolved == "Trauma"
        assert info.method == MATCH_FTS
        # Calibrated score should be well above the floor for a clear FTS hit
        assert info.score >= 0.85


# --- resolve_tema: fallthrough cascade -------------------------------------


class TestResolveTemaCascade:
    def test_exact_match_on_normalized(self):
        db = _empty_db()
        db.get_theme_stat.side_effect = lambda t, s=None, **kw: (
            {"tema": "Diabetes mellitus"} if t == "diabetes mellitus" else None
        )
        embedder = _mock_embedder()
        resolved, info = resolve_tema("DM", "diabetes mellitus", None, None, db, embedder)
        assert resolved == "diabetes mellitus"
        assert info.method == MATCH_EXACT

    def test_no_match_returns_none(self):
        db = _empty_db()
        embedder = _mock_embedder()
        resolved, info = resolve_tema(
            "unknown", "unknown", None, None, db, embedder
        )
        assert resolved is None
        assert info.method == MATCH_NONE


# --- find_stat_with_subtema: equivalência ---------------------------------


class TestFindStatWithSubtema:
    def test_equivalencia_subtema_exact_short_circuits(self):
        db = _empty_db()

        def exact_side(t, s=None, **kw):
            if t == "Trauma" and s == "Abordagem inicial":
                return {
                    "tema": "Trauma",
                    "subtema": "Abordagem inicial",
                    "num_questions": 7,
                }
            return None

        db.get_theme_stat.side_effect = exact_side
        embedder = _mock_embedder()
        stat, info = find_stat_with_subtema(
            "Trauma",
            "Atendimento",
            "atendimento",
            None,
            db,
            embedder,
            equivalencia="Trauma | Abordagem inicial",
        )
        assert stat is not None
        assert stat["subtema"] == "Abordagem inicial"
        assert info.method == MATCH_EXACT


# --- retry_low_score: equivalência opens free upgrade ----------------------


class TestRetryLowScoreEquivalencia:
    def test_equivalencia_exact_upgrades_low_score(self):
        db = _empty_db()
        db.get_theme_stat.side_effect = lambda t, s=None, **kw: (
            {
                "tema": "Trauma",
                "subtema": "Abordagem inicial",
                "num_questions": 7,
                "institution": "FAMERP",
            }
            if t == "Trauma" and s == "Abordagem inicial"
            else None
        )
        db.get_questions_by_institution.return_value = {"FAMERP": 7}
        embedder = _mock_embedder()

        original = ReconciledRow(
            input_tema="Politraumatizado | Atendimento",
            input_equivalencia="Trauma | Abordagem inicial",
            normalized_tema="politraumatizado",
            normalized_subtema="atendimento",
            questions_by_institution={},
            match_method=MATCH_SEMANTIC,
            match_score=0.40,
        )
        row_input = {
            "tema": "Politraumatizado",
            "subtema": "Atendimento",
            "equivalencia": "Trauma | Abordagem inicial",
        }
        retried = retry_low_score(row_input, original, embedder, db)
        assert retried is not None
        assert retried.normalized_tema == "Trauma"
        assert retried.normalized_subtema == "Abordagem inicial"
        assert retried.match_method == MATCH_EXACT
        assert retried.match_score == 1.0
