"""Pengujian unit untuk modul core (cognitive, latex, settings)."""

from __future__ import annotations

import pytest

from config.settings import Settings
from src.core.cognitive import (
    LEARNING_TYPES,
    VALID_COGNITIVE_TYPES,
    cognitive_label,
    extract_learning_type,
    is_valid_cognitive_type,
    mastery_score_from_code,
    parse_mastery_code,
    score_to_mastery_level,
)
from src.core.latex import is_code_like, normalize_latex


def test_cognitive_schema_completeness():
    assert len(LEARNING_TYPES) == 8
    assert len(VALID_COGNITIVE_TYPES) == 48
    assert is_valid_cognitive_type("1PAR")
    assert is_valid_cognitive_type("6tgi")
    assert not is_valid_cognitive_type("7PAR")
    assert not is_valid_cognitive_type("INVALID")


def test_parse_and_label_cognitive_codes():
    level, lt = parse_mastery_code("4TGI")
    assert level == 4
    assert lt == "TGI"
    assert extract_learning_type("3PAR") == "PAR"
    assert extract_learning_type("PAR") == "PAR"
    assert mastery_score_from_code("6PAR") == 0.97
    assert score_to_mastery_level(0.76) == 4
    assert "Level 3" in cognitive_label("3TAR")
    with pytest.raises(ValueError):
        parse_mastery_code("9XYZ")


def test_latex_normalization_preserves_code_blocks():
    raw = "Rumus $x^2 + 1$ dan $$\\frac{a}{b}$$ serta `price = $10`."
    normalized = normalize_latex(raw)
    assert r"\(x^2 + 1\)" in normalized
    assert r"\[\frac{a}{b}\]" in normalized
    assert "`price = $10`" in normalized


def test_code_detection():
    assert is_code_like("for i in range(5):\n    print(i)")
    assert is_code_like("```python\nx = 1\n```")
    assert not is_code_like("Apa pengertian dekomposisi dalam Computational Thinking?")


def test_settings_paths_exist():
    settings = Settings()
    assert settings.materials_dir.is_dir()
    assert settings.datasets_dir.is_dir()
    assert settings.frontend_dir.is_dir()
