"""Configuration parsing and startup validation."""
import pytest

from src import config


@pytest.fixture
def clean_errors(monkeypatch):
    monkeypatch.setattr(config, "CONFIG_ERRORS", [])
    return config.CONFIG_ERRORS


def test_env_int_parses_and_validates_range(monkeypatch, clean_errors):
    monkeypatch.setenv("X_INT", "7")
    assert config._env_int("X_INT", 3, 1, 10) == 7
    monkeypatch.setenv("X_INT", "abc")
    assert config._env_int("X_INT", 3, 1, 10) == 3
    monkeypatch.setenv("X_INT", "99")
    assert config._env_int("X_INT", 3, 1, 10) == 3
    assert len(clean_errors) == 2


def test_env_float_and_bool(monkeypatch, clean_errors):
    monkeypatch.setenv("X_F", "0.3")
    assert config._env_float("X_F", 0.5, 0.0, 1.0) == 0.3
    for raw, expected in [("true", True), ("0", False), ("YES", True), ("off", False)]:
        monkeypatch.setenv("X_B", raw)
        assert config._env_bool("X_B", not expected) is expected
    monkeypatch.setenv("X_B", "maybe")
    assert config._env_bool("X_B", True) is True
    assert clean_errors == ["X_B='maybe' is not a boolean (use true/false)"]


def test_validate_config_reports_every_problem(monkeypatch, clean_errors):
    clean_errors.append("DENSE_K='x' is not an integer")
    monkeypatch.setattr(config, "GRADING_LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 600)
    monkeypatch.setattr(config, "DENSE_WEIGHT", 0.0)
    monkeypatch.setattr(config, "SPARSE_WEIGHT", 0.0)
    with pytest.raises(config.ConfigError) as exc:
        config.validate_config()
    msg = str(exc.value)
    for fragment in ("DENSE_K", "GRADING_LLM_PROVIDER", "CHUNK_OVERLAP", "cannot both be 0"):
        assert fragment in msg


def test_validate_config_passes_with_defaults(clean_errors):
    config.validate_config()


def test_missing_and_placeholder_keys_are_reported_without_values(monkeypatch):
    monkeypatch.setattr(config, "GRADING_LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GENERATION_LLM_PROVIDER", "google")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")
    with pytest.raises(config.ConfigError) as exc:
        config.check_required_api_keys()
    msg = str(exc.value)
    assert "GROQ_API_KEY" in msg and "GOOGLE_API_KEY" in msg
    assert "your_google_api_key_here" not in msg


def test_tavily_key_required_only_when_web_search_enabled(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_realistic_value_123")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza_realistic_value_123")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", False)
    config.check_required_api_keys()
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", True)
    with pytest.raises(config.ConfigError, match="TAVILY_API_KEY"):
        config.check_required_api_keys()


def test_public_settings_contain_no_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecretvalue123")
    assert "gsk_supersecretvalue123" not in repr(config.public_settings())


def test_web_search_is_disabled_by_default():
    import importlib
    import os

    if "WEB_SEARCH_ENABLED" in os.environ:
        pytest.skip("WEB_SEARCH_ENABLED set in the environment")
    fresh = importlib.reload(config)
    try:
        assert fresh.WEB_SEARCH_ENABLED is False
    finally:
        importlib.reload(config)
