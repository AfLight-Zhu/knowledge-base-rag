"""配置与快速失败测试。"""

import pytest

from kb_rag.config import Settings, get_settings
from kb_rag.errors import ConfigError


def test_demo_settings_defaults() -> None:
    s = Settings(mode="demo")
    assert s.embedding_provider == "local"
    assert s.llm_provider == "mock"
    assert s.retrieval_top_k > 0


def test_min_greater_than_max_rejected() -> None:
    with pytest.raises(ValueError):
        Settings(chunk_max_chars=200, chunk_min_chars=300)


def test_production_requires_api_key() -> None:
    with pytest.raises(ConfigError):
        Settings(mode="production", llm_provider="openai", llm_api_key="")


def test_demo_rejects_openai_provider() -> None:
    with pytest.raises(ConfigError):
        Settings(mode="demo", llm_provider="openai", llm_api_key="sk-demo-placeholder")


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b
