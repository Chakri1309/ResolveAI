import pytest

from app.config import BASE_DIR, Settings


def test_defaults_point_at_project_data_directories():
    settings = Settings(_env_file=None, llm_provider="auto", gemini_api_key=None)
    assert settings.app_name == "ResolveAI"
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.hf_model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert settings.retrieval_k == 5
    assert settings.min_relevance == 0.28
    assert settings.prompt_version == "v2"
    assert settings.chroma_dir == BASE_DIR / "data" / "chroma"
    assert settings.sqlite_path == BASE_DIR / "data" / "resolveai.db"
    assert settings.orders_path == BASE_DIR / "data" / "orders.json"
    assert settings.documents_dir == BASE_DIR / "data" / "documents"
    assert settings.eval_questions_path == BASE_DIR / "data" / "eval" / "questions.json"
    assert settings.seed_documents is True


def test_auto_provider_uses_gemini_only_when_key_is_set():
    without_key = Settings(_env_file=None, llm_provider="auto", gemini_api_key=None)
    assert without_key.effective_provider() == "offline"
    with_key = Settings(_env_file=None, llm_provider="auto", gemini_api_key="test-key")
    assert with_key.effective_provider() == "gemini"


def test_explicit_provider_overrides_auto_detection():
    offline = Settings(_env_file=None, llm_provider="offline", gemini_api_key="test-key")
    assert offline.effective_provider() == "offline"
    hf = Settings(_env_file=None, llm_provider=" hf ", gemini_api_key=None)
    assert hf.effective_provider() == "hf"
    gemini = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="test-key")
    assert gemini.effective_provider() == "gemini"


def test_invalid_provider_configuration_raises():
    missing_key = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        missing_key.effective_provider()
    unknown = Settings(_env_file=None, llm_provider="mystery")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        unknown.effective_provider()
