import pytest
from langchain_core.language_models import FakeListChatModel

from generation.llm import LLMConfigError, LLMSettings, create_llm, load_llm_settings
from generation.llm import registry
from generation.llm.base import LLMProvider
from generation.llm.registry import register_provider


@pytest.fixture
def restore_registry():
    snapshot = dict(registry._PROVIDERS)
    yield
    registry._PROVIDERS.clear()
    registry._PROVIDERS.update(snapshot)


def test_defaults_to_grok():
    settings = load_llm_settings({})

    assert settings.provider == "grok"
    assert settings.model is None
    assert settings.temperature == 0.0


def test_provider_name_normalised():
    assert load_llm_settings({"LLM_PROVIDER": " Grok "}).provider == "grok"


def test_blank_model_means_default():
    assert load_llm_settings({"LLM_MODEL": "  "}).model is None


def test_bad_temperature():
    with pytest.raises(LLMConfigError):
        load_llm_settings({"LLM_TEMPERATURE": "hot"})


def test_missing_key_names_env_var():
    with pytest.raises(LLMConfigError, match="XAI_API_KEY"):
        create_llm(LLMSettings("grok", None, 0), env={})


def test_new_provider_needs_no_factory_change(restore_registry):
    received = {}

    @register_provider
    class FakeProvider(LLMProvider):
        name = "fake"
        default_model = "fake-default"
        api_key_env = "FAKE_KEY"

        def build(self, settings, api_key):
            received["model"] = settings.model
            received["api_key"] = api_key
            return FakeListChatModel(responses=["hi"])

    llm = create_llm(LLMSettings("fake", None, 0), env={"FAKE_KEY": "k"})

    assert llm.invoke("x").content == "hi"
    assert received == {"model": "fake-default", "api_key": "k"}
