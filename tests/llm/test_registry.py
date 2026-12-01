import pytest

from generation.llm import registry
from generation.llm.base import LLMConfigError, LLMProvider
from generation.llm.registry import available_providers, get_provider, register_provider


@pytest.fixture(autouse=True)
def restore_registry():
    snapshot = dict(registry._PROVIDERS)
    yield
    registry._PROVIDERS.clear()
    registry._PROVIDERS.update(snapshot)


def _make_provider(provider_name: str) -> type[LLMProvider]:
    class FakeProvider(LLMProvider):
        name = provider_name
        default_model = "fake-model"
        api_key_env = "FAKE_KEY"

        def build(self, settings, api_key):
            return None

    return FakeProvider


def test_registered_provider_is_returned():
    fake_cls = register_provider(_make_provider("fake"))

    assert isinstance(get_provider("fake"), fake_cls)
    assert "fake" in available_providers()


def test_unknown_provider_lists_valid_names():
    register_provider(_make_provider("fake"))

    with pytest.raises(LLMConfigError, match="fake"):
        get_provider("nope")


def test_duplicate_name_rejected():
    register_provider(_make_provider("fake"))

    with pytest.raises(ValueError):
        register_provider(_make_provider("fake"))
