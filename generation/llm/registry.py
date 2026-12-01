"""Name -> provider class lookup. Providers register themselves on import."""

from generation.llm.base import LLMConfigError, LLMProvider

_PROVIDERS: dict[str, type[LLMProvider]] = {}


def register_provider(cls: type[LLMProvider]) -> type[LLMProvider]:
    key = cls.name.lower()
    if key in _PROVIDERS:
        raise ValueError(f"LLM provider '{key}' is already registered.")
    _PROVIDERS[key] = cls
    return cls


def get_provider(name: str) -> LLMProvider:
    try:
        return _PROVIDERS[name.lower()]()
    except KeyError:
        valid = ", ".join(available_providers()) or "(none registered)"
        raise LLMConfigError(
            f"Unknown LLM_PROVIDER '{name}'. Valid providers: {valid}"
        ) from None


def available_providers() -> list[str]:
    return sorted(_PROVIDERS)
