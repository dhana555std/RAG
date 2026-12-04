"""
Contract every LLM provider implements.

To add a provider, subclass LLMProvider in a new module under
generation/llm/providers/, decorate it with @register_provider, and import
the module in providers/__init__.py. Nothing else changes (Open/Closed).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel


class LLMConfigError(ValueError):
    """The LLM is misconfigured (unknown provider, missing API key, bad value)."""


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str | None
    temperature: float
    extra: dict[str, str] = field(default_factory=dict)


class LLMProvider(ABC):
    name: str
    default_model: str
    # Env var holding the API key. None = the provider authenticates another
    # way (e.g. Bedrock uses the AWS credential chain) and no key is required.
    api_key_env: str | None = None

    @abstractmethod
    def build(self, settings: LLMSettings, api_key: str) -> BaseChatModel:
        """Return a ready-to-use LangChain chat model."""
