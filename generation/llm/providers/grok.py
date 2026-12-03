"""xAI Grok via langchain-xai (default provider)."""

from langchain_core.language_models import BaseChatModel

from generation.llm.base import LLMProvider, LLMSettings
from generation.llm.registry import register_provider


@register_provider
class GrokProvider(LLMProvider):
    name = "grok"
    default_model = "grok-4"
    api_key_env = "XAI_API_KEY"

    def build(self, settings: LLMSettings, api_key: str) -> BaseChatModel:
        from langchain_xai import ChatXAI

        return ChatXAI(
            model=settings.model,
            temperature=settings.temperature,
            xai_api_key=api_key,
        )
