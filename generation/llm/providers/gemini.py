"""Google Gemini via langchain-google-genai."""

from langchain_core.language_models import BaseChatModel

from generation.llm.base import LLMProvider, LLMSettings
from generation.llm.registry import register_provider


@register_provider
class GeminiProvider(LLMProvider):
    name = "gemini"
    default_model = "gemini-2.5-flash"
    api_key_env = "GOOGLE_API_KEY"

    def build(self, settings: LLMSettings, api_key: str) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.model,
            temperature=settings.temperature,
            google_api_key=api_key,
        )
