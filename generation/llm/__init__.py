"""
Pluggable LLM layer.

    from generation.llm import create_llm
    llm = create_llm()   # provider chosen by LLM_PROVIDER (default: grok)
"""

from generation.llm import providers  # noqa: F401  (registers built-ins)
from generation.llm.base import LLMConfigError, LLMProvider, LLMSettings
from generation.llm.factory import create_llm, load_llm_settings
from generation.llm.registry import available_providers, register_provider

__all__ = [
    "LLMConfigError",
    "LLMProvider",
    "LLMSettings",
    "available_providers",
    "create_llm",
    "load_llm_settings",
    "register_provider",
]
