"""Build the configured chat model from environment settings."""

import os
from collections.abc import Mapping
from dataclasses import replace

from langchain_core.language_models import BaseChatModel

from generation.llm.base import LLMConfigError, LLMSettings
from generation.llm.registry import get_provider

DEFAULT_PROVIDER = "grok"

# Optional provider-specific settings forwarded to LLMSettings.extra.
EXTRA_ENV_KEYS = ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE")


def load_llm_settings(env: Mapping[str, str] | None = None) -> LLMSettings:
    env = os.environ if env is None else env

    provider = (env.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    model = (env.get("LLM_MODEL") or "").strip() or None

    raw_temperature = (env.get("LLM_TEMPERATURE") or "0").strip()
    try:
        temperature = float(raw_temperature)
    except ValueError:
        raise LLMConfigError(
            f"LLM_TEMPERATURE must be a number, got '{raw_temperature}'."
        ) from None

    extra = {k: v.strip() for k in EXTRA_ENV_KEYS if (v := env.get(k)) and v.strip()}
    return LLMSettings(
        provider=provider, model=model, temperature=temperature, extra=extra
    )


def create_llm(
    settings: LLMSettings | None = None,
    env: Mapping[str, str] | None = None,
) -> BaseChatModel:
    env = os.environ if env is None else env
    settings = settings or load_llm_settings(env)

    provider = get_provider(settings.provider)

    api_key = ""
    if provider.api_key_env:
        api_key = (env.get(provider.api_key_env) or "").strip()
    if provider.api_key_env and not api_key:
        raise LLMConfigError(
            f"{provider.api_key_env} is not set. It is required when "
            f"LLM_PROVIDER={provider.name}. Add it to your .env file."
        )

    if settings.model is None:
        settings = replace(settings, model=provider.default_model)

    return provider.build(settings, api_key)
