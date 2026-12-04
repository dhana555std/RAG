"""Anthropic Claude (and other Bedrock models) via langchain-aws.

Authenticates with the standard AWS credential chain (AWS_ACCESS_KEY_ID /
AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN, AWS_PROFILE, SSO or an instance
role), so no API key variable is needed. AWS_REGION selects the region.
"""

from langchain_core.language_models import BaseChatModel

from generation.llm.base import LLMConfigError, LLMProvider, LLMSettings
from generation.llm.registry import register_provider


@register_provider
class BedrockProvider(LLMProvider):
    name = "bedrock"
    # Cross-region inference profile; use a plain model id if your region needs it.
    default_model = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    api_key_env = None

    def build(self, settings: LLMSettings, api_key: str) -> BaseChatModel:
        from langchain_aws import ChatBedrockConverse

        region = settings.extra.get("AWS_REGION") or settings.extra.get(
            "AWS_DEFAULT_REGION"
        )
        if not region:
            raise LLMConfigError(
                "AWS_REGION is not set. It is required when LLM_PROVIDER=bedrock. "
                "Add it to your .env file (e.g. us-east-1)."
            )

        kwargs = {}
        if profile := settings.extra.get("AWS_PROFILE"):
            kwargs["credentials_profile_name"] = profile

        return ChatBedrockConverse(
            model=settings.model,
            region_name=region,
            temperature=settings.temperature,
            **kwargs,
        )
