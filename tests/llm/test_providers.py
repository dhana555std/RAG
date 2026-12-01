from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_xai import ChatXAI

from generation.llm import LLMSettings, available_providers, create_llm


def test_grok_builds_chatxai():
    llm = create_llm(LLMSettings("grok", "grok-test", 0.2), env={"XAI_API_KEY": "k"})

    assert isinstance(llm, ChatXAI)
    assert llm.model_name == "grok-test"
    assert llm.temperature == 0.2


def test_gemini_builds_chat_google():
    llm = create_llm(LLMSettings("gemini", "gemini-test", 0.3), env={"GOOGLE_API_KEY": "k"})

    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model.endswith("gemini-test")
    assert llm.temperature == 0.3


def test_builtins_registered():
    assert {"grok", "gemini"} <= set(available_providers())
