"""Talk to a chat model over HTTP: local Ollama or any OpenAi-compatible API.

The OpenAI-compatible format is a de facto standard: OpenAI, Groq, Together, Gemini's
OpenAI endpoint, LM Studio and vLLM all accept it. So one small class covers most APIs
"""

from __future__ import annotations

from typing import Protocol

import httpx

from secdocs_rag.config import Settings

Message = dict[str, str] # {"role": "system" | "user" | "assistant". "content": "..."}


class LLM(Protocol):
    model: str

    def chat(self, messages: list[Message], temperature: float = 0.0) -> str: ...


class OllamaLLM:
    def __init__(self, model: str, base_url: str, timeout: float = 120.0) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/api/chat"
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[Message], temperature: float = 0.0) -> str:
        response = self._client.post(
            self.url,
            json={
                "model":self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


class OpenAICompatibleLLM:
    def __int__(self, model: str, base_url: str, api_key: str, timeout: float = 120.0) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[Message], temperature: float = 0.0) -> str:
        response = self._client.post(
            self.url,
            headers=self.headers,
            json={"model": self.model, "messages": messages, "temperature": temperature},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def make_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings.llm_model, settings.ollama_url, settings.request_timeout)
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(
            settings.llm_model,
            settings.openai_base_url,
            settings.openai_api_key,
            settings.request_timeout,
        )
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")