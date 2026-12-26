"""Unified LLM provider abstraction for Anthropic (SDK v2.x-safe), OpenAI, Ollama, and Mock."""

from __future__ import annotations

import logging
import re
from typing import Protocol

from src.config import Settings

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    provider_name: str
    model_name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class AnthropicProvider:
    """Uses Anthropic Python SDK. Intentionally omits temperature/top_p/top_k for API 2026-10-21+."""

    provider_name = "anthropic"

    def __init__(self, api_key: str, model: str, max_tokens: int = 1024, timeout: float = 45.0):
        import anthropic

        self.model_name = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        msg = self._client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        parts = [block.text for block in msg.content if getattr(block, "type", None) == "text"]
        return "\n".join(parts).strip()


class OpenAIProvider:
    """Compatible with OpenAI API and OpenAI-compatible endpoints (including Ollama /v1)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        provider_name: str = "openai",
        base_url: str | None = None,
        max_tokens: int = 1024,
        timeout: float = 45.0,
    ):
        from openai import OpenAI

        self.provider_name = provider_name
        self.model_name = model
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        kwargs = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # Newer OpenAI reasoning/dotted models prefer max_completion_tokens; Ollama uses max_tokens
        if self.provider_name == "openai":
            kwargs["max_completion_tokens"] = self.max_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens

        resp = self._client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()


class MockLLMProvider:
    """Deterministic extractive fallback for offline tests & zero-key CI runs."""

    provider_name = "mock"
    model_name = "extractive-mock-v1"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        match = re.search(r"<retrieved_context>(.*?)</retrieved_context>", user_prompt, re.S)
        if not match or not match.group(1).strip():
            return "INSUFFICIENT_CONTEXT: The provided internal documents do not contain enough information to answer this question."
        blocks = re.findall(r"\[(S\d+)\][^\n]*\n(.*?)(?=\n\[S\d+\]|\Z)", match.group(1).strip(), re.S)
        if not blocks:
            return "INSUFFICIENT_CONTEXT: The provided internal documents do not contain enough information to answer this question."
        tag, body = blocks[0]
        snippet = " ".join(body.strip().split())[:350]
        return f"Based on the retrieved documentation, {snippet} [{tag}]"


def build_llm_provider(settings: Settings) -> LLMClient:
    provider = settings.llm_provider
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            logger.warning("ANTHROPIC_API_KEY not set — falling back to mock extractive LLM.")
            return MockLLMProvider()
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            max_tokens=settings.llm_max_output_tokens,
            timeout=settings.llm_timeout_seconds,
        )
    if provider == "openai":
        if not settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set — falling back to mock extractive LLM.")
            return MockLLMProvider()
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            provider_name="openai",
            base_url=settings.openai_base_url or None,
            max_tokens=settings.llm_max_output_tokens,
            timeout=settings.llm_timeout_seconds,
        )
    if provider == "ollama":
        return OpenAIProvider(
            api_key="ollama",
            model=settings.ollama_model,
            provider_name="ollama",
            base_url=settings.ollama_base_url,
            max_tokens=settings.llm_max_output_tokens,
            timeout=settings.llm_timeout_seconds,
        )
    return MockLLMProvider()
