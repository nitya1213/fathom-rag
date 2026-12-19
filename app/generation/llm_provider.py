"""LLM provider abstraction.

Providers speak a minimal chat interface (list of ``{"role", "content"}`` messages) and
are implemented with plain HTTP so the request/response contract is visible:

* ``OpenAICompatibleProvider`` - any server exposing ``/v1/chat/completions``
  (OpenAI, Azure-compatible gateways, vLLM, LM Studio, Groq, Together, ...).
* ``OllamaProvider`` - local inference through Ollama's ``/api/chat``.
* ``MockLLMProvider`` - deterministic, scripted responses for tests.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator

import httpx

from app.core.config import Settings
from app.core.exceptions import LLMNotConfiguredError, LLMProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

Message = dict[str, str]

LLM_SETUP_HELP = (
    "No LLM provider is configured, so answers are composed extractively from the retrieved source "
    "sentences. To enable generated answers set LLM_PROVIDER=openai (with OPENAI_API_KEY, optional "
    "OPENAI_BASE_URL/OPENAI_MODEL) or LLM_PROVIDER=ollama (with OLLAMA_BASE_URL/OLLAMA_MODEL) in .env."
)


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str: ...

    @abstractmethod
    def stream(
        self, messages: list[Message], *, temperature: float | None = None, max_tokens: int | None = None
    ) -> Iterator[str]: ...

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"

    def generate_json(self, messages: list[Message], **kwargs) -> dict:
        """Generate and parse a JSON object (tolerates code fences around the JSON)."""
        raw = self.generate(messages, json_mode=True, **kwargs)
        return parse_json_object(raw)


def parse_json_object(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMProviderError("LLM did not return a JSON object.")
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMProviderError(f"LLM returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMProviderError("LLM JSON response is not an object.")
    return value


class OpenAICompatibleProvider(LLMProvider):
    name = "openai"

    def __init__(
        self, api_key: str | None, base_url: str, model: str, temperature: float, max_tokens: int, timeout: float
    ) -> None:
        if not api_key and "api.openai.com" in base_url:
            raise LLMNotConfiguredError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def _payload(self, messages, temperature, max_tokens, stream: bool, json_mode: bool = False) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def generate(self, messages, *, temperature=None, max_tokens=None, json_mode=False) -> str:
        try:
            response = self._client.post(
                "/chat/completions", json=self._payload(messages, temperature, max_tokens, False, json_mode)
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"] or ""
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(f"LLM API returned HTTP {exc.response.status_code}.") from exc
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMProviderError(f"LLM request failed: {type(exc).__name__}.") from exc

    def stream(self, messages, *, temperature=None, max_tokens=None) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST", "/chat/completions", json=self._payload(messages, temperature, max_tokens, True)
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(f"LLM API returned HTTP {exc.response.status_code}.") from exc
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMProviderError(f"LLM streaming failed: {type(exc).__name__}.") from exc


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, model: str, temperature: float, max_tokens: int, timeout: float) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def _payload(self, messages, temperature, max_tokens, stream: bool, json_mode: bool = False) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        return payload

    def generate(self, messages, *, temperature=None, max_tokens=None, json_mode=False) -> str:
        try:
            response = self._client.post(
                "/api/chat", json=self._payload(messages, temperature, max_tokens, False, json_mode)
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(f"Ollama returned HTTP {exc.response.status_code} (is the model pulled?).") from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMProviderError(f"Ollama request failed ({type(exc).__name__}); is Ollama running?") from exc

    def stream(self, messages, *, temperature=None, max_tokens=None) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST", "/api/chat", json=self._payload(messages, temperature, max_tokens, True)
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if content := data.get("message", {}).get("content"):
                        yield content
                    if data.get("done"):
                        break
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(f"Ollama returned HTTP {exc.response.status_code}.") from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMProviderError(f"Ollama streaming failed ({type(exc).__name__}).") from exc


class MockLLMProvider(LLMProvider):
    """Deterministic provider for tests.

    ``responder`` receives the message list and returns the reply; by default the mock
    answers with the first sentence of context passage [1] and cites it.
    """

    name = "mock"

    def __init__(self, responder: Callable[[list[Message]], str] | None = None, model: str = "mock-1") -> None:
        self.model = model
        self.responder = responder or _default_mock_responder
        self.calls: list[list[Message]] = []

    def generate(self, messages, *, temperature=None, max_tokens=None, json_mode=False) -> str:
        self.calls.append(messages)
        return self.responder(messages)

    def stream(self, messages, *, temperature=None, max_tokens=None) -> Iterator[str]:
        for token in self.generate(messages).split(" "):
            yield token + " "


def _default_mock_responder(messages: list[Message]) -> str:
    prompt = messages[-1]["content"]
    marker = prompt.find("[1]")
    if marker == -1:
        return "The knowledge base does not contain sufficient information to answer this question."
    body = prompt[marker:].split("\n", 2)
    text = body[1] if len(body) > 1 else ""
    first_sentence = text.split(". ")[0].strip().rstrip(".")
    return f"{first_sentence}. [1]"


def create_llm_provider(settings: Settings) -> LLMProvider | None:
    """Build the configured provider, or ``None`` when ``LLM_PROVIDER=none``."""
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "openai":
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return OpenAICompatibleProvider(
            key,
            settings.openai_base_url,
            settings.openai_model,
            settings.llm_temperature,
            settings.llm_max_tokens,
            settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            settings.ollama_base_url,
            settings.ollama_model,
            settings.llm_temperature,
            settings.llm_max_tokens,
            settings.llm_timeout_seconds,
        )
    raise LLMNotConfiguredError(f"Unknown LLM provider '{settings.llm_provider}'.")
