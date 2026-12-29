"""Native Gemini and Groq HTTP providers built directly on httpx."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from agentic_rag.config import Settings

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\r?\n?(.*?)\r?\n?```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class ProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class ProviderConfigurationError(ProviderError):
    """Raised when a requested provider lacks required configuration."""


class ProviderResponseError(ProviderError):
    """Raised when a provider HTTP request fails or returns invalid output."""


class LLMProvider(Protocol):
    """Minimal async protocol implemented by native HTTP providers."""

    name: str
    model: str

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str: ...

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating markdown fences or extra prose."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError as exc:
                raise ProviderResponseError(
                    f"Provider did not return valid JSON: {exc.msg}"
                ) from exc
        else:
            raise ProviderResponseError("Provider did not return valid JSON")
    if not isinstance(parsed, dict):
        raise ProviderResponseError("Provider JSON output must be a JSON object")
    return parsed


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:200] if text else "unexpected HTTP error"
    if isinstance(payload, dict):
        error_obj = payload.get("error")
        if isinstance(error_obj, dict) and isinstance(error_obj.get("message"), str):
            return error_obj["message"][:200]
        if isinstance(error_obj, str):
            return error_obj[:200]
    return "unexpected HTTP error"


class GeminiProvider:
    """Native Google Gemini REST API client using httpx."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ProviderConfigurationError("GEMINI_API_KEY is required for GeminiProvider")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self._owns_client = http_client is None
        self._client = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=timeout_seconds)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        if system_prompt.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        try:
            response = await self._client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderResponseError("Gemini request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderResponseError(f"Gemini request failed: {exc}") from exc

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise ProviderResponseError(f"Gemini returned HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderResponseError("Gemini returned invalid JSON response body") from exc

        candidates = body.get("candidates") if isinstance(body, dict) else None
        if not isinstance(candidates, list) or not candidates:
            raise ProviderResponseError("Gemini response contained no candidates")

        first = candidates[0]
        content = first.get("content") if isinstance(first, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise ProviderResponseError("Gemini response contained no content parts")

        texts: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)

        combined = "".join(texts).strip()
        if not combined:
            raise ProviderResponseError("Gemini response contained empty text output")
        return combined

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        raw = await self.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return parse_json_object(raw)


class GroqProvider:
    """Native Groq chat completions REST API client using httpx."""

    name = "groq"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ProviderConfigurationError("GROQ_API_KEY is required for GroqProvider")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self._owns_client = http_client is None
        self._client = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=timeout_seconds)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        try:
            response = await self._client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderResponseError("Groq request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderResponseError(f"Groq request failed: {exc}") from exc

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise ProviderResponseError(f"Groq returned HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderResponseError("Groq returned invalid JSON response body") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("Groq response contained no choices")

        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("Groq response contained empty message content")
        return content.strip()

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        try:
            raw = await self.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            return parse_json_object(raw)
        except ProviderResponseError as exc:
            err_lower = str(exc).lower()
            is_json_mode_400 = "http 400" in err_lower and any(
                marker in err_lower
                for marker in ("json_validate_failed", "validate json", "response_format", "json")
            )
            if not is_json_mode_400:
                raise
            raw = await self.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            return parse_json_object(raw)


class OpenRouterProvider:
    """Native OpenRouter chat completions REST API client using httpx."""

    name = "openrouter"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "openrouter/free",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ProviderConfigurationError(
                "OPENROUTER_API_KEY is required for OpenRouterProvider"
            )
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self._owns_client = http_client is None
        self._client = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=timeout_seconds)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "X-Title": "Agentic RAG Platform",
        }
        try:
            response = await self._client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderResponseError("OpenRouter request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderResponseError(f"OpenRouter request failed: {exc}") from exc

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise ProviderResponseError(
                f"OpenRouter returned HTTP {response.status_code}: {detail}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderResponseError("OpenRouter returned invalid JSON response body") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("OpenRouter response contained no choices")

        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("OpenRouter response contained empty message content")
        return content.strip()

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        try:
            raw = await self.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            return parse_json_object(raw)
        except ProviderResponseError as exc:
            if "http 400" not in str(exc).lower():
                raise
            raw = await self.generate_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            return parse_json_object(raw)


class FallbackProvider:
    """Tries configured LLM providers in order, failing over immediately on errors."""

    def __init__(self, providers: Sequence[LLMProvider]) -> None:
        if not providers:
            raise ValueError("FallbackProvider requires at least one provider")
        self.providers: list[LLMProvider] = list(providers)
        self.name = self.providers[0].name
        self.model = self.providers[0].model

    async def aclose(self) -> None:
        for provider in self.providers:
            await provider.aclose()

    async def _run_with_fallback(self, fn_name: str, **kwargs: Any) -> Any:
        errors: list[str] = []
        for idx, provider in enumerate(self.providers):
            try:
                result = await getattr(provider, fn_name)(**kwargs)
                self.name = provider.name
                self.model = provider.model
                return result
            except ProviderError as exc:
                errors.append(f"{provider.name}: {exc}")
                has_next = idx + 1 < len(self.providers)
                if has_next:
                    nxt = self.providers[idx + 1]
                    logger.warning(
                        "LLM provider %s (%s) failed; falling back to %s (%s): %s",
                        provider.name,
                        provider.model,
                        nxt.name,
                        nxt.model,
                        str(exc)[:180],
                    )
        raise ProviderResponseError("All LLM providers failed: " + " | ".join(errors))

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        return await self._run_with_fallback(
            "generate_text",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        return await self._run_with_fallback(
            "generate_json",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def _ordered_provider_names(settings: Settings) -> list[str]:
    configured: list[str] = []
    available = {
        "gemini": bool(settings.gemini_api_key),
        "groq": bool(settings.groq_api_key),
        "openrouter": bool(settings.openrouter_api_key),
    }
    mode = settings.llm_provider
    if mode == "none":
        return []
    priority = (
        [mode, *[name for name in ("gemini", "groq", "openrouter") if name != mode]]
        if mode in available
        else ["gemini", "groq", "openrouter"]
    )
    for name in priority:
        if available[name]:
            configured.append(name)
    return configured


def describe_active_provider(settings: Settings) -> str:
    """Describe which primary LLM provider will be used without raising or exposing secrets."""
    mode = settings.llm_provider
    if mode == "none":
        return "extractive"
    if mode == "gemini" and not settings.gemini_api_key:
        return "gemini (unconfigured)"
    if mode == "groq" and not settings.groq_api_key:
        return "groq (unconfigured)"
    if mode == "openrouter" and not settings.openrouter_api_key:
        return "openrouter (unconfigured)"
    ordered = _ordered_provider_names(settings)
    return ordered[0] if ordered else "extractive"


def describe_fallback_providers(settings: Settings) -> list[str]:
    """Return ordered fallback provider names configured after the primary provider."""
    ordered = _ordered_provider_names(settings)
    return ordered[1:]


def describe_active_model(settings: Settings) -> str:
    """Return the active primary LLM model name without exposing secrets."""
    active = describe_active_provider(settings)
    if active == "gemini":
        return settings.gemini_model
    if active == "groq":
        return settings.groq_model
    if active == "openrouter":
        return settings.openrouter_model
    return "extractive"


def _instantiate_provider(
    name: str,
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> LLMProvider:
    if name == "gemini":
        assert settings.gemini_api_key is not None
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            base_url=settings.gemini_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            http_client=http_client,
        )
    if name == "groq":
        assert settings.groq_api_key is not None
        return GroqProvider(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            base_url=settings.groq_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            http_client=http_client,
        )
    if name == "openrouter":
        assert settings.openrouter_api_key is not None
        return OpenRouterProvider(
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model,
            base_url=settings.openrouter_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            http_client=http_client,
        )
    raise ProviderConfigurationError(f"Unsupported LLM provider: {name!r}")


def build_provider(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> LLMProvider | None:
    """Instantiate the primary LLM provider wrapped in FallbackProvider when backups exist."""
    mode = settings.llm_provider
    if mode == "none":
        return None
    if mode == "gemini" and not settings.gemini_api_key:
        raise ProviderConfigurationError("GEMINI_API_KEY must be set when RAG_LLM_PROVIDER=gemini")
    if mode == "groq" and not settings.groq_api_key:
        raise ProviderConfigurationError("GROQ_API_KEY must be set when RAG_LLM_PROVIDER=groq")
    if mode == "openrouter" and not settings.openrouter_api_key:
        raise ProviderConfigurationError(
            "OPENROUTER_API_KEY must be set when RAG_LLM_PROVIDER=openrouter"
        )

    ordered = _ordered_provider_names(settings)
    if not ordered:
        return None
    instances = [_instantiate_provider(name, settings, http_client=http_client) for name in ordered]
    if len(instances) == 1:
        return instances[0]
    return FallbackProvider(instances)
