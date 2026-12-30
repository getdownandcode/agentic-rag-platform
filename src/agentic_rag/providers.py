"""Native Gemini and Groq HTTP providers built directly on httpx."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, Protocol

import httpx

from agentic_rag.config import Settings
from agentic_rag.models import ProviderStatusEvent
from agentic_rag.sandbox_blob import reserve_model_attempt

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

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class UnverifiedAnswerError(ProviderResponseError):
    """The model did not return a verifiably grounded answer."""


class ChatDeadlineExceeded(TimeoutError):
    """Whole-request deadline, not exhausted provider quota."""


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


def _extract_error_detail(response: httpx.Response, api_key: str) -> str:
    detail = "unexpected HTTP error"
    try:
        payload = response.json()
    except ValueError:
        detail = response.text.strip() or detail
    else:
        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict) and isinstance(error_obj.get("message"), str):
                detail = error_obj["message"]
            elif isinstance(error_obj, str):
                detail = error_obj
    return detail.replace(api_key, "[redacted]")[:200]


_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:+-]{0,119}")
_ROUTING_ALIASES = {"openrouter/free", "openrouter/auto"}


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    provider: str,
    timeout_seconds: float,
) -> httpx.Response:
    # Admission failure must propagate: a storage/quota failure is not model failure.
    await asyncio.to_thread(reserve_model_attempt)
    try:
        # httpx's timeout is a socket inactivity limit, not a hard wall-clock limit.
        async with asyncio.timeout(timeout_seconds):
            return await client.post(url, headers=headers, json=payload)
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ProviderResponseError(f"{provider} request timed out") from exc
    except httpx.RequestError as exc:
        raise ProviderResponseError(f"{provider} request failed: {type(exc).__name__}") from exc


def _serving_model(reported: Any, configured: str, api_key: str) -> str:
    """Do not credit a dynamic routing alias or malformed response metadata as a model."""
    if reported is None:
        if configured.casefold() in _ROUTING_ALIASES:
            raise ProviderResponseError(
                "Provider did not identify the model serving the routing alias"
            )
        reported = configured
    if not isinstance(reported, str) or not _MODEL_ID_RE.fullmatch(reported.strip()):
        raise ProviderResponseError("Provider response contained a malformed model identifier")
    identifier = reported.strip()
    if identifier.casefold() in _ROUTING_ALIASES:
        raise ProviderResponseError("Provider did not identify the model serving the routing alias")
    if identifier == api_key or (len(api_key) >= 8 and api_key in identifier):
        raise ProviderResponseError("Provider response contained an invalid model identifier")
    return identifier


def _require_complete_generation(reason: Any) -> None:
    # Some compatible endpoints omit finish_reason on complete responses. When
    # furnished, reject length limits, moderation/filtering or tool-only results.
    if reason is not None and (
        not isinstance(reason, str) or reason.casefold() not in {"stop", "eos", "completed"}
    ):
        raise ProviderResponseError("Provider generation did not finish normally")


def _json_mode_incompatible(exc: ProviderResponseError) -> bool:
    if exc.status_code != 400:
        return False
    detail = str(exc).lower()
    return any(
        marker in detail
        for marker in (
            "json_validate_failed",
            "validate json",
            "response_format",
            "response format",
            "json_object",
            "json mode",
            "json schema",
            "structured output",
        )
    )


class GeminiProvider:
    """Native Google Gemini REST API client using httpx."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        key_slot: int | None = None,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ProviderConfigurationError("GEMINI_API_KEY is required for GeminiProvider")
        self._api_key = api_key.strip()
        self.key_slot = key_slot
        self.model = model.strip()
        self.last_model: str | None = None
        self.timeout_seconds = timeout_seconds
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
        response = await _post_json(
            self._client,
            url,
            headers,
            payload,
            provider="Gemini",
            timeout_seconds=self.timeout_seconds,
        )

        if response.status_code >= 400:
            detail = _extract_error_detail(response, self._api_key)
            raise ProviderResponseError(
                f"Gemini returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderResponseError("Gemini returned invalid JSON response body") from exc

        candidates = body.get("candidates") if isinstance(body, dict) else None
        if not isinstance(candidates, list) or not candidates:
            raise ProviderResponseError("Gemini response contained no candidates")

        first = candidates[0]
        if isinstance(first, dict):
            _require_complete_generation(first.get("finishReason"))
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
        self.last_model = _serving_model(body.get("modelVersion"), self.model, self._api_key)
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
        key_slot: int | None = None,
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ProviderConfigurationError("GROQ_API_KEY is required for GroqProvider")
        self._api_key = api_key.strip()
        self.key_slot = key_slot
        self.model = model.strip()
        self.last_model: str | None = None
        self.timeout_seconds = timeout_seconds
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
        response = await _post_json(
            self._client,
            url,
            headers,
            payload,
            provider="Groq",
            timeout_seconds=self.timeout_seconds,
        )

        if response.status_code >= 400:
            detail = _extract_error_detail(response, self._api_key)
            raise ProviderResponseError(
                f"Groq returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderResponseError("Groq returned invalid JSON response body") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("Groq response contained no choices")

        first = choices[0]
        if isinstance(first, dict):
            _require_complete_generation(first.get("finish_reason"))
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("Groq response contained empty message content")
        self.last_model = _serving_model(body.get("model"), self.model, self._api_key)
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
            if not _json_mode_incompatible(exc):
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
        self.last_model: str | None = None
        self.timeout_seconds = timeout_seconds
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
        response = await _post_json(
            self._client,
            url,
            headers,
            payload,
            provider="OpenRouter",
            timeout_seconds=self.timeout_seconds,
        )

        if response.status_code >= 400:
            detail = _extract_error_detail(response, self._api_key)
            raise ProviderResponseError(
                f"OpenRouter returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderResponseError("OpenRouter returned invalid JSON response body") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("OpenRouter response contained no choices")

        first = choices[0]
        if isinstance(first, dict):
            _require_complete_generation(first.get("finish_reason"))
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("OpenRouter response contained empty message content")
        self.last_model = _serving_model(body.get("model"), self.model, self._api_key)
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
            if not _json_mode_incompatible(exc):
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

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        on_status: Callable[[ProviderStatusEvent], Awaitable[None]] | None = None,
        deadline: float | None = None,
    ) -> None:
        if not providers:
            raise ValueError("FallbackProvider requires at least one provider")
        self.providers: list[LLMProvider] = list(providers)
        self._start_index = 0  # Request-scoped: do not retry failed primaries on every step.
        self.name = self.providers[0].name
        self.model = self.providers[0].model
        self.on_status = on_status
        self.deadline = deadline

    async def aclose(self) -> None:
        # A failed close must not leak every later provider's connection pool.
        await asyncio.gather(*(p.aclose() for p in self.providers), return_exceptions=True)

    async def _report(
        self,
        provider: LLMProvider,
        phase: Literal["trying", "failed", "responded"],
        *,
        status_code: int | None = None,
        has_next: bool = False,
        unverified: bool = False,
    ) -> None:
        if self.on_status is None:
            return
        labels = {"gemini": "Gemini", "groq": "Groq", "openrouter": "OpenRouter"}
        label = labels.get(provider.name, "Model")
        slot = getattr(provider, "key_slot", None)
        if slot is not None:
            label += f" · slot {slot}"
        model = getattr(provider, "last_model", None) if phase == "responded" else None
        model = model or provider.model
        # Never send raw response bodies, exception text, or credentials.
        model = (
            model
            if isinstance(model, str) and _MODEL_ID_RE.fullmatch(model)
            else "configured model"
        )
        if phase == "trying":
            message = f"Trying {label} ({model})…"
        elif phase == "responded":
            message = f"{label} ({model}) responded."
        else:
            if unverified:
                message = f"{label} did not produce verifiable citations."
            else:
                reason = "rate-limited" if status_code == 429 else "unavailable"
                message = f"{label} is {reason}."
            if has_next:
                message += " Trying the next configured provider…"
        await self.on_status(
            ProviderStatusEvent(
                phase=phase,
                provider=provider.name,
                model=model,
                message=message,
                slot=slot,
            )
        )

    async def reject_current_response(self) -> bool:
        """Advance past a profile whose final answer failed citation verification."""
        if self._start_index >= len(self.providers):
            return False
        provider = self.providers[self._start_index]
        self._start_index += 1
        has_next = self._start_index < len(self.providers)
        await self._report(provider, "failed", has_next=has_next, unverified=True)
        return has_next

    async def _run_with_fallback(self, fn_name: str, **kwargs: Any) -> Any:
        errors: list[str] = []
        for idx in range(self._start_index, len(self.providers)):
            provider = self.providers[idx]
            native = isinstance(provider, (GeminiProvider, GroqProvider, OpenRouterProvider))
            previous_timeout = provider.timeout_seconds if native else None
            if self.deadline is not None:
                remaining = self.deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise ChatDeadlineExceeded(
                        "Chat deadline reached before all profiles were tried"
                    )
                if native and previous_timeout is not None:
                    # Give every remaining profile a fair share, with headroom for
                    # quota reservation/response parsing. Only HTTP time is bounded
                    # here; admission errors still propagate as application errors.
                    share = 0.85 * remaining / (len(self.providers) - idx)
                    provider.timeout_seconds = min(previous_timeout, max(0.01, share))
            try:
                await self._report(provider, "trying")
                result = await getattr(provider, fn_name)(**kwargs)
                self._start_index = idx
                self.name = provider.name
                self.model = getattr(provider, "last_model", None) or provider.model
                await self._report(provider, "responded")
                return result
            except ProviderError as exc:
                self._start_index = idx + 1  # A failed account never repeats in this request.
                code = getattr(exc, "status_code", None)
                errors.append(f"{provider.name}: {type(exc).__name__}")
                has_next = idx + 1 < len(self.providers)
                await self._report(provider, "failed", status_code=code, has_next=has_next)
                logger.warning(
                    "LLM provider %s (slot %s, %s) failed (%s%s)%s",
                    provider.name,
                    getattr(provider, "key_slot", None),
                    provider.model,
                    type(exc).__name__,
                    f", HTTP {code}" if code is not None else "",
                    f"; falling back to {self.providers[idx + 1].name}" if has_next else "",
                )
            finally:
                if native and previous_timeout is not None:
                    provider.timeout_seconds = previous_timeout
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
        provider: bool(settings.configured_provider_profiles(provider))
        for provider in ("gemini", "groq", "openrouter")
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
        return "disabled"
    ordered = _ordered_provider_names(settings)
    if ordered:
        return ordered[0]
    return "unconfigured" if mode == "auto" else f"{mode} (unconfigured)"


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
    return ""


def describe_provider_profiles(settings: Settings) -> list[dict[str, str | int | None]]:
    """Expose the configured order without any credential values."""
    return [
        {"provider": name, "slot": slot}
        for name in _ordered_provider_names(settings)
        for slot, _ in settings.configured_provider_profiles(name)
    ]


def _instantiate_provider(
    name: str,
    settings: Settings,
    *,
    api_key: str,
    slot: int | None,
    http_client: httpx.AsyncClient | None = None,
) -> LLMProvider:
    if name == "gemini":
        return GeminiProvider(
            api_key=api_key,
            key_slot=slot,
            model=settings.gemini_model,
            base_url=settings.gemini_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            http_client=http_client,
        )
    if name == "groq":
        return GroqProvider(
            api_key=api_key,
            key_slot=slot,
            model=settings.groq_model,
            base_url=settings.groq_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            http_client=http_client,
        )
    if name == "openrouter":
        return OpenRouterProvider(
            api_key=api_key,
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
    ordered = _ordered_provider_names(settings)
    if not ordered:
        if mode != "auto":
            raise ProviderConfigurationError(
                f"No provider key configured for {mode} or its fallbacks"
            )
        return None
    instances = [
        _instantiate_provider(name, settings, api_key=key, slot=slot, http_client=http_client)
        for name in ordered
        for slot, key in settings.configured_provider_profiles(name)
    ]
    if len(instances) == 1:
        return instances[0]
    return FallbackProvider(instances)
