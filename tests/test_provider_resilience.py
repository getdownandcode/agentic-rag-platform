"""Regression cases exercising actual provider HTTP adapters without network access."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from agentic_rag.providers import (
    FallbackProvider,
    GeminiProvider,
    GroqProvider,
    OpenRouterProvider,
    ProviderResponseError,
)


def gemini_response(*, model=None, reason="STOP"):
    payload = {
        "candidates": [
            {
                "finishReason": reason,
                "content": {"parts": [{"text": '{"ok":true}'}]},
            }
        ]
    }
    if model is not None:
        payload["modelVersion"] = model
    return httpx.Response(200, json=payload)


def chat_response(*, model=None, reason="stop"):
    payload = {"choices": [{"finish_reason": reason, "message": {"content": '{"ok":true}'}}]}
    if model is not None:
        payload["model"] = model
    return httpx.Response(200, json=payload)


def test_malformed_model_provenance_fails_over_without_crashing_status() -> None:
    events = []
    observed = []

    async def status(event):
        events.append(event.model_dump())

    def handle(request):
        observed.append(request.url.host)
        if "generativelanguage" in request.url.host:
            return gemini_response(model={"unexpected": "structure"})
        return chat_response(model="verified-groq-model")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            chain = FallbackProvider(
                [
                    GeminiProvider(api_key="fake-gemini-key", http_client=client),
                    GroqProvider(api_key="fake-groq-key", http_client=client),
                ],
                on_status=status,
            )
            result = await chain.generate_json(system_prompt="JSON", user_prompt="fictional")
            assert result == {"ok": True}
            assert chain.name == "groq"
            assert chain.model == "verified-groq-model"

    asyncio.run(run())
    assert observed == ["generativelanguage.googleapis.com", "api.groq.com"]
    assert [(e["provider"], e["phase"]) for e in events] == [
        ("gemini", "trying"),
        ("gemini", "failed"),
        ("groq", "trying"),
        ("groq", "responded"),
    ]


def test_openrouter_alias_is_not_actual_answer_model_when_metadata_missing() -> None:
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: chat_response())
        ) as client:
            provider = OpenRouterProvider(
                api_key="fake-openrouter-key", model="openrouter/free", http_client=client
            )
            with pytest.raises(ProviderResponseError):
                await provider.generate_json(system_prompt="JSON", user_prompt="fictional")

    asyncio.run(run())


def test_openrouter_invalid_model_is_not_retried_as_non_json() -> None:
    attempts = []

    def handle(request):
        attempts.append(request)
        return httpx.Response(400, json={"error": {"message": "Model not found"}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = OpenRouterProvider(
                api_key="fake-openrouter-key", model="missing/model", http_client=client
            )
            with pytest.raises(ProviderResponseError):
                await provider.generate_json(system_prompt="JSON", user_prompt="fictional")

    asyncio.run(run())
    assert len(attempts) == 1


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_truncated_chat_completion_not_credited_even_if_json_parses(reason) -> None:
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: chat_response(model="fake-model", reason=reason)
            )
        ) as client:
            provider = GroqProvider(api_key="fake-groq-key", http_client=client)
            with pytest.raises(ProviderResponseError):
                await provider.generate_json(system_prompt="JSON", user_prompt="fictional")

    asyncio.run(run())


def test_provider_wall_clock_deadline_fails_over_even_if_transport_does_not_timeout() -> None:
    received = []

    async def handle(request):
        received.append(request.url.host)
        if "generativelanguage" in request.url.host:
            # Models a response slowly arriving without hitting a socket inactivity timeout.
            await asyncio.sleep(0.1)
            return gemini_response(model="fake-gemini-model")
        return chat_response(model="fake-groq-model")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            chain = FallbackProvider(
                [
                    GeminiProvider(
                        api_key="fake-gemini-key", timeout_seconds=0.02, http_client=client
                    ),
                    GroqProvider(api_key="fake-groq-key", timeout_seconds=0.2, http_client=client),
                ]
            )
            assert await chain.generate_json(system_prompt="JSON", user_prompt="fictional") == {
                "ok": True
            }
            assert chain.name == "groq"

    asyncio.run(run())
    assert received == ["generativelanguage.googleapis.com", "api.groq.com"]


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "SAFETY", "RECITATION"])
def test_gemini_incomplete_finish_is_not_accepted(reason) -> None:
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: gemini_response(reason=reason))
        ) as client:
            provider = GeminiProvider(api_key="fake-gemini-key", http_client=client)
            with pytest.raises(ProviderResponseError):
                await provider.generate_json(system_prompt="JSON", user_prompt="fictional")

    asyncio.run(run())


def test_openrouter_explicit_json_incompatibility_keeps_bounded_retry() -> None:
    import json

    bodies = []

    def handle(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("response_format"):
            return httpx.Response(
                400, json={"error": {"message": "response_format json_object not supported"}}
            )
        return chat_response(model="actual/free-route-model")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = OpenRouterProvider(
                api_key="fake-openrouter-key", model="openrouter/free", http_client=client
            )
            assert await provider.generate_json(system_prompt="JSON", user_prompt="fictional") == {
                "ok": True
            }
            assert provider.last_model == "actual/free-route-model"

    asyncio.run(run())
    assert len(bodies) == 2
    assert "response_format" in bodies[0]
    assert "response_format" not in bodies[1]


def test_provider_close_failure_does_not_skip_later_clients() -> None:
    closed = []

    class Fake:
        name = "fake"
        model = "fake-model"

        def __init__(self, n):
            self.n = n

        async def aclose(self):
            closed.append(self.n)
            if self.n == 1:
                raise RuntimeError("fictional close failure")

    asyncio.run(FallbackProvider([Fake(1), Fake(2), Fake(3)]).aclose())
    assert sorted(closed) == [1, 2, 3]


def test_fair_wall_clock_budget_attempts_all_seven_stalled_profiles() -> None:
    attempts = []
    cancellations = []
    budget = 1.5

    async def handle(request):
        profile = request.headers.get("x-goog-api-key") or request.headers["authorization"]
        attempts.append(profile)
        try:
            await asyncio.Event().wait()  # A stalled response never completes on its own.
        except asyncio.CancelledError:
            cancellations.append(profile)
            raise

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            profiles = (
                [
                    GeminiProvider(api_key=f"fake-gemini-slot{i}", key_slot=i, http_client=client)
                    for i in (3, 2, 1)
                ]
                + [
                    GroqProvider(api_key=f"fake-groq-slot{i}", key_slot=i, http_client=client)
                    for i in (3, 2, 1)
                ]
                + [OpenRouterProvider(api_key="fake-openrouter", http_client=client)]
            )
            deadline = asyncio.get_running_loop().time() + budget
            chain = FallbackProvider(profiles, deadline=deadline)
            # Cancellation delivery/cleanup can run just after a deadline when CI is busy.
            # Give the scheduler headroom, but fail on a hang or a different error.
            with pytest.raises(ProviderResponseError, match="All LLM providers failed"):
                await asyncio.wait_for(
                    chain.generate_json(system_prompt="JSON", user_prompt="fictional"),
                    timeout=2 * budget,
                )

    asyncio.run(run())
    assert attempts == [
        "fake-gemini-slot3",
        "fake-gemini-slot2",
        "fake-gemini-slot1",
        "Bearer fake-groq-slot3",
        "Bearer fake-groq-slot2",
        "Bearer fake-groq-slot1",
        "Bearer fake-openrouter",
    ]
    assert cancellations == attempts
