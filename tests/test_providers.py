"""Tests for native httpx Gemini and Groq providers."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agentic_rag.config import Settings
from agentic_rag.providers import (
    FallbackProvider,
    GeminiProvider,
    GroqProvider,
    OpenRouterProvider,
    ProviderConfigurationError,
    ProviderResponseError,
    build_provider,
    describe_active_provider,
    describe_fallback_providers,
    describe_provider_profiles,
    parse_json_object,
)


def test_parse_json_object_handles_fences_and_rejects_invalid_input() -> None:
    assert parse_json_object('```json\n{"action": "answer"}\n```') == {"action": "answer"}
    assert parse_json_object('Here is the result: {"action": "answer"} thanks.') == {
        "action": "answer"
    }
    with pytest.raises(ProviderResponseError):
        parse_json_object("not json")
    with pytest.raises(ProviderResponseError):
        parse_json_object('["list", "not", "object"]')


def test_gemini_provider_calls_native_endpoint_and_skips_thought_parts() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key_header"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal reasoning", "thought": True},
                                {"text": '{"answer": "ok", "citations": []}'},
                            ]
                        }
                    }
                ]
            },
        )

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = GeminiProvider(
                api_key="gem-test-key",
                model="gemini-2.5-flash",
                base_url="https://generativelanguage.googleapis.com/v1beta/",
                http_client=client,
            )
            return await provider.generate_json(
                system_prompt="Return JSON.",
                user_prompt="Hello",
            )

    result = asyncio.run(run())
    assert result == {"answer": "ok", "citations": []}
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert "gem-test-key" not in str(captured["url"])
    assert captured["api_key_header"] == "gem-test-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["systemInstruction"] == {"parts": [{"text": "Return JSON."}]}
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_provider_surfaces_http_error_without_leaking_key() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"error": {"message": "Permission denied for super-secret"}},
        )

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = GeminiProvider(api_key="super-secret", http_client=client)
            await provider.generate_text(system_prompt="", user_prompt="hi")

    with pytest.raises(ProviderResponseError) as exc_info:
        asyncio.run(run())
    assert "HTTP 403" in str(exc_info.value)
    assert "Permission denied" in str(exc_info.value)
    assert "super-secret" not in str(exc_info.value)


def test_groq_provider_calls_native_endpoint() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"action": "search_documents", "years": [2024]}'}}
                ]
            },
        )

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = GroqProvider(
                api_key="groq-test-key",
                model="llama-3.3-70b-versatile",
                http_client=client,
            )
            return await provider.generate_json(
                system_prompt="Be concise.",
                user_prompt="Plan",
            )

    result = asyncio.run(run())
    assert result == {"action": "search_documents", "years": [2024]}
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == "Bearer groq-test-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0]["role"] == "system"


def test_groq_provider_handles_empty_choices() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = GroqProvider(api_key="k", http_client=client)
            await provider.generate_text(system_prompt="", user_prompt="hi")

    with pytest.raises(ProviderResponseError, match="no choices"):
        asyncio.run(run())


def test_groq_retries_without_json_mode_on_400_json_validate_failed() -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Failed to validate JSON (json_validate_failed)"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": 'Result: {"answer": "ok"}'}}]},
        )

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = GroqProvider(
                api_key="groq-test-key",
                model="openai/gpt-oss-120b",
                http_client=client,
            )
            return await provider.generate_json(system_prompt="Return JSON.", user_prompt="Hi")

    result = asyncio.run(run())
    assert result == {"answer": "ok"}
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_openrouter_provider_calls_endpoint_without_leaking_key() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "model": "example/free-serving-model",
                "choices": [{"message": {"content": '{"ok": true}'}}],
            },
        )

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = OpenRouterProvider(
                api_key="or-secret",
                model="openrouter/free",
                http_client=client,
            )
            return await provider.generate_json(system_prompt="JSON", user_prompt="ping")

    assert asyncio.run(run()) == {"ok": True}
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == "Bearer or-secret"


def test_fallback_provider_fails_over_and_updates_active_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "generativelanguage" in host:
            return httpx.Response(429, json={"error": {"message": "quota exceeded"}})
        if "api.groq.com" in host:
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        return httpx.Response(
            200,
            json={
                "model": "example/actual-free-model",
                "choices": [{"message": {"content": '{"answer": "from-openrouter"}'}}],
            },
        )

    async def run() -> tuple[dict[str, object], str, str]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            settings = Settings(
                _env_file=None,
                llm_provider="auto",
                GEMINI_API_KEY="g",
                GROQ_API_KEY="q",
                OPENROUTER_API_KEY="o",
            )
            provider = build_provider(settings, http_client=client)
            assert isinstance(provider, FallbackProvider)
            res = await provider.generate_json(system_prompt="JSON", user_prompt="test")
            return res, provider.name, provider.model

    result, name, model = asyncio.run(run())
    assert result == {"answer": "from-openrouter"}
    assert name == "openrouter"
    assert model == "example/actual-free-model"


def test_build_provider_selection_and_configuration_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    async def verify():
        # This is a configuration test; never instantiate a real proxy transport.
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200))
        ) as client:
            none_settings = Settings(_env_file=None, llm_provider="auto")
            assert build_provider(none_settings, http_client=client) is None
            assert describe_active_provider(none_settings) == "unconfigured"
            assert describe_fallback_providers(none_settings) == []

            all_three = Settings(
                _env_file=None,
                llm_provider="auto",
                GEMINI_API_KEY="g",
                GROQ_API_KEY="q",
                OPENROUTER_API_KEY="o",
            )
            chain = build_provider(all_three, http_client=client)
            assert isinstance(chain, FallbackProvider)
            assert [type(p) for p in chain.providers] == [
                GeminiProvider,
                GroqProvider,
                OpenRouterProvider,
            ]
            assert describe_active_provider(all_three) == "gemini"
            assert describe_fallback_providers(all_three) == ["groq", "openrouter"]

            groq_primary = Settings(
                _env_file=None,
                llm_provider="groq",
                GEMINI_API_KEY="g",
                GROQ_API_KEY="q",
            )
            groq_chain = build_provider(groq_primary, http_client=client)
            assert isinstance(groq_chain, FallbackProvider)
            assert [type(p) for p in groq_chain.providers] == [GroqProvider, GeminiProvider]
            assert describe_active_provider(groq_primary) == "groq"
            assert describe_fallback_providers(groq_primary) == ["gemini"]

            groq_only = Settings(_env_file=None, llm_provider="auto", GROQ_API_KEY="q")
            assert isinstance(build_provider(groq_only, http_client=client), GroqProvider)
            assert describe_active_provider(groq_only) == "groq"
            assert describe_fallback_providers(groq_only) == []

            missing_gem = Settings(_env_file=None, llm_provider="gemini")
            assert describe_active_provider(missing_gem) == "gemini (unconfigured)"
            with pytest.raises(ProviderConfigurationError):
                build_provider(missing_gem, http_client=client)

            missing_groq = Settings(_env_file=None, llm_provider="groq")
            assert describe_active_provider(missing_groq) == "groq (unconfigured)"
            with pytest.raises(ProviderConfigurationError):
                build_provider(missing_groq, http_client=client)

            missing_or = Settings(_env_file=None, llm_provider="openrouter")
            assert describe_active_provider(missing_or) == "openrouter (unconfigured)"
            with pytest.raises(ProviderConfigurationError):
                build_provider(missing_or, http_client=client)

    asyncio.run(verify())


def test_fallback_reuses_successful_groq_for_synthesis() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if "generativelanguage" in request.url.host:
            return httpx.Response(429, json={"error": {"message": "rate-limited"}})
        assert request.url.host == "api.groq.com"
        return httpx.Response(
            200,
            json={
                "model": "actual-groq-model",
                "choices": [{"message": {"content": '{"ok":true}'}}],
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            settings = Settings(
                _env_file=None,
                llm_provider="auto",
                GEMINI_API_KEY="g",
                GROQ_API_KEY="q",
                OPENROUTER_API_KEY="o",
            )
            chain = build_provider(settings, http_client=client)
            assert chain
            for step in ("plan", "synthesize"):
                assert await chain.generate_json(system_prompt=step, user_prompt="fictional") == {
                    "ok": True
                }
            assert (chain.name, chain.model) == ("groq", "actual-groq-model")

    asyncio.run(run())
    assert calls == ["generativelanguage.googleapis.com", "api.groq.com", "api.groq.com"]


def test_missing_selected_primary_uses_configured_secondary_without_claiming_primary() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        GEMINI_API_KEY=None,
        GROQ_API_KEY="test",
        OPENROUTER_API_KEY=None,
    )

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200))
        ) as c:
            provider = build_provider(settings, http_client=c)
            assert provider and provider.name == "groq"
            assert describe_active_provider(settings) == "groq"

    asyncio.run(exercise())


def test_numbered_profile_failover_never_rotates_same_provider(caplog) -> None:
    observed = []
    events = []

    async def capture(event):
        events.append(event.model_dump())

    active_gemini = "gemini-numbered-fixture"
    active_groq = "groq-numbered-fixture"

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            assert request.headers["x-goog-api-key"] == active_gemini
            return httpx.Response(
                429, json={"error": {"message": f"Rate limited: {active_gemini}"}}
            )
        assert request.url.host == "api.groq.com"
        assert request.headers["authorization"] == f"Bearer {active_groq}"
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

    async def run():
        settings = Settings(
            _env_file=None,
            llm_provider="auto",
            gemini_key_slot=2,
            groq_key_slot=3,
            GEMINI_API_KEY="unused-gemini-key-one",
            GEMINI_API_KEY2=active_gemini,
            GEMINI_API_KEY_3="unused-gemini-key-three",
            GROQ_API_KEY="unused-groq-key-one",
            GROQ_API_KEY_3=active_groq,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chain = build_provider(settings, http_client=client)
            assert isinstance(chain, FallbackProvider)
            assert len(chain.providers) == 2
            chain.on_status = capture
            for step in ["plan", "answer"]:
                assert await chain.generate_json(system_prompt=step, user_prompt="fictional") == {
                    "ok": True
                }
            assert chain.name == "groq"

    asyncio.run(run())
    assert observed == ["generativelanguage.googleapis.com", "api.groq.com", "api.groq.com"]
    assert active_gemini not in caplog.text and active_groq not in caplog.text
    assert [(e["provider"], e["phase"]) for e in events] == [
        ("gemini", "trying"),
        ("gemini", "failed"),
        ("groq", "trying"),
        ("groq", "responded"),
        ("groq", "trying"),
        ("groq", "responded"),
    ]
    assert all(e["kind"] == "provider" for e in events)
    assert "rate-limited" in events[1]["message"]
    assert active_gemini not in repr(events) and active_groq not in repr(events)


def test_missing_selected_slot_skips_provider_without_rotating_to_other_key() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="auto",
        gemini_key_slot=2,
        GEMINI_API_KEY="unused-gemini-slot-one",
        GROQ_API_KEY="active-groq-slot-one",
    )
    assert describe_active_provider(settings) == "groq"
    assert describe_fallback_providers(settings) == []


def test_independent_account_profiles_fail_over_in_order_and_remain_sticky(monkeypatch) -> None:
    monkeypatch.setenv("RAG_GEMINI_FALLBACK_SLOTS", "3,2,1")
    monkeypatch.setenv("RAG_GROQ_FALLBACK_SLOTS", "2,1")
    settings = Settings(
        _env_file=None,
        llm_provider="auto",
        gemini_key_slot=2,
        groq_key_slot=3,
        GEMINI_API_KEY="fixture-G1",
        GEMINI_API_KEY2="fixture-G2",
        GEMINI_API_KEY3="fixture-G3",
        GROQ_API_KEY="fixture-Q1",
        GROQ_API_KEY_3="fixture-Q3",
        OPENROUTER_API_KEY="fixture-O",
    )
    expected = [
        {"provider": "gemini", "slot": 2},
        {"provider": "gemini", "slot": 3},
        {"provider": "gemini", "slot": 1},
        {"provider": "groq", "slot": 3},
        {"provider": "groq", "slot": 1},
        {"provider": "openrouter", "slot": None},
    ]
    assert describe_provider_profiles(settings) == expected
    attempts, events = [], []

    def handle(request):
        key = request.headers.get("x-goog-api-key") or request.headers[
            "Authorization"
        ].removeprefix("Bearer ")
        attempts.append(key)
        if key != "fixture-Q1":
            return httpx.Response(429, json={"error": {"message": "fictional rate limit data"}})
        return httpx.Response(
            200,
            json={
                "model": "answer-model",
                "choices": [{"message": {"content": '{"answer":"good"}'}}],
            },
        )

    async def emit(event):
        events.append(event.model_dump())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            chain = build_provider(settings, http_client=client)
            assert isinstance(chain, FallbackProvider)
            chain.on_status = emit
            for _ in range(2):
                assert await chain.generate_json(
                    system_prompt="Return JSON.", user_prompt="fictional"
                ) == {"answer": "good"}
            assert chain.name == "groq" and chain.model == "answer-model"

    asyncio.run(run())
    assert attempts == [
        "fixture-G2",
        "fixture-G3",
        "fixture-G1",
        "fixture-Q3",
        "fixture-Q1",
        "fixture-Q1",
    ]
    assert [
        {"provider": e["provider"], "slot": e["slot"]} for e in events if e["phase"] == "trying"
    ] == expected[:5] + [expected[4]]
    assert events[-1]["phase"] == "responded" and events[-1]["model"] == "answer-model"
    assert "fixture-" not in repr(events)


def test_opt_in_slots_skip_duplicate_keys_without_sending_request() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="auto",
        gemini_key_slot=3,
        gemini_fallback_slots=(1, 2),
        GEMINI_API_KEY="duplicated-fixture",
        GEMINI_API_KEY3="duplicated-fixture",
        GEMINI_API_KEY2="unique-fixture",
    )
    assert describe_provider_profiles(settings) == [
        {"provider": "gemini", "slot": 3},
        {"provider": "gemini", "slot": 2},
    ]
