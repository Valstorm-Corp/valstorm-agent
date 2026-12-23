"""Regression tests for file-descriptor leak hardening and clean SSE error cards."""

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

import server
from core.models import Message, SessionState
from core.storage import SessionStore
from core.tools import ToolRegistry
from providers.anthropic import AnthropicProvider
from providers.fallback import ChainedFallbackProvider, FallbackTier
from providers.gemini import GeminiProvider
from providers.openai import OpenAIProvider


def test_session_store_closes_sqlite_connections(tmp_path: Path):
    """Repeated SessionStore operations must close SQLite FDs rather than leaking until GC."""
    db_file = tmp_path / "test_state.db"
    store = SessionStore(db_path=db_file)

    session = SessionState(
        session_id="sess_fd_test",
        active_provider="gemini",
        active_model="gemini-4-neon",
        messages=[Message(id="msg_1", role="user", body="hello", content="hello")],
    )

    fd_dir = Path("/dev/fd")
    before_fds = len(list(fd_dir.iterdir())) if fd_dir.exists() else None

    for i in range(300):
        session.name = f"Chat {i}"
        store.save_session(session)
        loaded = store.load_session("sess_fd_test")
        assert loaded is not None
        store.list_sessions(limit=5)
        store.search_sessions("hello", limit=5)

    assert store.delete_session("sess_fd_test") is True

    if before_fds is not None:
        after_fds = len(list(fd_dir.iterdir()))
        assert after_fds - before_fds < 10, f"SQLite FDs leaked: {before_fds} -> {after_fds}"


@pytest.mark.asyncio
async def test_providers_and_registry_aclose_owned_clients():
    """Providers and ToolRegistry must close owned HTTP clients on aclose()."""
    gem = GeminiProvider(api_key="test-key", backend="aistudio")
    fake_gem_client = MagicMock()
    fake_gem_client.aio = MagicMock()
    fake_gem_client.aio.aclose = AsyncMock()
    fake_gem_client.close = MagicMock()
    gem._client = fake_gem_client
    gem._injected_client = False

    compat_oai = OpenAIProvider(api_key="test-key")
    fake_compat_client = MagicMock()
    fake_compat_client.close = AsyncMock()
    compat_oai._client = fake_compat_client
    compat_oai._injected_client = False
    gem._compat_provider = compat_oai

    await gem.aclose()
    fake_gem_client.aio.aclose.assert_awaited_once()
    fake_gem_client.close.assert_called_once()
    fake_compat_client.close.assert_awaited_once()
    assert gem._client is None

    anth = AnthropicProvider(api_key="test-key")
    fake_anth_client = MagicMock()
    fake_anth_client.close = AsyncMock()
    anth._client = fake_anth_client
    anth._injected_client = False
    await anth.aclose()
    fake_anth_client.close.assert_awaited_once()
    assert anth._client is None

    injected = MagicMock()
    injected.close = AsyncMock()
    oai_inj = OpenAIProvider(api_key="test-key", client=injected)
    await oai_inj.aclose()
    injected.close.assert_not_awaited()

    tier1_provider = MagicMock()
    tier1_provider.aclose = AsyncMock()
    tier2_provider = MagicMock()
    tier2_provider.aclose = AsyncMock()
    chain = ChainedFallbackProvider(
        tiers=[
            FallbackTier(provider=tier1_provider, model="m1", provider_name="gemini", label="T1"),
            FallbackTier(provider=tier2_provider, model="m2", provider_name="openai", label="T2"),
        ]
    )
    await chain.aclose()
    tier1_provider.aclose.assert_awaited_once()
    tier2_provider.aclose.assert_awaited_once()

    reg = ToolRegistry()
    owned_api_client = MagicMock(spec=["close"])
    owned_api_client.close = AsyncMock()
    reg._owned_clients.append(owned_api_client)
    scoped = reg.filter_by_whitelist(["*"])
    scoped_hipaa = scoped.filter_for_hipaa(hipaa_mode=False)
    await scoped_hipaa.aclose()
    owned_api_client.close.assert_awaited_once()


def test_raise_nofile_limit_unix():
    """raise_nofile_limit returns current (soft, hard) tuple on Unix and never drops soft below initial."""
    if os.name == "nt":
        assert server.raise_nofile_limit() is None
        return
    import resource

    before_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    res = server.raise_nofile_limit(target=4096)
    assert res is not None
    after_soft, _ = res
    assert after_soft >= min(before_soft, 4096)


@pytest.mark.asyncio
async def test_error_card_has_no_ansi_escapes_and_closes_clients(monkeypatch, tmp_path: Path):
    """Terminated runs emit clean text (no raw ANSI escapes) and close provider/registry clients."""
    store = SessionStore(db_path=tmp_path / "err_card.db")
    fake_provider = MagicMock()
    fake_provider.aclose = AsyncMock()
    fake_registry = ToolRegistry()
    owned_client = MagicMock(spec=["close"])
    owned_client.close = AsyncMock()
    fake_registry._owned_clients.append(owned_client)

    async def fake_failing_stream(self, **kwargs):
        raise OSError(24, "Too many open files")
        yield  # pragma: no cover

    monkeypatch.setattr(server, "SessionStore", lambda *a, **k: store)
    monkeypatch.setattr(server, "MemoryStore", lambda: object())
    monkeypatch.setattr(server, "_get_provider_instance", lambda *_: (fake_provider, "gemini-4-neon", "valstorm"))
    monkeypatch.setattr(server, "_build_server_tool_registry", lambda **_: fake_registry)
    monkeypatch.setattr(server, "_discover_and_register_remote_plugin_tools", AsyncMock())
    monkeypatch.setattr(server, "_sync_turn_to_valstorm", AsyncMock(return_value=True))
    monkeypatch.setattr(server.ReActEngine, "run_turn_stream", fake_failing_stream)

    transport = ASGITransport(app=server.app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        create_res = await ac.post("/v1/runs", json={"input": "hello", "execution_environment": "host"})
        assert create_res.status_code == 200
        run_id = create_res.json()["run_id"]

        async with ac.stream("GET", f"/v1/runs/{run_id}/events") as sse_res:
            body = (await sse_res.aread()).decode("utf-8")

    events = []
    for line in body.splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            events.append(json.loads(line[6:]))

    deltas = [e["delta"] for e in events if e.get("event") == "message.delta"]
    assert any("❌ [Agent Run Terminated]: OSError: [Errno 24] Too many open files" in d for d in deltas)
    assert all("\033[" not in d for d in deltas)
    assert "\033[" not in body
    assert "\\u001b[" not in body.lower()
    fake_provider.aclose.assert_awaited_once()
    owned_client.close.assert_awaited_once()
