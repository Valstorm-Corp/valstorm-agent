"""Unit & integration tests for Cloud-to-Browser Audio & Device Diagnostic Tools."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.context import WorkspaceContextManager
from core.run_event_bus import RedisRunEventBus
from core.tools import ToolRegistry
from tools.browser_diagnostic_tools import (
    BROWSER_DIAGNOSTICS_SYSTEM_GUIDANCE,
    build_audio_troubleshooter_card,
    register_browser_diagnostic_tools,
)


def _make_fake_jwt(org_id: str, user_id: str) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"org_id": org_id, "sub": user_id, "user": user_id}).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"{header}.{payload}.sig"


class _FakePubSub:
    def __init__(self, store: "_FakeRedis"):
        self._store = store
        self._channels: set[str] = set()
        self._queue: asyncio.Queue = asyncio.Queue()

    async def subscribe(self, channel: str) -> None:
        self._channels.add(channel)
        self._store._subs.setdefault(channel, []).append(self._queue)

    async def unsubscribe(self, channel: str) -> None:
        self._channels.discard(channel)
        subs = self._store._subs.get(channel)
        if subs and self._queue in subs:
            subs.remove(self._queue)

    async def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 0.2):
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    async def aclose(self) -> None:
        return None


class _FakeRedis:
    def __init__(self):
        self._kv: Dict[str, str] = {}
        self._subs: Dict[str, list[asyncio.Queue]] = {}

    def pubsub(self) -> _FakePubSub:
        return _FakePubSub(self)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> None:
        self._kv[key] = value

    async def get(self, key: str) -> Optional[str]:
        return self._kv.get(key)

    async def publish(self, channel: str, message: str) -> int:
        subs = list(self._subs.get(channel, []))
        for q in subs:
            await q.put({"type": "message", "channel": channel, "data": message})
        return len(subs)


def test_build_audio_troubleshooter_card_returns_valid_fence_and_sanitizes_os():
    res = json.loads(
        build_audio_troubleshooter_card(
            title="Check Your Headset Mic",
            description="Click Test Mic and speak for 3 seconds.",
            detected_issue="stale_saved_input_device",
            os_hint="Windows",
            recommended_input_id="mic_usb_123",
            recommended_output_id="spk_usb_456",
            show_multi_chrome_tip=True,
        )
    )
    assert res["status"] == "ok"
    assert res["card"]["os_hint"] == "windows"
    assert res["card"]["recommended_input_id"] == "mic_usb_123"
    assert res["card"]["show_multi_chrome_tip"] is True
    assert "```valstorm-audio-check" in res["markdown_embed"]

    # Invalid OS hint gets sanitized to empty string
    res2 = json.loads(build_audio_troubleshooter_card(os_hint="solaris_99"))
    assert res2["card"]["os_hint"] == ""


def test_register_browser_diagnostic_tools_gating_on_client_tab_id():
    reg_no_tab = ToolRegistry()
    register_browser_diagnostic_tools(reg_no_tab)
    assert "build_audio_troubleshooter_card" in reg_no_tab._tools
    assert "browser_audio_diagnostics" not in reg_no_tab._tools
    assert "browser_apply_audio_settings" not in reg_no_tab._tools

    reg_with_tab = ToolRegistry()
    q: asyncio.Queue = asyncio.Queue()
    register_browser_diagnostic_tools(
        reg_with_tab,
        run_id="run_test_1",
        client_tab_id="tab_abc123",
        event_queue=q,
    )
    assert "build_audio_troubleshooter_card" in reg_with_tab._tools
    assert "browser_audio_diagnostics" in reg_with_tab._tools
    assert "browser_apply_audio_settings" in reg_with_tab._tools


@pytest.mark.asyncio
async def test_browser_audio_diagnostics_local_rpc_roundtrip():
    bus = RedisRunEventBus(redis_url="")
    q: asyncio.Queue = asyncio.Queue()
    reg = ToolRegistry()
    register_browser_diagnostic_tools(
        reg,
        run_id="run_audio_1",
        client_tab_id="tab_xyz789",
        event_queue=q,
        bus=bus,
        timeout_sec=3.0,
    )

    async def _simulate_browser_reply():
        evt = await q.get()
        assert evt["event"] == "browser.tool.request"
        assert evt["client_tab_id"] == "tab_xyz789"
        assert evt["tool_name"] == "browser_audio_diagnostics"
        assert evt["arguments"] == {"include_mic_probe": True}
        await bus.publish_client_tool_result(
            evt["run_id"],
            evt["request_id"],
            result={
                "os": "windows",
                "browser": "Chrome 131",
                "mic_permission": "granted",
                "valphone": {"stale_saved_input": True},
                "detected_issues": ["stale_saved_input_device"],
            },
        )

    responder = asyncio.create_task(_simulate_browser_reply())
    res = await reg.execute_async("browser_audio_diagnostics", {"include_mic_probe": True})
    await responder

    parsed = json.loads(res.output)
    assert parsed["status"] == "ok"
    assert parsed["mic_permission"] == "granted"
    assert parsed["valphone"]["stale_saved_input"] is True
    assert "stale_saved_input_device" in parsed["detected_issues"]


@pytest.mark.asyncio
async def test_browser_audio_diagnostics_cross_replica_redis_rpc():
    fake_redis = _FakeRedis()
    bus_worker = RedisRunEventBus(redis_url="redis://fake:6379/0")
    bus_worker.set_client_for_testing(fake_redis)

    bus_api_replica = RedisRunEventBus(redis_url="redis://fake:6379/0")
    bus_api_replica.set_client_for_testing(fake_redis)

    q: asyncio.Queue = asyncio.Queue()
    reg = ToolRegistry()
    register_browser_diagnostic_tools(
        reg,
        run_id="run_xrep_1",
        client_tab_id="tab_replica_2",
        event_queue=q,
        bus=bus_worker,
        timeout_sec=3.0,
    )

    async def _simulate_other_replica_delivery():
        evt = await q.get()
        # Deliver on a DIFFERENT RedisRunEventBus instance (simulating another AKS pod!)
        await bus_api_replica.publish_client_tool_result(
            evt["run_id"],
            evt["request_id"],
            result={"mic_permission": "denied", "detected_issues": ["mic_permission_denied"]},
        )

    task = asyncio.create_task(_simulate_other_replica_delivery())
    res = await reg.execute_async("browser_audio_diagnostics", {})
    await task

    parsed = json.loads(res.output)
    assert parsed["status"] == "ok"
    assert parsed["mic_permission"] == "denied"


@pytest.mark.asyncio
async def test_browser_audio_diagnostics_graceful_timeout():
    bus = RedisRunEventBus(redis_url="")
    q: asyncio.Queue = asyncio.Queue()
    reg = ToolRegistry()
    register_browser_diagnostic_tools(
        reg,
        run_id="run_timeout_1",
        client_tab_id="tab_gone",
        event_queue=q,
        bus=bus,
        timeout_sec=0.1,
    )

    res = await reg.execute_async("browser_audio_diagnostics", {})
    parsed = json.loads(res.output)
    assert parsed["status"] == "timeout"
    assert "build_audio_troubleshooter_card" in parsed["fallback_action"]


@pytest.mark.asyncio
async def test_browser_apply_audio_settings_validation_and_roundtrip():
    bus = RedisRunEventBus(redis_url="")
    q: asyncio.Queue = asyncio.Queue()
    reg = ToolRegistry()
    register_browser_diagnostic_tools(
        reg,
        run_id="run_apply_1",
        client_tab_id="tab_apply",
        event_queue=q,
        bus=bus,
        timeout_sec=3.0,
    )

    # Reject empty call
    err = json.loads((await reg.execute_async("browser_apply_audio_settings", {})).output)
    assert err["status"] == "error"

    async def _reply():
        evt = await q.get()
        assert evt["tool_name"] == "browser_apply_audio_settings"
        assert evt["arguments"]["input_device_id"] == "dev_mic_9"
        assert evt["arguments"]["test_speaker"] is True
        await bus.publish_client_tool_result(
            evt["run_id"],
            evt["request_id"],
            result={"updated_input": True, "persisted": True},
        )

    t = asyncio.create_task(_reply())
    ok = json.loads(
        (
            await reg.execute_async(
                "browser_apply_audio_settings",
                {"input_device_id": "dev_mic_9", "test_speaker": True},
            )
        ).output
    )
    await t
    assert ok["status"] == "ok"
    assert ok["updated_input"] is True


def test_context_manager_injects_compact_browser_context(tmp_path):
    mgr = WorkspaceContextManager(workdir=str(tmp_path))
    prompt = mgr.build_system_prompt(
        user_context={
            "user_name": "Clasina Valkenberg",
            "user_email": "clasina@themedicalkitchen.com",
            "organization_id": "org_mk",
            "ui_context": "/view/ai_chat/aich_1",
            "browser_context": {
                "os": "Windows",
                "browser": "Chrome 131",
                "is_desktop_app": False,
                "mic_permission": "denied",
                "saved_input_label": "Headset Microphone (Jabra)",
            },
        }
    )
    assert "Client Browser Context:" in prompt
    assert "OS=Windows" in prompt
    assert "MicPermission=denied" in prompt
    assert "SavedMic=Headset Microphone (Jabra)" in prompt
    assert "Browser Audio & ValPhone Self-Service Diagnostics" in BROWSER_DIAGNOSTICS_SYSTEM_GUIDANCE


def test_server_client_tool_result_endpoint_enforces_tenant_ownership():
    import server

    run_id = "run_srv_test_diag"
    server.active_run_event_queues[run_id] = asyncio.Queue()
    server.active_run_tenants[run_id] = ("org_owner", "user_owner")

    client = TestClient(server.app)
    try:
        # Wrong tenant must be rejected with 403
        bad_jwt = _make_fake_jwt("org_other", "user_other")
        r_forbidden = client.post(
            f"/v1/runs/{run_id}/client-tool-result",
            headers={"Authorization": f"Bearer {bad_jwt}"},
            json={"request_id": "bdiag_1", "result": {"mic_permission": "granted"}},
        )
        assert r_forbidden.status_code == 403

        # Matching tenant succeeds
        good_jwt = _make_fake_jwt("org_owner", "user_owner")
        r_ok = client.post(
            f"/v1/runs/{run_id}/client-tool-result",
            headers={"Authorization": f"Bearer {good_jwt}"},
            json={"request_id": "bdiag_1", "result": {"mic_permission": "granted"}},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "accepted"
        assert body["run_id"] == run_id
        assert body["request_id"] == "bdiag_1"
    finally:
        server.active_run_event_queues.pop(run_id, None)
        server.active_run_tenants.pop(run_id, None)


@pytest.mark.asyncio
async def test_execute_run_registers_browser_diagnostic_tools_with_live_queue(monkeypatch, tmp_path):
    """Regression test: ensures _execute_run passes the live `queue` (no NameError on `event_queue`)."""
    import server
    from unittest.mock import AsyncMock

    captured_tools: Dict[str, Any] = {}

    class _DummyEngine:
        def __init__(self, provider, tools):
            captured_tools["registry"] = tools

        async def run_turn_stream(self, session, user_input, **kwargs):
            from types import SimpleNamespace
            yield SimpleNamespace(event_type=server.StreamEventType.TEXT_CHUNK, delta="Audio checked.", metadata={})

    monkeypatch.setenv("VALSTORM_AGENT_MODE", "cloud")
    monkeypatch.setattr(server, "_get_provider_instance", lambda *a, **k: (object(), "dummy-model", "dummy"))
    monkeypatch.setattr(server, "_discover_and_register_remote_plugin_tools", AsyncMock())
    monkeypatch.setattr(server, "ReActEngine", _DummyEngine)

    q: asyncio.Queue = asyncio.Queue()
    payload = server.RunRequestPayload(
        input="Can you see my current audio settings?",
        chat_id="aich_reg_test",
        execution_environment="cloud",
        client_tab_id="tab_reg_123",
        browser_context={"os": "macOS", "browser": "Chrome 131", "mic_permission": "granted"},
    )

    await server._execute_agent_run("run_reg_1", payload, q)

    events = []
    while not q.empty():
        events.append(q.get_nowait())

    # Must NOT have failed with NameError or run.failed
    failed = [e for e in events if isinstance(e, dict) and e.get("event") == "run.failed"]
    assert failed == [], f"Unexpected run.failed events: {failed}"
    completed = [e for e in events if isinstance(e, dict) and e.get("event") == "run.completed"]
    assert len(completed) == 1

    reg = captured_tools.get("registry")
    assert reg is not None
    assert "build_audio_troubleshooter_card" in reg._tools
    assert "browser_audio_diagnostics" in reg._tools
    assert "browser_apply_audio_settings" in reg._tools

