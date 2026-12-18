"""Regression & parity tests for Cloud Agent Runtime hardening.

Covers:
1. Multi-replica Redis event bus (cross-pod SSE streaming, tenant isolation, cross-pod cancel).
2. /health/diagnostics wiring endpoint (zero secret leakage).
3. web_tools.py WEB_SCRAPER_URL + K8s DNS resolution + explicit error surfacing.
4. resolve_sandbox_backend() support for both SANDBOX_BACKEND and AGENT_SANDBOX_BACKEND.
5. Gemini trailing-model-turn sanitization & 400 single-retry recovery.
6. ToolRegistry timeout ceiling for delegate_task/subagent_manage & 403 non-retry guidance.
7. Dev vs Prod Kubernetes manifest parity (prevents silent drift).
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from core.azure_sandbox import resolve_sandbox_backend
from core.models import Message
from core.run_event_bus import RedisRunEventBus, RunEventQueueProxy
from core.tools import ToolRegistry, tool
from providers.gemini import GeminiProvider
from tools.web_tools import (
    WebScraperClient,
    _resolve_default_scraper_service_url,
    create_web_tools,
)


class FakeAsyncPubSub:
    """In-memory async Redis Pub/Sub stub."""

    def __init__(self, broker: "FakeAsyncRedis"):
        self._broker = broker
        self._channels: set[str] = set()
        self._q: asyncio.Queue = asyncio.Queue()

    async def subscribe(self, channel: str):
        self._channels.add(channel)
        self._broker._subscribers.setdefault(channel, []).append(self._q)

    async def unsubscribe(self, channel: str):
        self._channels.discard(channel)
        subs = self._broker._subscribers.get(channel, [])
        if self._q in subs:
            subs.remove(self._q)

    async def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 0.5):
        try:
            return await asyncio.wait_for(self._q.get(), timeout=min(timeout, 0.05))
        except asyncio.TimeoutError:
            return None

    async def aclose(self):
        for ch in list(self._channels):
            await self.unsubscribe(ch)


class FakeAsyncRedis:
    """In-memory async Redis stub implementing the subset used by RedisRunEventBus."""

    def __init__(self):
        self._kv: Dict[str, str] = {}
        self._lists: Dict[str, List[str]] = {}
        self._subscribers: Dict[str, List[asyncio.Queue]] = {}

    async def ping(self) -> bool:
        return True

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        self._kv[key] = value
        return True

    async def get(self, key: str) -> Optional[str]:
        return self._kv.get(key)

    async def exists(self, key: str) -> int:
        return 1 if (key in self._kv or key in self._lists) else 0

    async def rpush(self, key: str, value: str) -> int:
        self._lists.setdefault(key, []).append(value)
        return len(self._lists[key])

    async def lrange(self, key: str, start: int, end: int) -> List[str]:
        items = self._lists.get(key, [])
        if end == -1:
            return items[start:]
        return items[start : end + 1]

    async def expire(self, key: str, ttl: int) -> bool:
        return True

    async def publish(self, channel: str, message: str) -> int:
        subs = self._subscribers.get(channel, [])
        for q in subs:
            q.put_nowait({"type": "message", "channel": channel, "data": message})
        return len(subs)

    def pubsub(self) -> FakeAsyncPubSub:
        return FakeAsyncPubSub(self)


def _make_jwt(org_id: str, user_id: str) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"organization_id": org_id, "user_id": user_id}).encode()
    ).decode().rstrip("=")
    return f"{header}.{payload}.sig"


@pytest.mark.asyncio
async def test_redis_event_bus_cross_replica_sse_streaming_and_tenant_isolation(monkeypatch):
    """Pod A creates run & publishes events; Pod B (empty local dicts) streams SSE and enforces 403 cross-tenant."""
    import server

    fake_redis = FakeAsyncRedis()
    bus = RedisRunEventBus(redis_url="redis://mock")
    bus.set_client_for_testing(fake_redis)
    monkeypatch.setattr(server, "run_event_bus", bus)

    # Clear local pod dicts to simulate Pod B receiving GET /events
    server.active_run_event_queues.clear()
    server.active_run_tasks.clear()
    server.active_chat_runs.clear()
    server.active_run_tenants.clear()

    # Pod A registers run & emits events via RunEventQueueProxy
    await bus.register_run(
        "run_cross_pod_1",
        chat_id="chat_cross_pod_1",
        owner_org="org_alpha",
        owner_user="user_alice",
    )
    proxy = RunEventQueueProxy("run_cross_pod_1", bus=bus)
    await proxy.put({"event": "text.delta", "delta": "Hello "})
    await proxy.put({"event": "text.delta", "delta": "from Pod A"})
    await proxy.put({"event": "run.completed", "output": "Hello from Pod A"})
    await proxy.put(None)

    client = TestClient(server.app)

    # 1. Cross-tenant caller (org_beta) MUST be rejected with 403
    wrong_tok = _make_jwt("org_beta", "user_mallory")
    resp_403 = client.get(
        "/v1/runs/run_cross_pod_1/events",
        headers={"Authorization": f"Bearer {wrong_tok}"},
    )
    assert resp_403.status_code == 403

    # 2. Same-tenant caller streaming via Pod B receives all buffered events + [DONE] with 200 OK
    good_tok = _make_jwt("org_alpha", "user_alice")
    resp_200 = client.get(
        "/v1/runs/run_cross_pod_1/events",
        headers={"Authorization": f"Bearer {good_tok}"},
    )
    assert resp_200.status_code == 200
    body = resp_200.text
    assert "Hello " in body
    assert "from Pod A" in body
    assert "data: [DONE]" in body

    # 3. Also resolvable by chat_id across replicas
    resp_by_chat = client.get(
        "/v1/runs/chat_cross_pod_1/events",
        headers={"Authorization": f"Bearer {good_tok}"},
    )
    assert resp_by_chat.status_code == 200
    assert "data: [DONE]" in resp_by_chat.text


@pytest.mark.asyncio
async def test_redis_event_bus_cross_replica_cancel(monkeypatch):
    """DELETE /v1/runs/{id} on Pod B signals Pod A's watch_cancel to cancel the running task."""
    import server

    fake_redis = FakeAsyncRedis()
    bus = RedisRunEventBus(redis_url="redis://mock")
    bus.set_client_for_testing(fake_redis)
    monkeypatch.setattr(server, "run_event_bus", bus)

    server.active_run_event_queues.clear()
    server.active_run_tasks.clear()
    server.active_run_tenants.clear()

    await bus.register_run("run_cancel_1", owner_org="org_alpha", owner_user="user_alice")

    started = asyncio.Event()

    async def long_running():
        started.set()
        await asyncio.sleep(30)

    pod_a_task = asyncio.create_task(long_running())
    watcher = asyncio.create_task(bus.watch_cancel("run_cancel_1", pod_a_task))
    await started.wait()
    await asyncio.sleep(0.05)

    # Pod B publishes cancel via bus
    ok = await bus.request_cancel("run_cancel_1")
    assert ok is True

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pod_a_task, timeout=2.0)
    await asyncio.wait_for(watcher, timeout=2.0)


def test_health_diagnostics_reports_wiring_without_secrets(monkeypatch):
    """GET /health/diagnostics exposes runtime config flags and never leaks secret values."""
    import server

    fake_redis = FakeAsyncRedis()
    bus = RedisRunEventBus(redis_url="rediss://:super_secret_redis_pw@redis.azure.com:10000/0")
    bus.set_client_for_testing(fake_redis)
    monkeypatch.setattr(server, "run_event_bus", bus)
    monkeypatch.setenv("SANDBOX_BACKEND", "azure_sessions")
    monkeypatch.setenv("AZURE_SANDBOX_CODE_POOL_ENDPOINT", "https://pool.example.com/secret-token")
    monkeypatch.setenv("WEB_SCRAPER_URL", "http://valstorm-web-scraper-service:8661")

    client = TestClient(server.app)
    resp = client.get("/health/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sandbox_backend_resolved"] == "azure_sessions"
    assert data["azure_code_pool_configured"] is True
    assert data["redis_event_bus_configured"] is True
    assert data["redis_event_bus_connected"] is True
    assert data["web_scraper_url_resolved"] == "http://valstorm-web-scraper-service:8661/v1"
    raw = json.dumps(data)
    assert "super_secret_redis_pw" not in raw
    assert "secret-token" not in raw


def test_scraper_url_resolution_and_k8s_default(monkeypatch):
    """Verify WEB_SCRAPER_URL (ConfigMap key) and K8s default DNS name resolve with -service and /v1."""
    monkeypatch.delenv("WEB_SCRAPER_SERVICE_URL", raising=False)
    monkeypatch.delenv("VALSTORM_WEB_SCRAPER_URL", raising=False)

    monkeypatch.setenv("WEB_SCRAPER_URL", "http://valstorm-web-scraper-service:8661")
    assert _resolve_default_scraper_service_url() == "http://valstorm-web-scraper-service:8661/v1"

    monkeypatch.delenv("WEB_SCRAPER_URL", raising=False)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.245.0.1")
    assert _resolve_default_scraper_service_url() == "http://valstorm-web-scraper-service.app-open.svc.cluster.local:8661/v1"


@pytest.mark.asyncio
async def test_web_tools_surface_transport_errors_as_tool_error(monkeypatch):
    """Unreachable scraper must mark ToolResult.is_error=True instead of silently returning error=False."""

    async def fail_scrape(self, *args, **kwargs):
        raise httpx.ConnectError("DNS lookup failed")

    async def fail_search(self, *args, **kwargs):
        raise httpx.ConnectError("DNS lookup failed")

    monkeypatch.setattr(WebScraperClient, "scrape", fail_scrape)
    monkeypatch.setattr(WebScraperClient, "search", fail_search)

    reg = ToolRegistry()
    for fn in create_web_tools(WebScraperClient(base_url="http://bad-host:8661/v1")):
        reg.register(fn)

    res_scrape = await reg.execute_async("web_scrape", {"url": "https://example.com"})
    assert res_scrape.is_error is True
    assert "Error scraping" in res_scrape.output

    res_search = await reg.execute_async("web_search", {"query": "valstorm"})
    assert res_search.is_error is True
    assert "do not retry web_search" in res_search.output


def test_resolve_sandbox_backend_honors_agent_sandbox_backend_alias(monkeypatch):
    """Both SANDBOX_BACKEND and AGENT_SANDBOX_BACKEND must resolve to azure_sessions."""
    monkeypatch.delenv("SANDBOX_BACKEND", raising=False)
    monkeypatch.setenv("AGENT_SANDBOX_BACKEND", "azure_dynamic_sessions")
    assert resolve_sandbox_backend() == "azure_sessions"

    monkeypatch.setenv("SANDBOX_BACKEND", "azure_sessions")
    assert resolve_sandbox_backend() == "azure_sessions"


def test_gemini_format_messages_strips_whitespace_only_parts_and_ends_on_user():
    """Whitespace-only trailing user content or trailing model turns must never leave a trailing model turn."""
    provider = GeminiProvider(api_key="test-key", backend="aistudio")
    _, contents_1 = provider._format_messages(
        [
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Done"),
        ]
    )
    assert contents_1[-1].role == "user"
    assert contents_1[-1].parts[0].text.strip() != ""

    _, contents_2 = provider._format_messages(
        [
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Working..."),
            Message(role="user", content="   \n\t  "),
        ]
    )
    assert contents_2[-1].role == "user"
    assert contents_2[-1].parts[0].text.strip() != ""


@pytest.mark.asyncio
async def test_gemini_generate_retries_once_on_400_ending_with_model_turn():
    """If upstream Vertex/Gemini still returns 400 'ending with a model turn', append Continue user turn and retry once."""
    provider = GeminiProvider(api_key="test-key", backend="aistudio")
    calls = []

    class FakeModelTurn400(Exception):
        code = 400

    fake_resp = MagicMock()
    fake_part = MagicMock()
    fake_part.text = "Recovered cleanly"
    fake_part.thought = False
    fake_part.function_call = None
    fake_cand = MagicMock()
    fake_cand.content.parts = [fake_part]
    fake_cand.finish_reason = "STOP"
    fake_resp.candidates = [fake_cand]
    fake_resp.usage_metadata = None
    fake_resp.model_version = "gemini-flash-latest"

    async def fake_generate_content(*, model, contents, config):
        calls.append(len(contents))
        if len(calls) == 1:
            raise FakeModelTurn400('400 INVALID_ARGUMENT: "Requests ending with a model turn are not supported."')
        return fake_resp

    fake_client = MagicMock()
    fake_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    provider._client = fake_client
    provider._injected_client = True

    msg, _ = await provider.generate([Message(role="user", content="Test")])
    assert len(calls) == 2
    assert calls[1] == calls[0] + 1
    assert msg.content == "Recovered cleanly"


@pytest.mark.asyncio
async def test_tool_registry_honors_delegate_task_timeout_above_120s(monkeypatch):
    """ToolRegistry must not clamp delegate_task(..., timeout_sec=180) at 120s."""
    captured_timeouts: List[float] = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None):
        captured_timeouts.append(timeout)
        return await real_wait_for(coro, timeout=timeout)

    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)

    @tool()
    async def delegate_task(profile: str, goal: str, timeout_sec: float = 180.0) -> str:
        return "ok"

    reg = ToolRegistry(default_timeout_sec=120.0)
    reg.register(delegate_task)

    res = await reg.execute_async("delegate_task", {"profile": "researcher", "goal": "check", "timeout_sec": 180})
    assert not res.is_error
    assert captured_timeouts[-1] == 195.0

    # Default delegate_task without explicit timeout_sec also gets 195s ceiling
    res2 = await reg.execute_async("delegate_task", {"profile": "researcher", "goal": "check"})
    assert not res2.is_error
    assert captured_timeouts[-1] == 195.0


@pytest.mark.asyncio
async def test_valstorm_client_403_includes_non_retry_guidance():
    """HTTP 403 RBAC errors must instruct the agent not to retry, while AST Security Violations must not be mislabeled as RBAC."""
    from tools.valstorm_client import ValstormApiClient

    def handler(request: httpx.Request) -> httpx.Response:
        if "security_violation" in str(request.url):
            return httpx.Response(
                403,
                json={"detail": "Security Violation: Import 'httpx' is strictly forbidden.\nAllowed top-level imports: [orjson]"},
            )
        return httpx.Response(403, json={"detail": "Missing required scope: automation:write"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://api-service/v1", transport=transport) as raw_cli:
        api = ValstormApiClient(token="tok", base_url="http://api-service/v1")
        api._client = raw_cli
        api._owns_client = False
        with pytest.raises(httpx.HTTPStatusError) as exc_rbac:
            await api._request_with_retry("POST", "/automation/function/validate", json={})
        assert "PERMISSION DENIED: Do NOT retry" in str(exc_rbac.value)

        with pytest.raises(httpx.HTTPStatusError) as exc_ast:
            await api._request_with_retry("POST", "/automation/function/validate?security_violation=1", json={})
        assert "Security Violation: Import 'httpx'" in str(exc_ast.value)
        assert "PERMISSION DENIED: Do NOT retry" not in str(exc_ast.value)


def test_k8s_dev_and_prod_agent_runtime_manifests_have_parity():
    """Prevents Dev/Prod manifest drift that hid multi-replica SSE and Azure sandbox env bugs."""
    repo_root = Path(__file__).resolve().parents[3]
    dev_path = repo_root / "k8s/azure-dev/workloads/valstorm-agent-runtime.yaml"
    prod_path = repo_root / "k8s/azure-prod/workloads/valstorm-agent-runtime.yaml"

    for env_name, manifest_path in (("dev", dev_path), ("prod", prod_path)):
        docs = [d for d in yaml.safe_load_all(manifest_path.read_text()) if d]
        deploys = [d for d in docs if d.get("kind") == "Deployment"]
        services = [d for d in docs if d.get("kind") == "Service"]
        assert len(deploys) == 1, f"{env_name}: expected 1 Deployment"
        deploy = deploys[0]

        assert deploy["spec"]["replicas"] >= 2, f"{env_name}: replicas must be >= 2 to exercise multi-replica routing"
        pod_spec = deploy["spec"]["template"]["spec"]
        pod_labels = deploy["spec"]["template"]["metadata"]["labels"]
        assert pod_labels.get("azure.workload.identity/use") == "true", f"{env_name}: workload identity label required"
        assert pod_spec.get("serviceAccountName") == "valstorm-api", f"{env_name}: serviceAccountName required"

        container = pod_spec["containers"][0]
        env_map = {e["name"]: e.get("value") for e in container.get("env", [])}
        assert env_map.get("SANDBOX_BACKEND") == "azure_sessions", f"{env_name}: SANDBOX_BACKEND must be azure_sessions"
        assert env_map.get("VALSTORM_AGENT_MODE") == "cloud", f"{env_name}: VALSTORM_AGENT_MODE must be cloud"
        assert env_map.get("VALSTORM_DEFAULT_SANDBOX") == "cloud", f"{env_name}: VALSTORM_DEFAULT_SANDBOX must be cloud"

        env_from_names = []
        for ef in container.get("envFrom", []):
            if "configMapRef" in ef:
                env_from_names.append(ef["configMapRef"]["name"])
            if "secretRef" in ef:
                env_from_names.append(ef["secretRef"]["name"])
        assert "api-configmap" in env_from_names, f"{env_name}: api-configmap must be mounted"
        assert "azure-infra-secret" in env_from_names, f"{env_name}: azure-infra-secret must be mounted"

        svc_by_name = {s["metadata"]["name"]: s for s in services}
        assert "valstorm-agent-runtime-service" in svc_by_name
        assert svc_by_name["valstorm-agent-runtime-service"]["spec"].get("sessionAffinity") == "ClientIP"
