"""Unit & Integration Tests for Azure Container Apps Dynamic Sessions Sandbox (FI-618).

Verifies:
1. Workload Identity / Service Principal / IMDS zero-SDK token caching & 401 refresh.
2. Custom Sandbox Container HTTP Daemon (/health, /exec, /python, /files/read,
   /files/write, /scrape + SSRF protection).
3. AzureDynamicSessionsSandbox full BaseSandbox parity & two-pool HIPAA routing
   (`code` EgressDisabled vs `web` EgressEnabled).
4. `web_scrape` tool routing through the EgressEnabled `web` pool.
5. Sandbox backend factory (`SANDBOX_BACKEND=azure_sessions`) & `server.py` integration
   with zero `E2B_API_KEY` required.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import httpx
from httpx import ASGITransport
import pytest

from core.azure_sandbox import (
    AzureDynamicSessionsSandbox,
    AzureDynamicSessionsTokenProvider,
    DYNAMIC_SESSIONS_RESOURCE,
    DYNAMIC_SESSIONS_SCOPE,
    create_cloud_sandbox,
    reset_shared_token_provider,
    resolve_sandbox_backend,
)
from core.cloud_sandbox import CloudMicroVMSandbox
from core.docker_sandbox import DockerSandbox
from core.sandbox import set_current_sandbox
from tools.web_tools import create_web_tools


# Dynamically load the standalone containers/sandbox_daemon.py module
_DAEMON_PATH = Path(__file__).resolve().parents[1] / "containers" / "sandbox_daemon.py"
_DAEMON_SPEC = importlib.util.spec_from_file_location("sandbox_daemon_mod", _DAEMON_PATH)
assert _DAEMON_SPEC and _DAEMON_SPEC.loader
sandbox_daemon = importlib.util.module_from_spec(_DAEMON_SPEC)
_DAEMON_SPEC.loader.exec_module(sandbox_daemon)


@pytest.fixture(autouse=True)
def _reset_provider():
    reset_shared_token_provider()
    yield
    reset_shared_token_provider()


# =====================================================================
# 1. Workload Identity / Entra ID Token Provider Tests
# =====================================================================


@pytest.mark.asyncio
async def test_token_provider_workload_identity_exchange_and_caching(tmp_path, monkeypatch):
    token_file = tmp_path / "azure-identity-token"
    token_file.write_text("projected-k8s-oidc-jwt", encoding="utf-8")

    monkeypatch.delenv("AZURE_DYNAMIC_SESSIONS_TOKEN", raising=False)
    monkeypatch.setenv("AZURE_TENANT_ID", "tenant-123")
    monkeypatch.setenv("AZURE_CLIENT_ID", "client-abc")
    monkeypatch.setenv("AZURE_FEDERATED_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com")

    calls: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert str(request.url) == "https://login.microsoftonline.com/tenant-123/oauth2/v2.0/token"
        body = request.content.decode("utf-8")
        assert "client_id=client-abc" in body
        assert "client_assertion=projected-k8s-oidc-jwt" in body
        assert "https%3A%2F%2Fdynamicsessions.io%2F.default" in body
        return httpx.Response(200, json={"access_token": "entra-wi-token-1", "expires_in": 3600})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AzureDynamicSessionsTokenProvider(http_client=client)
        t1 = await provider.get_token()
        t2 = await provider.get_token()
        assert t1 == "entra-wi-token-1"
        assert t2 == "entra-wi-token-1"
        assert len(calls) == 1  # Served from cache on second call

        # Simulate token nearing expiry (within 300s refresh buffer)
        provider._token_expires_at = time.monotonic() + 100.0
        t3 = await provider.get_token()
        assert t3 == "entra-wi-token-1"
        assert len(calls) == 2


@pytest.mark.asyncio
async def test_token_provider_service_principal_fallback(monkeypatch):
    monkeypatch.delenv("AZURE_DYNAMIC_SESSIONS_TOKEN", raising=False)
    monkeypatch.delenv("AZURE_FEDERATED_TOKEN_FILE", raising=False)
    monkeypatch.setenv("AZURE_TENANT_ID", "tenant-sp")
    monkeypatch.setenv("AZURE_CLIENT_ID", "client-sp")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "super-secret-sp")

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        assert "client_secret=super-secret-sp" in body
        assert "grant_type=client_credentials" in body
        return httpx.Response(200, json={"access_token": "sp-token-xyz", "expires_in": 1800})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AzureDynamicSessionsTokenProvider(http_client=client)
        token = await provider.get_token()
        assert token == "sp-token-xyz"


@pytest.mark.asyncio
async def test_token_provider_imds_fallback(monkeypatch):
    monkeypatch.delenv("AZURE_DYNAMIC_SESSIONS_TOKEN", raising=False)
    monkeypatch.delenv("AZURE_FEDERATED_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AZURE_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("AZURE_TENANT_ID", raising=False)
    monkeypatch.setenv("AZURE_CLIENT_ID", "mi-client-id")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Metadata") == "true"
        assert request.url.params.get("resource") == DYNAMIC_SESSIONS_RESOURCE
        assert request.url.params.get("client_id") == "mi-client-id"
        return httpx.Response(200, json={"access_token": "imds-token-999", "expires_in": 3600})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AzureDynamicSessionsTokenProvider(http_client=client)
        token = await provider.get_token()
        assert token == "imds-token-999"


# =====================================================================
# 2. Sandbox Daemon HTTP Endpoints Tests
# =====================================================================


@pytest.mark.asyncio
async def test_sandbox_daemon_health_exec_python_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_daemon, "WORKSPACE_ROOT", tmp_path.resolve())

    transport = ASGITransport(app=sandbox_daemon.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://sandbox.local") as client:
        # Health
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Exec success + cwd persistence
        sub = tmp_path / "subdir"
        sub.mkdir()
        r_exec = await client.post("/exec", json={"command": "cd subdir && echo hello_daemon"})
        assert r_exec.status_code == 200
        body = r_exec.json()
        assert body["exit_code"] == 0
        assert "hello_daemon" in body["stdout"]
        assert body["cwd"] == str(sub.resolve())

        # Exec timeout
        r_to = await client.post("/exec", json={"command": "sleep 5", "timeout_sec": 1})
        assert r_to.status_code == 200
        assert r_to.json()["timed_out"] is True

        # Python execution
        r_py = await client.post("/python", json={"code": "print(6 * 7)"})
        assert r_py.status_code == 200
        assert r_py.json()["exit_code"] == 0
        assert "42" in r_py.json()["stdout"]

        # Python timeout
        r_py_to = await client.post("/python", json={"code": "import time; time.sleep(5)", "timeout_sec": 1})
        assert r_py_to.status_code == 200
        assert r_py_to.json()["timed_out"] is True

        # File write + read
        r_w = await client.post("/files/write", json={"path": "nested/report.txt", "content": "alpha\nbeta\n"})
        assert r_w.status_code == 200
        assert r_w.json()["ok"] is True

        r_r = await client.post("/files/read", json={"path": "nested/report.txt"})
        assert r_r.status_code == 200
        assert r_r.json()["exists"] is True
        assert r_r.json()["content"] == "alpha\nbeta\n"

        # Missing file
        r_missing = await client.post("/files/read", json={"path": "does_not_exist.txt"})
        assert r_missing.status_code == 200
        assert r_missing.json()["exists"] is False


@pytest.mark.asyncio
async def test_sandbox_daemon_scrape_ssrf_blocks_private_and_imds():
    transport = ASGITransport(app=sandbox_daemon.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://sandbox.local") as client:
        for bad_url in (
            "http://169.254.169.254/metadata/instance",
            "http://127.0.0.1:8080/health",
            "http://10.20.8.4:5432/",
            "http://localhost/admin",
            "file:///etc/passwd",
        ):
            r = await client.post("/scrape", json={"url": bad_url})
            assert r.status_code == 400, f"Expected 400 for {bad_url}, got {r.status_code}"


@pytest.mark.asyncio
async def test_sandbox_daemon_scrape_fast_http(monkeypatch):
    async def fake_httpx_scrape(url: str, timeout_sec: int):
        html = (
            "<html><head><title>Valstorm Pricing</title></head>"
            "<body><h1>Plans</h1><p>HIPAA compliant cloud infrastructure for every clinic. "
            "Deterministic automation, voice AI, and secure data pipelines built on Azure.</p></body></html>"
        )
        return 200, url, html

    monkeypatch.setattr(sandbox_daemon, "_validate_scrape_url", lambda u: u)
    monkeypatch.setattr(sandbox_daemon, "_scrape_with_httpx", fake_httpx_scrape)

    transport = ASGITransport(app=sandbox_daemon.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://sandbox.local") as client:
        r = await client.post("/scrape", json={"url": "https://example.com/pricing", "include_html": True})
        assert r.status_code == 200
        data = r.json()
        assert data["title"] == "Valstorm Pricing"
        assert "HIPAA compliant" in data["markdown"]
        assert data["html"] is not None
        assert data["tier_used"] == "fast_http"


# =====================================================================
# 3. AzureDynamicSessionsSandbox Full Parity + Two-Pool HIPAA Routing
# =====================================================================


@pytest.mark.asyncio
async def test_azure_sandbox_end_to_end_against_real_daemon(tmp_path, monkeypatch):
    """Wires AzureDynamicSessionsSandbox -> MockTransport -> real sandbox_daemon ASGI app."""
    monkeypatch.setattr(sandbox_daemon, "WORKSPACE_ROOT", tmp_path.resolve())
    daemon_transport = ASGITransport(app=sandbox_daemon.app)

    recorded_requests: List[Dict[str, Any]] = []

    async def router(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(
            {
                "host": request.url.host,
                "path": request.url.path,
                "identifier": request.url.params.get("identifier"),
                "auth": request.headers.get("Authorization"),
                "method": request.method,
            }
        )
        if request.url.path == "/.management/stopSession":
            return httpx.Response(200, text="Session stopped.")

        # Forward to real FastAPI daemon app
        async with httpx.AsyncClient(transport=daemon_transport, base_url="http://daemon") as dc:
            return await dc.request(
                method=request.method,
                url=request.url.path,
                content=request.content,
                headers={"Content-Type": request.headers.get("Content-Type", "application/json")},
            )

    token_provider = AzureDynamicSessionsTokenProvider(static_token="test-entra-bearer")
    async with httpx.AsyncClient(transport=httpx.MockTransport(router)) as client:
        sb = AzureDynamicSessionsSandbox(
            code_pool_endpoint="https://sp-valstorm-dev-code.env1.centralus.azurecontainerapps.io",
            web_pool_endpoint="https://sp-valstorm-dev-web.env1.centralus.azurecontainerapps.io",
            session_id="vs-code-session-1111",
            web_session_id="vs-web-session-2222",
            token_provider=token_provider,
            http_client=client,
        )
        await sb.start()
        assert sb._is_active is True

        # 1. File write -> code pool
        w_out = await sb.write_file("notes/patient.txt", "Line 1: Alpha\nLine 2: Beta\nLine 3: Gamma\n")
        assert "Successfully wrote" in w_out

        # 2. File read with pagination -> code pool
        r_out = await sb.read_file("notes/patient.txt", offset=1, limit=2)
        assert "1| Line 1: Alpha" in r_out
        assert "2| Line 2: Beta" in r_out
        assert "truncated" in r_out

        # 3. File patch -> code pool
        p_out = await sb.patch_file("notes/patient.txt", old_string="Beta", new_string="AzureHyperV")
        assert "Successfully patched" in p_out
        assert "```diff" in p_out
        assert "AzureHyperV" in (tmp_path / "notes" / "patient.txt").read_text(encoding="utf-8")

        # 4. Shell command with cd persistence -> code pool
        cmd_out = await sb.exec_command("cd notes && cat patient.txt")
        assert "AzureHyperV" in cmd_out
        assert sb.cwd == str((tmp_path / "notes").resolve())

        # Relative read after cd resolves inside `notes/`
        rel_read = await sb.read_file("patient.txt")
        assert "AzureHyperV" in rel_read

        # 5. Python execution -> code pool
        py_out = await sb.exec_python("import json; print(json.dumps({'ok': True, 'val': 99}))")
        assert '"val": 99' in py_out

        # Close should ONLY stop `code` pool since `web` pool was never allocated
        await sb.close()
        assert sb._is_active is False

    # Verify every request carried Bearer token and routed ONLY to code pool
    assert all(r["auth"] == "Bearer test-entra-bearer" for r in recorded_requests)
    assert all(r["host"] == "sp-valstorm-dev-code.env1.centralus.azurecontainerapps.io" for r in recorded_requests)
    assert all(r["identifier"] == "vs-code-session-1111" for r in recorded_requests)
    stop_calls = [r for r in recorded_requests if r["path"] == "/.management/stopSession"]
    assert len(stop_calls) == 1


@pytest.mark.asyncio
async def test_azure_sandbox_two_pool_routing_and_web_scrape_tool():
    """Verifies code operations go to EgressDisabled pool and web_scrape goes to EgressEnabled pool."""
    routed: List[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        routed.append((request.url.host, request.url.path, request.url.params.get("identifier", "")))
        if request.url.path == "/exec":
            return httpx.Response(200, json={"stdout": "code-ok", "stderr": "", "exit_code": 0, "timed_out": False, "cwd": "/workspace"})
        if request.url.path == "/scrape":
            return httpx.Response(
                200,
                json={
                    "url": "https://example.com",
                    "canonical_url": "https://example.com",
                    "status_code": 200,
                    "title": "Example Domain",
                    "markdown": "# Example Domain\nHello from EgressEnabled pool.",
                    "html": None,
                    "tier_used": "fast_http",
                },
            )
        if request.url.path == "/.management/stopSession":
            return httpx.Response(200, text="stopped")
        return httpx.Response(404)

    token_provider = AzureDynamicSessionsTokenProvider(static_token="tok")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sb = AzureDynamicSessionsSandbox(
            code_pool_endpoint="https://sp-valstorm-dev-code.env.centralus.azurecontainerapps.io",
            web_pool_endpoint="https://sp-valstorm-dev-web.env.centralus.azurecontainerapps.io",
            session_id="vs-code-aaaa",
            web_session_id="vs-web-bbbb",
            token_provider=token_provider,
            http_client=client,
        )
        await sb.start()

        tok = set_current_sandbox(sb)
        try:
            # Untrusted code runs on EgressDisabled code pool
            exec_res = await sb.exec_command("echo hi")
            assert "code-ok" in exec_res

            # web_scrape tool automatically routes to EgressEnabled web pool
            web_tools = create_web_tools()
            web_scrape_fn = web_tools[0]
            scrape_out = await web_scrape_fn(url="https://example.com")
            assert "<untrusted_web_content" in scrape_out
            assert "Example Domain" in scrape_out
            assert "EgressEnabled pool" in scrape_out
        finally:
            set_current_sandbox(None)
            await sb.close()

    # Code call routed to code pool with code session ID
    assert ("sp-valstorm-dev-code.env.centralus.azurecontainerapps.io", "/exec", "vs-code-aaaa") in routed
    # Scrape call routed to web pool with distinct web session ID
    assert ("sp-valstorm-dev-web.env.centralus.azurecontainerapps.io", "/scrape", "vs-web-bbbb") in routed
    # Both allocated pools stopped on close
    stop_hosts = {h for h, p, _ in routed if p == "/.management/stopSession"}
    assert stop_hosts == {
        "sp-valstorm-dev-code.env.centralus.azurecontainerapps.io",
        "sp-valstorm-dev-web.env.centralus.azurecontainerapps.io",
    }


@pytest.mark.asyncio
async def test_azure_sandbox_retries_once_on_401_and_refreshes_token():
    auth_seen: List[str] = []
    token_seq = iter(["stale-token", "fresh-token"])

    class _SeqTokenProvider(AzureDynamicSessionsTokenProvider):
        async def get_token(self, force_refresh: bool = False) -> str:
            if force_refresh or not self._bearer_token:
                self._bearer_token = next(token_seq)
            return self._bearer_token

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        auth_seen.append(auth)
        if auth == "Bearer stale-token":
            return httpx.Response(401, json={"error": {"code": "Unauthorized", "message": "Expired token"}})
        return httpx.Response(200, json={"stdout": "recovered", "stderr": "", "exit_code": 0, "timed_out": False, "cwd": "/workspace"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sb = AzureDynamicSessionsSandbox(
            code_pool_endpoint="https://sp-valstorm-dev-code.env.centralus.azurecontainerapps.io",
            token_provider=_SeqTokenProvider(),
            http_client=client,
        )
        await sb.start()
        out = await sb.exec_command("echo hi")
        assert "recovered" in out
        assert auth_seen == ["Bearer stale-token", "Bearer fresh-token"]


@pytest.mark.asyncio
async def test_azure_sandbox_error_and_timeout_handling(monkeypatch):
    # Missing endpoint raises ValueError on start
    monkeypatch.delenv("AZURE_SANDBOX_CODE_POOL_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_DYNAMIC_SESSIONS_CODE_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_DYNAMIC_SESSIONS_POOL_ENDPOINT", raising=False)
    sb_missing = AzureDynamicSessionsSandbox()
    with pytest.raises(ValueError, match="code pool endpoint not configured"):
        await sb_missing.start()

    # HTTP timeout returns clean error string
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    token_provider = AzureDynamicSessionsTokenProvider(static_token="tok")
    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        sb = AzureDynamicSessionsSandbox(
            code_pool_endpoint="https://sp-valstorm-dev-code.env.centralus.azurecontainerapps.io",
            token_provider=token_provider,
            http_client=client,
        )
        await sb.start()
        out = await sb.exec_command("sleep 999", timeout_sec=5)
        assert "timed out after 5 seconds" in out

        py_out = await sb.exec_python("import time; time.sleep(999)", timeout_sec=5)
        assert "timed out after 5 seconds" in py_out

    # Structured 400 error formatting
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": "SessionWithIdentifierNotFound", "message": "Session expired"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as client:
        sb = AzureDynamicSessionsSandbox(
            code_pool_endpoint="https://sp-valstorm-dev-code.env.centralus.azurecontainerapps.io",
            token_provider=token_provider,
            http_client=client,
        )
        await sb.start()
        err_out = await sb.exec_command("ls")
        assert "HTTP 400" in err_out
        assert "SessionWithIdentifierNotFound" in err_out


# =====================================================================
# 4. Sandbox Backend Factory & Server Wiring Tests
# =====================================================================


def test_sandbox_backend_factory(monkeypatch):
    monkeypatch.delenv("SANDBOX_BACKEND", raising=False)
    assert resolve_sandbox_backend() == ""
    assert isinstance(create_cloud_sandbox(), CloudMicroVMSandbox)

    monkeypatch.setenv("SANDBOX_BACKEND", "azure_sessions")
    assert resolve_sandbox_backend() == "azure_sessions"
    assert isinstance(create_cloud_sandbox(), AzureDynamicSessionsSandbox)

    monkeypatch.setenv("SANDBOX_BACKEND", "e2b")
    assert isinstance(create_cloud_sandbox(), CloudMicroVMSandbox)

    monkeypatch.setenv("SANDBOX_BACKEND", "docker")
    assert isinstance(create_cloud_sandbox(), DockerSandbox)


@pytest.mark.asyncio
async def test_server_uses_azure_sessions_without_e2b_key(monkeypatch):
    """Verifies server.py selects AzureDynamicSessionsSandbox when SANDBOX_BACKEND=azure_sessions even with E2B_API_KEY removed."""
    import base64
    import json as _json
    import server
    from core.models import Message, StreamEvent, StreamEventType, UsageMetadata

    monkeypatch.setenv("VALSTORM_AGENT_MODE", "cloud")
    monkeypatch.setenv("SANDBOX_BACKEND", "azure_sessions")
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    monkeypatch.delenv("VALSTORM_E2B_API_KEY", raising=False)

    captured: Dict[str, Any] = {}

    class _FakeAzureSandbox(AzureDynamicSessionsSandbox):
        def __init__(self, *args, **kwargs):
            super().__init__(
                code_pool_endpoint="https://sp-valstorm-dev-code.env.centralus.azurecontainerapps.io",
                web_pool_endpoint="https://sp-valstorm-dev-web.env.centralus.azurecontainerapps.io",
                token_provider=AzureDynamicSessionsTokenProvider(static_token="fake-wi-token"),
            )

        async def start(self) -> None:
            self._is_active = True
            captured["started_azure_sandbox"] = True

        async def close(self) -> None:
            self._is_active = False
            captured["closed_azure_sandbox"] = True

    def fake_build_registry(**kwargs):
        from core.sandbox import get_current_sandbox
        captured["allow_local_host_tools"] = kwargs.get("allow_local_host_tools")
        captured["active_sandbox_cls"] = get_current_sandbox().__class__.__name__
        return server.get_default_registry()

    async def fake_run_turn_stream(self, **kwargs):
        yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta="ok")
        yield StreamEvent(
            event_type=StreamEventType.TURN_COMPLETE,
            message=Message(role="assistant", content="ok", usage=UsageMetadata(prompt_tokens=1, completion_tokens=1)),
        )

    monkeypatch.setattr(server, "AzureDynamicSessionsSandbox", _FakeAzureSandbox)
    monkeypatch.setattr(server, "_get_provider_instance", lambda *_: (object(), "gemini-flash-latest", "gemini"))
    monkeypatch.setattr(server, "_build_server_tool_registry", fake_build_registry)
    monkeypatch.setattr(server.ReActEngine, "run_turn_stream", fake_run_turn_stream)

    hdr = base64.urlsafe_b64encode(_json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
    pay = base64.urlsafe_b64encode(_json.dumps({"org_id": "org_az", "user_id": "user_az"}).encode()).decode().rstrip("=")
    jwt_tok = f"{hdr}.{pay}.sig"

    transport = ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        res = await ac.post(
            "/v1/runs",
            headers={"Authorization": f"Bearer {jwt_tok}"},
            json={"input": "run python", "session_id": "aich_az_test"},
        )
        assert res.status_code == 200
        run_id = res.json()["run_id"]
        ev = await ac.get(f"/v1/runs/{run_id}/events", headers={"Authorization": f"Bearer {jwt_tok}"})
        assert ev.status_code == 200

    assert captured.get("started_azure_sandbox") is True
    assert captured.get("closed_azure_sandbox") is True
    assert captured.get("allow_local_host_tools") is True
    assert captured.get("active_sandbox_cls") == "_FakeAzureSandbox"
