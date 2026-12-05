"""Regression tests for Agent 401 token expiry and local auto-refresh recovery."""

import base64
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from core.models import Message
from providers.openai import OpenAIProvider
from tools.valstorm_client import (
    ValstormApiClient,
    get_current_tenant_context,
    get_current_valstorm_auth,
    get_refresh_endpoint,
    recover_local_valstorm_auth_async,
    save_tokens_to_auth_file,
    set_current_valstorm_auth,
)


def _make_jwt(exp: int, user_id: str = "user_jared", org_id: str = "org_valstorm") -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"sub": user_id, "user_id": user_id, "organization_id": org_id, "exp": exp}).encode()
    ).decode().rstrip("=")
    return f"{header}.{payload}.signature"


def test_get_refresh_endpoint_strips_ai_gateway_suffix():
    assert get_refresh_endpoint("https://api.valstorm.com/v1/ai") == "https://api.valstorm.com/v1/oauth2/refresh"
    assert get_refresh_endpoint("https://api.valstorm.com/v1/ai/") == "https://api.valstorm.com/v1/oauth2/refresh"
    assert get_refresh_endpoint("https://api.valstorm.com/ai") == "https://api.valstorm.com/v1/oauth2/refresh"
    assert get_refresh_endpoint("https://api.valstorm.com/v1") == "https://api.valstorm.com/v1/oauth2/refresh"
    assert get_refresh_endpoint("http://localhost:8010") == "http://localhost:8010/v1/oauth2/refresh"


def test_save_tokens_to_desktop_file_uses_canonical_snake_case(tmp_path):
    desktop_file = tmp_path / "com.valstorm.app" / "tokens.json"
    desktop_file.parent.mkdir(parents=True, exist_ok=True)
    # Seed file with legacy camelCase + snake_case keys
    desktop_file.write_text(
        json.dumps({"accessToken": "old_camel", "access_token": "old_snake", "refreshToken": "old_ref"}),
        encoding="utf-8",
    )

    ok = save_tokens_to_auth_file(desktop_file, "new_access_jwt", "new_refresh_jwt")
    assert ok is True

    saved = json.loads(desktop_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "new_access_jwt"
    assert saved["refresh_token"] == "new_refresh_jwt"
    # Ensure camelCase duplicates are removed so Tauri serde never throws duplicate-field error
    assert "accessToken" not in saved
    assert "refreshToken" not in saved


@pytest.mark.asyncio
async def test_recover_local_auth_picks_up_already_refreshed_desktop_token_despite_scoped_auth(tmp_path, monkeypatch):
    """When Desktop UI already refreshed tokens.json, agent-runtime recovers it even when scoped_auth is set."""
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "host")
    monkeypatch.setenv("VALSTORM_DEFAULT_SANDBOX", "host")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    expired_tok = _make_jwt(int(time.time()) - 300)
    fresh_tok = _make_jwt(int(time.time()) + 3600)

    desktop_tokens = tmp_path / "Library/Application Support/com.valstorm.app/tokens.json"
    desktop_tokens.parent.mkdir(parents=True, exist_ok=True)
    desktop_tokens.write_text(
        json.dumps({"access_token": fresh_tok, "refresh_token": "ref_desktop_1"}),
        encoding="utf-8",
    )

    set_current_valstorm_auth(expired_tok, "https://api.valstorm.com/v1", is_cloud_mode=False)
    try:
        recovered = await recover_local_valstorm_auth_async(
            failed_token=expired_tok,
            base_url="https://api.valstorm.com/v1/ai",
        )
        assert recovered is not None
        new_tok, new_ref, path = recovered
        assert new_tok == fresh_tok
        assert new_ref == "ref_desktop_1"
        assert path == desktop_tokens

        # Active ContextVar + TenantRuntimeContext must be updated in place
        assert get_current_valstorm_auth()[0] == fresh_tok
        assert get_current_tenant_context().token == fresh_tok
    finally:
        set_current_valstorm_auth(None, None)


@pytest.mark.asyncio
async def test_recover_local_auth_exchanges_refresh_token_when_disk_token_also_expired(tmp_path, monkeypatch):
    """When both scoped_auth and desktop tokens.json are expired, exchanges refresh_token via /v1/oauth2/refresh."""
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "host")
    monkeypatch.setenv("VALSTORM_DEFAULT_SANDBOX", "host")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    expired_tok = _make_jwt(int(time.time()) - 600)
    refreshed_tok = _make_jwt(int(time.time()) + 7200)

    desktop_tokens = tmp_path / "Library/Application Support/com.valstorm.app/tokens.json"
    desktop_tokens.parent.mkdir(parents=True, exist_ok=True)
    desktop_tokens.write_text(
        json.dumps({"access_token": expired_tok, "refresh_token": "dummy_ref_1"}),
        encoding="utf-8",
    )

    called_urls = []

    async def mock_post(self, url, json=None, **kwargs):
        called_urls.append(url)
        return httpx.Response(
            200,
            json={"access_token": refreshed_tok, "refresh_token": "dummy_ref_2"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("httpx.AsyncClient.post", mock_post)

    set_current_valstorm_auth(expired_tok, "https://api.valstorm.com/v1", is_cloud_mode=False)
    try:
        provider = OpenAIProvider(
            api_key=expired_tok,
            base_url="https://api.valstorm.com/v1/ai",
            default_model="gemini-4-neon",
            provider_name="valstorm",
        )
        ok = await provider._refresh_valstorm_auth()
        assert ok is True
        assert provider.api_key == refreshed_tok
        assert called_urls == ["https://api.valstorm.com/v1/oauth2/refresh"]
        assert get_current_valstorm_auth()[0] == refreshed_tok

        persisted = json.loads(desktop_tokens.read_text(encoding="utf-8"))
        assert persisted["access_token"] == refreshed_tok
        assert persisted["refresh_token"] == "dummy_ref_2"
    finally:
        set_current_valstorm_auth(None, None)


@pytest.mark.asyncio
async def test_recover_local_auth_refuses_different_account_and_cloud_mode(tmp_path, monkeypatch):
    """Identity matching prevents cross-account bleed, and cloud mode completely blocks filesystem fallback."""
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "host")
    monkeypatch.setenv("VALSTORM_DEFAULT_SANDBOX", "host")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    expired_user_a = _make_jwt(int(time.time()) - 300, user_id="user_a", org_id="org_a")
    fresh_user_b = _make_jwt(int(time.time()) + 3600, user_id="user_b", org_id="org_b")

    desktop_tokens = tmp_path / "Library/Application Support/com.valstorm.app/tokens.json"
    desktop_tokens.parent.mkdir(parents=True, exist_ok=True)
    desktop_tokens.write_text(
        json.dumps({"access_token": fresh_user_b, "refresh_token": "ref_b"}),
        encoding="utf-8",
    )

    # 1. Different user/org on disk must be skipped
    set_current_valstorm_auth(expired_user_a, "https://api.valstorm.com/v1", is_cloud_mode=False)
    try:
        recovered = await recover_local_valstorm_auth_async(failed_token=expired_user_a)
        assert recovered is None
    finally:
        set_current_valstorm_auth(None, None)

    # 2. Same user/org on disk MUST still be blocked in cloud multi-tenant mode
    fresh_user_a = _make_jwt(int(time.time()) + 3600, user_id="user_a", org_id="org_a")
    desktop_tokens.write_text(
        json.dumps({"access_token": fresh_user_a, "refresh_token": "ref_a"}),
        encoding="utf-8",
    )
    set_current_valstorm_auth(expired_user_a, "https://api.valstorm.com/v1", is_cloud_mode=True)
    try:
        recovered_cloud = await recover_local_valstorm_auth_async(failed_token=expired_user_a)
        assert recovered_cloud is None
    finally:
        set_current_valstorm_auth(None, None)


@pytest.mark.asyncio
async def test_valstorm_api_client_recovers_on_401_without_explicit_refresh_token(tmp_path, monkeypatch):
    """ValstormApiClient(token=expired_tok) recovers via local desktop tokens.json even with refresh_token=None."""
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "host")
    monkeypatch.setenv("VALSTORM_DEFAULT_SANDBOX", "host")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    expired_tok = _make_jwt(int(time.time()) - 300)
    fresh_tok = _make_jwt(int(time.time()) + 3600)

    desktop_tokens = tmp_path / "Library/Application Support/com.valstorm.app/tokens.json"
    desktop_tokens.parent.mkdir(parents=True, exist_ok=True)
    desktop_tokens.write_text(
        json.dumps({"access_token": fresh_tok, "refresh_token": "ref_desktop"}),
        encoding="utf-8",
    )

    client = ValstormApiClient(token=expired_tok, base_url="https://api.valstorm.com/v1")
    assert client.refresh_token is None

    ok = await client._try_refresh_token()
    assert ok is True
    assert client.token == fresh_tok
    assert client._get_active_client().headers["Authorization"] == f"Bearer {fresh_tok}"
    await client.close()


@pytest.mark.asyncio
async def test_openai_provider_stream_unrecoverable_401_does_not_call_generate(monkeypatch):
    """When streaming gets a 401 and refresh fails, re-raise directly without a duplicate non-streaming call."""
    provider = OpenAIProvider(
        api_key="expired_tok",
        base_url="https://api.valstorm.com/v1/ai",
        default_model="gemini-4-neon",
        provider_name="valstorm",
    )

    class _FakeAuthError(Exception):
        status_code = 401

    fake_client = MagicMock()
    fake_client.chat.completions.create = AsyncMock(side_effect=_FakeAuthError("Error code: 401"))
    monkeypatch.setattr(provider, "_get_client", lambda: fake_client)
    monkeypatch.setattr(provider, "_refresh_valstorm_auth", AsyncMock(return_value=False))
    generate_spy = AsyncMock()
    monkeypatch.setattr(provider, "generate", generate_spy)

    with pytest.raises(_FakeAuthError):
        async for _ in provider.generate_stream(messages=[Message(role="user", content="hi")], max_retries=0):
            pass

    generate_spy.assert_not_awaited()
