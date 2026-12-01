"""Unit tests for Valstorm Desktop Live UI Control tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from core.tools import ToolRegistry
from tools.desktop_ui_tools import (
    load_desktop_control_info,
    register_desktop_ui_tools,
    resolve_desktop_bridge_credentials,
)


@pytest.mark.asyncio
async def test_desktop_ui_tools_catalog_state_and_execute_roundtrip():
    recorded_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")) if request.content else None,
            }
        )
        if request.headers.get("authorization") != "Bearer secret-tok":
            return httpx.Response(401, json={"ok": False, "error": "Unauthorized"})

        if request.url.path == "/v1/commands":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "data": {
                        "commands": [
                            {"command": "form:open_new", "domain": "form", "action": "open_new", "tier": 1}
                        ]
                    },
                },
            )
        if request.url.path == "/v1/state":
            return httpx.Response(
                200,
                json={"ok": True, "data": {"pathname": "/view/note", "activeForm": None}},
            )
        if request.url.path == "/v1/commands/execute":
            body = json.loads(request.content.decode("utf-8"))
            if body["domain"] == "data" and body["action"] == "mutate_record":
                return httpx.Response(403, json={"ok": False, "error": "Tier 3 blocked"})
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "data": {"status": "success", "object": body["payload"].get("object")},
                },
            )
        return httpx.Response(404, json={"ok": False, "error": "Not found"})

    transport = httpx.MockTransport(handler)
    registry = ToolRegistry()
    register_desktop_ui_tools(
        registry,
        bridge_url="http://127.0.0.1:43110",
        bridge_token="secret-tok",
        http_transport=transport,
    )

    registered = registry.list_tools()
    assert "desktop_ui_catalog" in registered
    assert "desktop_ui_state" in registered
    assert "desktop_ui_command" in registered

    cat_res = await registry.execute_async("desktop_ui_catalog", {})
    cat = json.loads(cat_res.output)
    assert cat["ok"] is True
    assert cat["data"]["commands"][0]["command"] == "form:open_new"

    state_res = await registry.execute_async("desktop_ui_state", {})
    state = json.loads(state_res.output)
    assert state["ok"] is True
    assert state["data"]["pathname"] == "/view/note"

    exec_res_obj = await registry.execute_async(
        "desktop_ui_command",
        {"domain": "form", "action": "open_new", "payload": {"object": "note", "mode": "floating"}},
    )
    exec_res = json.loads(exec_res_obj.output)
    assert exec_res["ok"] is True
    assert exec_res["data"]["object"] == "note"

    blocked_res_obj = await registry.execute_async(
        "desktop_ui_command",
        {"domain": "data", "action": "mutate_record", "payload": {"action": "delete"}},
    )
    blocked = json.loads(blocked_res_obj.output)
    assert blocked["ok"] is False
    assert blocked["status_code"] == 403

    assert all(r["auth"] == "Bearer secret-tok" for r in recorded_requests)


def test_discovery_file_fallback(tmp_path: Path):
    discovery = tmp_path / "desktop-control.json"
    discovery.write_text(
        json.dumps({"url": "http://127.0.0.1:43110", "token": "tok-file", "ui_control_enabled": True}),
        encoding="utf-8",
    )

    info = load_desktop_control_info(discovery_path=discovery)
    assert info is not None
    assert info["token"] == "tok-file"

    url, token = resolve_desktop_bridge_credentials(discovery_path=discovery)
    assert url == "http://127.0.0.1:43110"
    assert token == "tok-file"

    # Explicit values override discovery file
    url2, token2 = resolve_desktop_bridge_credentials(
        bridge_url="http://127.0.0.1:50000/",
        bridge_token="explicit-tok",
        discovery_path=discovery,
    )
    assert url2 == "http://127.0.0.1:50000"
    assert token2 == "explicit-tok"
