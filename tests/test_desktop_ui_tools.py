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


def test_desktop_ui_tool_schemas_resolve_pep563_annotations():
    """PEP-563 (`from __future__ import annotations`) must not downgrade tool schemas to string."""
    registry = ToolRegistry()
    register_desktop_ui_tools(
        registry,
        bridge_url="http://127.0.0.1:43110",
        bridge_token="secret-tok",
    )

    schemas = {s["name"]: s for s in registry.get_schemas()}

    catalog_props = schemas["desktop_ui_catalog"]["parameters"]["properties"]
    assert catalog_props["include_unavailable"]["type"] == "boolean"

    cmd_params = schemas["desktop_ui_command"]["parameters"]
    cmd_props = cmd_params["properties"]
    assert cmd_props["domain"]["type"] == "string"
    assert cmd_props["action"]["type"] == "string"
    assert cmd_props["payload"]["type"] == "object"
    assert cmd_props["timeout_ms"]["type"] == "integer"
    assert cmd_params["required"] == ["domain", "action"]


@pytest.mark.asyncio
async def test_desktop_ui_command_accepts_json_string_payload_and_bool_strings():
    """Defensive coercion: JSON string payloads and stringified booleans must be handled cleanly."""
    recorded: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(
            {
                "path": request.url.path,
                "params": dict(request.url.params),
                "body": json.loads(request.content.decode("utf-8")) if request.content else None,
            }
        )
        return httpx.Response(200, json={"ok": True, "data": {"status": "success"}})

    registry = ToolRegistry()
    register_desktop_ui_tools(
        registry,
        bridge_url="http://127.0.0.1:43110",
        bridge_token="secret-tok",
        http_transport=httpx.MockTransport(handler),
    )

    # JSON-serialized payload string should be parsed into a dict
    res = await registry.execute_async(
        "desktop_ui_command",
        {
            "domain": "desktop",
            "action": "navigate",
            "payload": '{"path": "/view/account", "name": "Accounts"}',
            "timeout_ms": "7500",
        },
    )
    assert json.loads(res.output)["ok"] is True
    assert recorded[-1]["body"]["payload"] == {"path": "/view/account", "name": "Accounts"}
    assert recorded[-1]["body"]["timeout_ms"] == 7500

    # String "false" for include_unavailable must evaluate as False, not truthy string
    await registry.execute_async("desktop_ui_catalog", {"include_unavailable": "false"})
    assert recorded[-1]["params"] == {}

    await registry.execute_async("desktop_ui_catalog", {"include_unavailable": "true"})
    assert recorded[-1]["params"] == {"include_unavailable": "true"}

