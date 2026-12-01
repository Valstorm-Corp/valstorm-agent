"""Agent Runtime Tools for Live Valstorm Desktop Command Bus Control.

Communicates with the loopback HTTP Command Bus server exposed by Valstorm Desktop
(`apps/valstorm-desktop/src-tauri/src/command_bus_server.rs`) using the per-session
Bearer token injected by Tauri (or discovered from `~/.valstorm/desktop-control.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from core.tools import ToolRegistry

DEFAULT_DISCOVERY_FILE = Path.home() / ".valstorm" / "desktop-control.json"

DESKTOP_UI_SYSTEM_GUIDANCE = """
## Valstorm Desktop Live UI Control (Active)
The user has explicitly enabled **Allow UI Control** for this session. You can inspect and drive the live Valstorm Desktop UI through its self-describing Command Bus:
1. Call `desktop_ui_catalog()` to discover every currently available `domain:action` command, its JSON payload schema, and its safety tier.
2. Call `desktop_ui_state()` to see the active route, open panels, floating dialogs, mounted record forms (including field API names and current values), and active data table.
3. Call `desktop_ui_command(domain, action, payload)` to drive the UI visibly (e.g., `form:open_new`, `form:query_fields`, `form:set_field`, `form:set_lookup`, `form:submit`, `desktop:navigate`, `table:filter`).
4. **Save / Submit Intent Rule**:
   - If the user asks *"show me how..."* or *"walk me through..."*, open the form, populate all fields and lookups visibly so they can watch and verify, then **stop before `form:submit`** and tell them they can click **Save** whenever ready.
   - If the user asks you to *create / save / submit* the record in the UI, complete the flow through `form:submit`.
5. Never attempt Tier 3 destructive mutations via the UI bridge.
""".strip()


def load_desktop_control_info(
    discovery_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Loads loopback bridge metadata from `~/.valstorm/desktop-control.json` if present."""
    path = discovery_path or DEFAULT_DISCOVERY_FILE
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("url") and data.get("token"):
            return data
    except Exception:
        return None
    return None


def resolve_desktop_bridge_credentials(
    bridge_url: Optional[str] = None,
    bridge_token: Optional[str] = None,
    discovery_path: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolves `(bridge_url, bridge_token)` from explicit args or discovery file."""
    url = (bridge_url or "").strip().rstrip("/") or None
    token = (bridge_token or "").strip() or None
    if url and token:
        return url, token

    info = load_desktop_control_info(discovery_path=discovery_path)
    if info:
        url = url or str(info.get("url", "")).strip().rstrip("/") or None
        token = token or str(info.get("token", "")).strip() or None
    return url, token


def create_desktop_ui_tools(
    bridge_url: Optional[str] = None,
    bridge_token: Optional[str] = None,
    discovery_path: Optional[Path] = None,
    http_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> List[Callable[..., Any]]:
    """Builds bound async Desktop UI control tools for a ToolRegistry."""

    def _get_creds() -> Tuple[str, str]:
        url, token = resolve_desktop_bridge_credentials(
            bridge_url=bridge_url,
            bridge_token=bridge_token,
            discovery_path=discovery_path,
        )
        if not url or not token:
            raise RuntimeError(
                "Valstorm Desktop UI bridge is unavailable (missing URL or session token). "
                "Ensure Valstorm Desktop is running and 'Allow UI Control' is enabled."
            )
        return url, token

    def _make_client(timeout_sec: float = 15.0) -> httpx.AsyncClient:
        kwargs: Dict[str, Any] = {"timeout": timeout_sec}
        if http_transport is not None:
            kwargs["transport"] = http_transport
        return httpx.AsyncClient(**kwargs)

    async def desktop_ui_catalog(include_unavailable: bool = False) -> str:
        """Discover all live Command Bus commands currently registered in Valstorm Desktop.

        Returns a JSON catalog listing each `domain:action`, description, safety tier
        (0=read-only, 1=reversible UI/draft, 2=save/commit, 3=restricted), JSON payload schema,
        and examples. Contextual commands (like `form:set_field`) appear when their surface is open.

        Args:
            include_unavailable: If True, also include contextual commands whose surface is not currently mounted.
        """
        url, token = _get_creds()
        if isinstance(include_unavailable, str):
            inc = include_unavailable.strip().lower() in ("1", "true", "yes", "on")
        else:
            inc = bool(include_unavailable)
        params = {"include_unavailable": "true"} if inc else {}
        try:
            async with _make_client(timeout_sec=10.0) as client:
                resp = await client.get(
                    f"{url}/v1/commands",
                    params=params,
                    headers={"Authorization": f"Bearer {token}"},
                )
            return _format_bridge_response(resp)
        except httpx.RequestError as exc:
            return json.dumps(
                {"ok": False, "error": f"Could not connect to Valstorm Desktop bridge at {url}: {exc}"},
                indent=2,
            )

    async def desktop_ui_state() -> str:
        """Inspect the current live UI state of Valstorm Desktop.

        Returns active route (`pathname`), open panels, open floating dialogs,
        mounted record forms (with editable field API names and current values),
        and active data table selection.
        """
        url, token = _get_creds()
        try:
            async with _make_client(timeout_sec=10.0) as client:
                resp = await client.get(
                    f"{url}/v1/state",
                    headers={"Authorization": f"Bearer {token}"},
                )
            return _format_bridge_response(resp)
        except httpx.RequestError as exc:
            return json.dumps(
                {"ok": False, "error": f"Could not connect to Valstorm Desktop bridge at {url}: {exc}"},
                indent=2,
            )

    async def desktop_ui_command(
        domain: str,
        action: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_ms: int = 10000,
    ) -> str:
        """Execute a live Command Bus action in Valstorm Desktop and return its structured reply.

        Call `desktop_ui_catalog()` first if unsure of available commands or payload fields.
        Common examples:
          - Open floating Note form: domain="form", action="open_new", payload={"object": "note", "mode": "floating"}
          - Inspect active form fields: domain="form", action="query_fields", payload={}
          - Set a form field visibly: domain="form", action="set_field", payload={"field": "name", "value": "Call Notes"}
          - Link a lookup/compound_lookup: domain="form", action="set_lookup", payload={"field": "related_to", "targetObject": "contact", "query": "Jared Simpson"}
          - Save the active form (Tier 2): domain="form", action="submit", payload={}

        Args:
            domain: Command Bus domain (e.g. 'form', 'desktop', 'table').
            action: Command Bus action within the domain (e.g. 'open_new', 'set_field', 'navigate').
            payload: JSON dictionary matching the command's payloadSchema.
            timeout_ms: Maximum milliseconds to wait for Desktop renderer reply (default 10000).
        """
        url, token = _get_creds()
        resolved_payload: Dict[str, Any]
        if isinstance(payload, dict):
            resolved_payload = payload
        elif isinstance(payload, str):
            raw_payload = payload.strip()
            if not raw_payload:
                resolved_payload = {}
            else:
                try:
                    parsed_payload = json.loads(raw_payload)
                except json.JSONDecodeError as exc:
                    return json.dumps(
                        {"ok": False, "error": f"Invalid JSON string for payload: {exc}"},
                        indent=2,
                    )
                if not isinstance(parsed_payload, dict):
                    return json.dumps(
                        {"ok": False, "error": "payload must be a JSON object/dictionary."},
                        indent=2,
                    )
                resolved_payload = parsed_payload
        else:
            resolved_payload = {}

        body = {
            "domain": str(domain).strip(),
            "action": str(action).strip(),
            "payload": resolved_payload,
            "source": "vsagent",
            "timeout_ms": max(500, min(int(timeout_ms), 60000)),
        }
        try:
            async with _make_client(timeout_sec=(body["timeout_ms"] / 1000.0) + 5.0) as client:
                resp = await client.post(
                    f"{url}/v1/commands/execute",
                    json=body,
                    headers={"Authorization": f"Bearer {token}"},
                )
            return _format_bridge_response(resp)
        except httpx.RequestError as exc:
            return json.dumps(
                {"ok": False, "error": f"Could not connect to Valstorm Desktop bridge at {url}: {exc}"},
                indent=2,
            )

    return [desktop_ui_catalog, desktop_ui_state, desktop_ui_command]


def _format_bridge_response(resp: httpx.Response) -> str:
    try:
        parsed = resp.json()
    except Exception:
        parsed = {"ok": resp.is_success, "raw": resp.text}

    if not isinstance(parsed, dict):
        parsed = {"ok": resp.is_success, "data": parsed}

    parsed.setdefault("status_code", resp.status_code)
    if resp.status_code == 403 and "error" not in parsed:
        parsed["error"] = "UI control is disabled or command is restricted."
    return json.dumps(parsed, indent=2)


def register_desktop_ui_tools(
    registry: ToolRegistry,
    bridge_url: Optional[str] = None,
    bridge_token: Optional[str] = None,
    discovery_path: Optional[Path] = None,
    http_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> ToolRegistry:
    """Registers the live Valstorm Desktop UI control tools into a ToolRegistry."""
    for fn in create_desktop_ui_tools(
        bridge_url=bridge_url,
        bridge_token=bridge_token,
        discovery_path=discovery_path,
        http_transport=http_transport,
    ):
        registry.register(fn)
    return registry
