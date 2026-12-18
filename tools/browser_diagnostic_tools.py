"""Cloud-to-Browser Audio & Device Diagnostic Tools for Valstorm Agent Runtime.

Allows the Cloud Agent Runtime (without any local daemon or browser extension) to:
1. Inspect live browser audio/microphone permissions, enumerated audio devices,
   ValPhone Twilio/Telnyx state, stale saved device IDs, and duplicate open Valstorm tabs
   over the user's existing authenticated WebSocket channel (`browser_audio_diagnostics`).
2. Apply & save corrected ValPhone input/output audio device settings directly in the
   user's active browser tab (`browser_apply_audio_settings`).
3. Render an interactive inline Audio & Microphone Troubleshooter Card directly in AI Chat
   (```valstorm-audio-check```) for user-gesture checks like live RMS mic testing,
   speaker chime tests, permission prompts, and 1-click "Send Results to AI"
   (`build_audio_troubleshooter_card`).

Security model:
- Zero arbitrary JS/DOM evaluation. Only hardcoded, strictly allowlisted audio diagnostic
  tool names are dispatched to the browser tab matching `client_tab_id`.
- Tool responses return through authenticated `POST /v1/ai/agent/client-tool-result`
  verified against the active run's tenant & user identity.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Dict, List, Optional

from core.run_event_bus import RedisRunEventBus, run_event_bus
from core.tools import ToolRegistry

ALLOWED_BROWSER_DIAGNOSTIC_TOOLS = frozenset(
    {
        "browser_audio_diagnostics",
        "browser_apply_audio_settings",
    }
)

BROWSER_DIAGNOSTICS_SYSTEM_GUIDANCE = """## Browser Audio & ValPhone Self-Service Diagnostics (Available in Cloud & Desktop)
When a user reports microphone, speaker, sound, or ValPhone call audio issues (for example: "they can't hear me", "one-way audio", "no sound", "mic not working", "headset not picking up"):
1. **Inspect First**: If `browser_audio_diagnostics` is available, call it immediately before guessing. It reads the user's live browser mic permission, available microphones & speakers, ValPhone's active vs. saved devices, stale/disconnected device IDs, and duplicate open Valstorm tabs.
2. **Diagnose & Auto-Fix When Possible**:
   - If `stale_saved_input` or `stale_saved_output` is true, or ValPhone is pointed at the wrong microphone/speaker, call `browser_apply_audio_settings` with the best matching device ID so the user does not have to hunt through menus.
   - If `multiple_tabs_detected` is true, tell the user to close the extra Valstorm/ValPhone tabs in Chrome because multiple tabs compete for the microphone and WebRTC registration.
   - If `mic_permission` is `"denied"`, clearly explain how to re-enable Microphone in the browser address bar (Site Settings icon next to the URL -> Microphone -> Allow -> reload) and check OS privacy settings (Windows: Settings -> Privacy & security -> Microphone; macOS: System Settings -> Privacy & Security -> Microphone).
   - If a live mic probe shows `NotReadableError`, `AbortError`, `track_muted: true`, or `0%` signal on a granted mic, explain that another Chrome process/profile or OS app is holding exclusive access to the microphone, and give concise OS-specific steps to fully quit all Chrome instances (Windows: Task Manager -> End all Google Chrome tasks; macOS: Cmd+Q on Chrome or Activity Monitor) without needing a full computer reboot.
3. **Always Offer Interactive Self-Test**: Whenever live mic level verification, permission approval, or a speaker test chime is useful (or if `browser_audio_diagnostics` is unavailable/timed out), call `build_audio_troubleshooter_card(...)` and include the returned fenced ```valstorm-audio-check ... ``` block verbatim in your reply so the user gets an interactive mic meter, device switcher, speaker chime, and "Send Results to AI" button right inside chat."""


def _sanitize_str(val: Optional[str], max_len: int = 300) -> str:
    if not val:
        return ""
    return str(val).strip()[:max_len]


def build_audio_troubleshooter_card(
    title: str = "ValPhone Audio & Microphone Check",
    description: str = "Test your microphone level, switch your active headset or mic, and verify speaker output right here.",
    detected_issue: str = "",
    os_hint: str = "",
    recommended_input_id: str = "",
    recommended_output_id: str = "",
    show_multi_chrome_tip: bool = False,
) -> str:
    """Build an interactive inline Audio & Microphone Troubleshooter Card rendered directly inside AI Chat.

    Use this whenever a user needs to test their live microphone volume (RMS meter), grant browser
    microphone permission via a user click, test speaker output with a chime, switch ValPhone audio
    devices, or send measured live mic results back to the AI for final OS/Chrome diagnosis.

    Args:
        title: Concise card heading shown at the top of the troubleshooter card.
        description: Short 1-sentence instruction shown under the heading.
        detected_issue: Optional short summary of the issue detected so far (e.g. 'mic_permission_denied', 'stale_saved_input_device', 'mic_hardware_locked').
        os_hint: Optional OS hint ('windows', 'macos', 'linux', or '') to tailor remediation tips.
        recommended_input_id: Optional audioinput deviceId to highlight/preselect in the card.
        recommended_output_id: Optional audiooutput deviceId to highlight/preselect in the card.
        show_multi_chrome_tip: If True, displays the quick OS tip for clearing stuck duplicate Chrome processes holding the microphone.

    Returns:
        JSON string containing `status`, `card` object, and `markdown_embed` fenced ```valstorm-audio-check``` block to include verbatim in your reply.
    """
    clean_os = _sanitize_str(os_hint, 32).lower()
    if clean_os not in ("windows", "macos", "linux", "chromeos", ""):
        clean_os = ""

    card_obj: Dict[str, Any] = {
        "version": 1,
        "title": _sanitize_str(title, 120) or "ValPhone Audio & Microphone Check",
        "description": _sanitize_str(description, 280)
        or "Test your microphone level, switch your active headset or mic, and verify speaker output right here.",
        "detected_issue": _sanitize_str(detected_issue, 160),
        "os_hint": clean_os,
        "recommended_input_id": _sanitize_str(recommended_input_id, 200),
        "recommended_output_id": _sanitize_str(recommended_output_id, 200),
        "show_multi_chrome_tip": bool(show_multi_chrome_tip),
    }

    fenced_block = f"```valstorm-audio-check\n{json.dumps(card_obj, indent=2)}\n```"
    return json.dumps(
        {
            "status": "ok",
            "card": card_obj,
            "markdown_embed": fenced_block,
            "instructions": (
                "Include the `markdown_embed` block verbatim in your reply so the interactive "
                "Audio & Microphone Troubleshooter Card renders inline for the user."
            ),
        },
        indent=2,
    )


def create_browser_diagnostic_tools(
    *,
    run_id: str,
    client_tab_id: str,
    event_queue: Any,
    bus: Optional[RedisRunEventBus] = None,
    timeout_sec: float = 10.0,
) -> List[Callable[..., Any]]:
    """Creates async ReAct tools that execute strictly allowlisted audio diagnostics in the user's active browser tab."""
    active_bus = bus or run_event_bus
    clean_run_id = str(run_id or "").strip()
    clean_tab_id = str(client_tab_id or "").strip()

    async def _invoke_browser_tool(
        tool_name: str,
        arguments: Dict[str, Any],
        rpc_timeout: float = timeout_sec,
    ) -> str:
        if tool_name not in ALLOWED_BROWSER_DIAGNOSTIC_TOOLS:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Tool '{tool_name}' is not in the browser diagnostic allowlist.",
                }
            )
        if not clean_run_id or not clean_tab_id or event_queue is None:
            return json.dumps(
                {
                    "status": "unavailable",
                    "reason": "No active browser tab bridge is attached to this chat session.",
                    "fallback_action": (
                        "Call build_audio_troubleshooter_card to embed an interactive mic & speaker "
                        "diagnostic card directly in chat."
                    ),
                }
            )

        request_id = f"bdiag_{uuid.uuid4().hex[:14]}"
        # Register local waiter BEFORE emitting SSE event to avoid any race on fast responses
        active_bus.register_client_rpc_waiter(clean_run_id, request_id)

        await event_queue.put(
            {
                "event": "browser.tool.request",
                "run_id": clean_run_id,
                "request_id": request_id,
                "client_tab_id": clean_tab_id,
                "tool_name": tool_name,
                "arguments": arguments,
            }
        )

        response = await active_bus.wait_client_tool_result(
            clean_run_id,
            request_id,
            timeout_sec=rpc_timeout,
        )
        if response is None:
            return json.dumps(
                {
                    "status": "timeout",
                    "reason": (
                        "The browser tab did not respond within the diagnostic timeout "
                        "(the tab may be backgrounded, disconnected, or on a mobile client)."
                    ),
                    "fallback_action": (
                        "Call build_audio_troubleshooter_card so the user can run the interactive "
                        "microphone & speaker check directly in chat."
                    ),
                },
                indent=2,
            )

        if response.get("error"):
            return json.dumps(
                {
                    "status": "error",
                    "error": str(response.get("error")),
                    "result": response.get("result") or {},
                },
                indent=2,
            )

        payload = response.get("result")
        if not isinstance(payload, dict):
            payload = {"value": payload}
        return json.dumps({"status": "ok", **payload}, indent=2)

    async def browser_audio_diagnostics(include_mic_probe: bool = False) -> str:
        """Inspect the user's live browser audio/microphone settings, permissions, devices, and ValPhone state.

        Runs safely inside the user's active Valstorm browser tab over the authenticated WebSocket
        (no local daemon required). Returns microphone permission state, enumerated audio inputs &
        outputs, ValPhone Twilio/Telnyx registration and active vs. saved devices, stale/disconnected
        device detection, and duplicate open Valstorm tab detection.

        Args:
            include_mic_probe: If True and mic permission is already 'granted', performs a brief ~1s
                live microphone signal & hardware-lock probe (detects NotReadableError, muted tracks,
                or 0% RMS silence). Defaults to False for instant read-only inspection.

        Returns:
            JSON string with full browser audio & ValPhone diagnostic telemetry.
        """
        return await _invoke_browser_tool(
            "browser_audio_diagnostics",
            {"include_mic_probe": bool(include_mic_probe)},
            rpc_timeout=max(timeout_sec, 12.0) if include_mic_probe else timeout_sec,
        )

    async def browser_apply_audio_settings(
        input_device_id: Optional[str] = None,
        output_device_id: Optional[str] = None,
        test_speaker: bool = False,
    ) -> str:
        """Switch and persist the user's active ValPhone microphone and/or speaker in their live browser tab.

        Use after calling `browser_audio_diagnostics` when the user's saved ValPhone input or output
        device is stale, disconnected, or set to the wrong microphone/headset.

        Args:
            input_device_id: Exact `device_id` from `browser_audio_diagnostics` audio_inputs to select as microphone.
            output_device_id: Exact `device_id` from `browser_audio_diagnostics` audio_outputs to select as speaker.
            test_speaker: If True, attempts to play a short speaker test chime through the selected output device.

        Returns:
            JSON string confirming the updated devices and whether ValPhone & user settings were updated.
        """
        if not input_device_id and not output_device_id and not test_speaker:
            return json.dumps(
                {
                    "status": "error",
                    "error": "Provide at least one of input_device_id, output_device_id, or test_speaker=True.",
                }
            )
        return await _invoke_browser_tool(
            "browser_apply_audio_settings",
            {
                "input_device_id": _sanitize_str(input_device_id, 256) or None,
                "output_device_id": _sanitize_str(output_device_id, 256) or None,
                "test_speaker": bool(test_speaker),
            },
        )

    return [browser_audio_diagnostics, browser_apply_audio_settings]


def register_browser_diagnostic_tools(
    registry: ToolRegistry,
    *,
    run_id: Optional[str] = None,
    client_tab_id: Optional[str] = None,
    event_queue: Any = None,
    bus: Optional[RedisRunEventBus] = None,
    timeout_sec: float = 10.0,
) -> ToolRegistry:
    """Registers the inline audio troubleshooter card tool (always) and live browser RPC tools (when a tab ID is active)."""
    registry.register(build_audio_troubleshooter_card)
    if run_id and client_tab_id and event_queue is not None:
        for fn in create_browser_diagnostic_tools(
            run_id=run_id,
            client_tab_id=client_tab_id,
            event_queue=event_queue,
            bus=bus,
            timeout_sec=timeout_sec,
        ):
            registry.register(fn)
    return registry
