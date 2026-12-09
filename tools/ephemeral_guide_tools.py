"""Just-In-Time Ephemeral Interactive Guide Tools for Valstorm Agent Runtime.

Enables even the **cloud** agent runtime (which has no direct local Desktop/Playwright
bridge) to generate grounded, interactive, click-through walkthroughs on the fly for
whatever task a user wants to learn hands-on!

Workflow:
  1. Agent calls `lookup_ui_selectors(query)` to inspect real, verified Valstorm Desktop
     UI `targetElementId`s and `start_url` routes from `data/ui_selector_atlas.json`.
  2. Agent calls `build_interactive_walkthrough(title, description, steps, start_url)`
     which strictly validates every `targetElementId` against the Atlas (returning
     helpful closest-match suggestions on any hallucinated selector so the LLM
     self-corrects before answering the user).
  3. Tool returns a clean fenced ```valstorm-guide``` JSON payload. `ChatMessage.tsx`
     parses either the fenced block OR the tool result directly and renders a 1-click
     [▶ Start Custom Tour] hero banner that launches `GuideRunner` in memory (zero DB writes).
"""

from __future__ import annotations

import difflib
import json
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.tools import ToolRegistry

_ATLAS_PATH = Path(__file__).resolve().parent.parent / "data" / "ui_selector_atlas.json"

# Dynamic selector patterns that are legitimately generated per-object/per-row at runtime
_DYNAMIC_ID_PATTERNS = [
    re.compile(r"^row-record-tree-category-\d+$"),
    re.compile(r"^left-nav-records-add-schema-\d+$"),
    re.compile(r"^workspace-option-[a-z0-9_-]+$"),
    re.compile(r"^cloud-vault-root-\d+(-add-file-btn)?$"),
    re.compile(r"^ai-chat-command-option-[a-z0-9_-]+$"),
    re.compile(r"^workspace-pane-\d+-[a-z0-9_-]+$"),
    re.compile(r"^command-center-tab-[a-z0-9_-]+$"),
    re.compile(r"^integrations-(org-|shared-org-)?plugin-(card|oauth-btn|reauth-btn|status|details-btn)-[a-z0-9_]+$"),
    re.compile(r"^integrations-org-card-open-detail-[a-z0-9_]+$"),
    re.compile(r"^integrations-org-detail-view-[a-z0-9_]+$"),
    re.compile(r"^integrations-cred-input-[a-z0-9_-]+$"),
    re.compile(r"^integrations-filter-(scope|status)-[a-z0-9_-]+$"),
]

_VALID_ADVANCE_TYPES = {"manual", "click", "right_click", "contextmenu", "keydown", "input", "enter"}

EPHEMERAL_GUIDE_SYSTEM_GUIDANCE = """## Just-In-Time Interactive Walkthroughs (Available in Browser & Desktop)
When a user asks **"how do I..."**, **"teach me..."**, **"walk me through..."**, or says they want to **learn hands-on** how to do something in Valstorm (such as connecting an integration, creating a report, building a dashboard, filtering records, organizing Cloud Vaults, or using ValPhone):
1. For **third-party integrations** (Google Workspace, Microsoft 365, QuickBooks, Stripe, Slack, GitHub, Salesforce, HubSpot, Telnyx, Cloudflare, DigitalOcean, Azure, LinkedIn):
   - First search `valstorm_vfs_search` for that integration's guide in `07_Integrations` to pull exact vendor prerequisites, OAuth vs. BYOK steps, and required scopes.
   - Set `start_url="app://command-center/integrations"`.
   - Use the EXACT verified **Details button** ID to open an integration's detail view:
     - **Org-Scoped integrations** (`github`, `stripe`, `salesforce`, `azure`, `cloudflare`, `hubspot`, `digitalocean`, `telnyx`, `linkedin`): click **`integrations-org-card-open-detail-<plugin_id>`** (opens `integrations-org-detail-view`, with `org-connect-oauth-btn`, `org-add-token-btn`, `integrations-org-detail-verify-btn`, `integrations-org-detail-find-info-card`).
     - **User-Scoped / Personal integrations** (`google_workspace`, `microsoft_365`, `quickbooks`, `slack`, `github`, `linkedin`): click **`integrations-plugin-details-btn-<plugin_id>`** (opens `integrations-user-detail-view` with `integrations-user-available-actions-card` and `integrations-user-detail-back-btn`; or spotlight `integrations-plugin-oauth-btn-<plugin_id>` as `manual` on the card!).
   - Always make external OAuth / Save / API Key submission steps `advanceCondition={"type": "manual"}` so the user completes external login/credentials at their own pace without data mutations.
2. Always call `lookup_ui_selectors(query=...)` first to fetch real, verified `targetElementId` values and supported `start_url` routes (`/view/<object>`, `app://command-center/<tab>`). Never invent selector IDs from memory.
3. Call `build_interactive_walkthrough(title=..., description=..., start_url=..., steps=...)` with 4-9 concise, non-destructive steps.
4. Include the returned fenced ```valstorm-guide ... ``` block verbatim at the end of your reply alongside a brief explanation so the user gets an instant **[Start Custom Tour]** card right in chat!"""


@lru_cache(maxsize=1)
def _load_atlas() -> Dict[str, Any]:
    if not _ATLAS_PATH.exists():
        return {"selectors": [], "supported_start_urls": []}
    return json.loads(_ATLAS_PATH.read_text(encoding="utf-8"))


def _all_known_selector_ids() -> set[str]:
    atlas = _load_atlas()
    return {str(item["id"]) for item in atlas.get("selectors", []) if item.get("id")}


def _is_valid_selector(selector_id: str) -> bool:
    clean = selector_id.lstrip("#").strip()
    if not clean:
        return False
    if clean in _all_known_selector_ids():
        return True
    return any(pat.match(clean) for pat in _DYNAMIC_ID_PATTERNS)


def lookup_ui_selectors(query: str = "", surface: str = "") -> str:
    """Search the verified Valstorm Desktop UI Selector Atlas for real targetElementId values and start_url routes.

    Args:
        query: Keyword(s) describing the feature or UI action (e.g. 'report', 'dashboard', 'filter', 'vault', 'share', 'phone', 'new record').
        surface: Optional surface filter ('shell', 'navigation', 'records', 'list_views', 'list_filters', 'dashboards', 'vfs_files', 'editor', 'ai_chat', 'right_panel', 'valphone').
    """
    atlas = _load_atlas()
    selectors = atlas.get("selectors", [])
    tokens = [t for t in re.split(r"[\s,/_-]+", (query or "").lower().strip()) if t]
    surface_low = (surface or "").lower().strip()

    scored: List[tuple[int, Dict[str, Any]]] = []
    for item in selectors:
        item_surface = str(item.get("surface", "")).lower()
        if surface_low and item_surface != surface_low:
            continue
        haystack = " ".join(
            [
                str(item.get("id", "")),
                item_surface,
                str(item.get("label", "")),
                str(item.get("description", "")),
                str(item.get("requires", "")),
            ]
        ).lower()

        if not tokens:
            scored.append((1, item))
            continue

        score = 0
        for tok in tokens:
            if tok in str(item.get("id", "")).lower():
                score += 4
            elif tok in str(item.get("label", "")).lower():
                score += 3
            elif tok in item_surface:
                score += 3
            elif tok in haystack:
                score += 2
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: (-pair[0], pair[1].get("surface", ""), pair[1].get("id", "")))
    matches = [item for _, item in scored[:25]]

    # Always include shell overview anchor & start_url guidance so the agent builds grounded tours
    return json.dumps(
        {
            "matched_count": len(matches),
            "supported_start_urls": atlas.get("supported_start_urls", []),
            "selectors": matches,
            "tip": (
                "Set start_url='/view/<object_api_name>' (e.g. '/view/report', '/view/dashboard', '/view/task') "
                "to automatically open that object's live view when the user clicks Start Custom Tour! "
                "Use advanceCondition={'type':'manual'} for informational spotlights and {'type':'click'} only "
                "when clicking the target genuinely opens the next step's UI."
            ),
        },
        indent=2,
    )


def build_interactive_walkthrough(
    title: str,
    steps: List[Dict[str, Any]],
    description: str = "",
    start_url: str = "",
    end_description: str = "",
) -> str:
    """Build and strictly validate a temporary in-memory interactive walkthrough for the user to launch directly in chat.

    Args:
        title: Concise walkthrough title (e.g. 'Create a Custom Sales Report').
        steps: Ordered list of 2-12 step dicts. Each step needs:
            - title (str): Short step heading
            - content (str): Clear, actionable instruction (no em-dashes)
            - targetElementId (str, optional): Verified ID from lookup_ui_selectors (omit for centered modal intro)
            - targetTextFilter (str, optional): Visible label filter when targeting indexed rows (e.g. 'Task', 'Report')
            - prefillValue (str, optional): Helpful sample value to prefill into an input
            - advanceCondition (dict, optional): {'type': 'manual' | 'click' | 'right_click' | 'keydown', 'key'?: 'Enter'}
        description: Short 1-sentence summary shown on the chat launch card.
        start_url: Optional route opened automatically when tour starts (e.g. '/view/report', '/view/dashboard', '/view/task', '/view/ai_chat/new').
        end_description: Optional completion message shown when the user finishes the walkthrough.
    """
    if not title or not str(title).strip():
        return json.dumps({"status": "error", "error": "title is required."})
    if not isinstance(steps, list) or len(steps) < 2:
        return json.dumps({"status": "error", "error": "steps must be a list of at least 2 steps."})
    if len(steps) > 14:
        return json.dumps({"status": "error", "error": "Keep ephemeral walkthroughs concise (<= 14 steps)."})

    known_ids = sorted(_all_known_selector_ids())
    invalid_targets: List[Dict[str, Any]] = []
    normalized_steps: List[Dict[str, Any]] = []

    for idx, raw in enumerate(steps, 1):
        if not isinstance(raw, dict):
            return json.dumps({"status": "error", "error": f"Step {idx} must be an object."})
        st_title = str(raw.get("title") or "").strip()
        st_content = str(raw.get("content") or "").strip()
        if not st_title or not st_content:
            return json.dumps({"status": "error", "error": f"Step {idx} requires non-empty title and content."})

        raw_tid = raw.get("targetElementId") or raw.get("target_element_id") or ""
        clean_tid = str(raw_tid).lstrip("#").strip()
        if clean_tid and not _is_valid_selector(clean_tid):
            suggestions = difflib.get_close_matches(clean_tid, known_ids, n=5, cutoff=0.35)
            invalid_targets.append(
                {
                    "step": idx,
                    "invalid_id": clean_tid,
                    "closest_verified_ids": suggestions,
                }
            )
            continue

        adv_raw = raw.get("advanceCondition") or raw.get("advance_condition") or {"type": "manual"}
        if isinstance(adv_raw, str):
            adv_raw = {"type": adv_raw}
        adv_type = str(adv_raw.get("type") or "manual").lower().strip()
        if adv_type not in _VALID_ADVANCE_TYPES:
            adv_type = "manual"
        adv_obj: Dict[str, Any] = {"type": adv_type}
        if adv_type == "keydown":
            adv_obj["key"] = str(adv_raw.get("key") or "Enter")

        step_entry: Dict[str, Any] = {
            "id": str(raw.get("id") or f"ephem_step_{idx}"),
            "title": st_title,
            "content": st_content,
            "type": "tooltip" if clean_tid else "modal",
            "advanceCondition": adv_obj,
        }
        if clean_tid:
            step_entry["targetElementId"] = clean_tid
        if raw.get("targetTextFilter"):
            step_entry["targetTextFilter"] = str(raw["targetTextFilter"]).strip()
        if raw.get("prefillValue"):
            step_entry["prefillValue"] = str(raw["prefillValue"])
        normalized_steps.append(step_entry)

    if invalid_targets:
        return json.dumps(
            {
                "status": "validation_failed",
                "error": (
                    "One or more steps used an unverified targetElementId. "
                    "Call lookup_ui_selectors() or pick from closest_verified_ids, then retry build_interactive_walkthrough()."
                ),
                "invalid_targets": invalid_targets,
            },
            indent=2,
        )

    clean_start_url = str(start_url or "").strip()
    if (
        clean_start_url
        and not clean_start_url.startswith("/")
        and not clean_start_url.startswith("app://")
    ):
        clean_start_url = f"/{clean_start_url}"

    guide_obj: Dict[str, Any] = {
        "id": f"gui_ephem_{uuid.uuid4().hex[:10]}",
        "name": str(title).strip(),
        "description": str(description or f"Custom {len(normalized_steps)}-step interactive walkthrough.").strip(),
        "ephemeral": True,
        "active": True,
        "category": "feature_walkthrough",
        "start_url": clean_start_url,
        "start_description": str(description or "").strip(),
        "end_description": str(
            end_description or "Walkthrough complete! Ask me anytime if you want another hands-on tour."
        ).strip(),
        "steps": normalized_steps,
    }

    fenced_block = f"```valstorm-guide\n{json.dumps(guide_obj, indent=2)}\n```"

    return json.dumps(
        {
            "status": "ok",
            "guide_id": guide_obj["id"],
            "step_count": len(normalized_steps),
            "guide": guide_obj,
            "markdown_embed": fenced_block,
            "instruction": (
                "Include `markdown_embed` verbatim at the end of your reply so the user sees "
                "a 1-click [Start Custom Tour] card in chat."
            ),
        },
        indent=2,
    )


def register_ephemeral_guide_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register Just-In-Time Ephemeral Walkthrough tools on an Agent ToolRegistry."""
    registry.register(lookup_ui_selectors)
    registry.register(build_interactive_walkthrough)
    return registry
