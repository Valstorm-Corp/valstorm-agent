"""Unit tests for Just-In-Time Ephemeral Interactive Guide Tools."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.ephemeral_guide_tools import (
    build_interactive_walkthrough,
    lookup_ui_selectors,
    register_ephemeral_guide_tools,
)
from core.tools import ToolRegistry


def test_lookup_ui_selectors_finds_dashboard_and_filter_controls():
    res = json.loads(lookup_ui_selectors(query="dashboard widget"))
    ids = {s["id"] for s in res["selectors"]}
    assert "dashboard-v2-edit-btn" in ids
    assert "dashboard-v2-add-widget-btn" in ids
    assert len(res["supported_start_urls"]) >= 1

    res_f = json.loads(lookup_ui_selectors(query="filter", surface="list_filters"))
    f_ids = {s["id"] for s in res_f["selectors"]}
    assert "workspace-pane-1-list-filter-trigger-btn" in f_ids
    assert "workspace-pane-1-list-filter-add-button" in f_ids


def test_build_interactive_walkthrough_validates_and_rejects_hallucinated_ids():
    bad = json.loads(
        build_interactive_walkthrough(
            title="Broken Hallucinated Guide",
            start_url="/view/report",
            steps=[
                {
                    "title": "Intro",
                    "content": "Welcome",
                    "targetElementId": "main-workspace-content",
                    "advanceCondition": {"type": "manual"},
                },
                {
                    "title": "Fake Button",
                    "content": "Click a fake button",
                    "targetElementId": "totally-hallucinated-dashboard-edit-button",
                    "advanceCondition": {"type": "click"},
                },
            ],
        )
    )
    assert bad["status"] == "validation_failed"
    assert len(bad["invalid_targets"]) == 1
    assert bad["invalid_targets"][0]["invalid_id"] == "totally-hallucinated-dashboard-edit-button"


def test_build_interactive_walkthrough_returns_valid_ephemeral_guide_and_fence():
    ok = json.loads(
        build_interactive_walkthrough(
            title="Create a Custom Report",
            description="Hands-on guide to opening Reports and building a new report.",
            start_url="/view/report",
            steps=[
                {
                    "title": "Reports Overview",
                    "content": "Welcome to Reports! Click Next to create your first report.",
                    "targetElementId": "main-workspace-content",
                    "advanceCondition": {"type": "manual"},
                },
                {
                    "title": "Click + New",
                    "content": "Click + New in the top-right corner to open the Report Builder.",
                    "targetElementId": "workspace-pane-1-list-header-new-record-btn",
                    "advanceCondition": {"type": "click"},
                },
            ],
        )
    )
    assert ok["status"] == "ok"
    assert ok["guide"]["ephemeral"] is True
    assert ok["guide"]["start_url"] == "/view/report"
    assert ok["step_count"] == 2
    assert "```valstorm-guide" in ok["markdown_embed"]


def test_register_ephemeral_guide_tools_binds_both_tools():
    reg = ToolRegistry()
    register_ephemeral_guide_tools(reg)
    names = set(reg._tools.keys())
    assert "lookup_ui_selectors" in names
    assert "build_interactive_walkthrough" in names


def test_build_interactive_walkthrough_supports_command_center_integrations():
    ok = json.loads(
        build_interactive_walkthrough(
            title="Connect QuickBooks Online",
            description="Walk through connecting QuickBooks for your organization.",
            start_url="app://command-center/integrations",
            steps=[
                {
                    "title": "Integrations Overview",
                    "content": "Welcome to Integrations!",
                    "targetElementId": "command-center-integrations-tab",
                    "advanceCondition": {"type": "manual"},
                },
                {
                    "title": "Open QuickBooks",
                    "content": "Click the QuickBooks card to open configuration.",
                    "targetElementId": "integrations-org-plugin-card-quickbooks",
                    "advanceCondition": {"type": "click"},
                },
                {
                    "title": "Start OAuth When Ready",
                    "content": "Click Connect via OAuth when ready to authorize with Intuit.",
                    "targetElementId": "org-connect-oauth-btn",
                    "advanceCondition": {"type": "manual"},
                },
            ],
        )
    )
    assert ok["status"] == "ok"
    assert ok["guide"]["start_url"] == "app://command-center/integrations"
    assert ok["step_count"] == 3


def test_every_atlas_selector_exists_in_live_frontend_or_verified_seed():
    repo_root = Path(__file__).resolve().parents[3]
    atlas = json.loads((repo_root / "apps/agent-runtime/data/ui_selector_atlas.json").read_text())
    seed_txt = (repo_root / "apps/open-api/app/seed_data/onboarding_guides_seed.json").read_text()

    # Collect all static frontend files once
    code_blob_parts = [seed_txt]
    for folder in [
        repo_root / "apps/valstorm-desktop/src",
        repo_root / "packages/workspace/src",
        repo_root / "packages/data-grid/src",
        repo_root / "packages/analytics/src",
        repo_root / "packages/app-builder/src",
    ]:
        if folder.exists():
            for f in folder.rglob("*.tsx"):
                code_blob_parts.append(f.read_text(errors="ignore"))
    code_blob = "\n".join(code_blob_parts)

    missing = []
    for entry in atlas["selectors"]:
        sid = entry["id"]
        # Strip dynamic prefixes like workspace-pane-1- or right-utility-panel- for substring check
        core = sid
        for pref in (
            "workspace-pane-1-",
            "right-utility-panel-utility-btn-",
            "right-utility-panel-",
            "workspace-option-",
            "command-center-tab-",
            "integrations-filter-scope-",
            "integrations-filter-status-",
        ):
            if core.startswith(pref):
                core = core[len(pref):]
        if sid not in code_blob and core not in code_blob:
            missing.append(sid)

    assert not missing, f"Unverified selectors in ui_selector_atlas.json: {missing}"
