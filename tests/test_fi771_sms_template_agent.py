"""FI-771 Layer 3 Tests — SMS Template Builder Agent Tools, Permissions, Role-Aware Previews & Routing."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.context import BUILTIN_PROFILES, PROFILE_ALIASES, load_profile
from core.tools import ToolRegistry
from tools.sms_template_tools import (
    analyze_sms_metrics,
    build_sms_preview_card_block,
    compile_sms_blocks_to_text,
    create_sms_template_tools,
    resolve_admin_sms_builder_url,
    validate_sms_blocks,
)
from tools.valstorm_tools import register_valstorm_tools


def _tool_map(client):
    return {t.__name__: t for t in create_sms_template_tools(client=client)}


def test_profiles_and_registry_wire_sms_template_tools():
    ui_dev = BUILTIN_PROFILES["valstorm-ui-developer"]
    for tool_name in (
        "sms_template_check_access",
        "sms_template_inspect_context",
        "sms_template_preview",
        "sms_template_create_or_stage_draft",
        "sms_template_manage_draft",
    ):
        assert tool_name in ui_dev["allowed_tools"]
    assert "sms-template-builder" in ui_dev["attached_skill_slugs"]

    assert PROFILE_ALIASES["sms-template-builder"] == "valstorm-ui-developer"
    assert PROFILE_ALIASES["sms-builder"] == "valstorm-ui-developer"

    cos = load_profile("chief-of-staff")
    assert "sms_template_preview" in cos["allowed_tools"]
    assert "valstorm-sms-preview" in cos["system_prompt"]

    reg = ToolRegistry()
    register_valstorm_tools(reg, client=MagicMock())
    names = set(reg.list_tools())
    assert "sms_template_create_or_stage_draft" in names
    assert "sms_template_preview" in names


def test_validate_blocks_metrics_and_admin_url():
    blocks, errs = validate_sms_blocks(
        [
            {"type": "text", "props": {"content": "Hi {{contact.first_name}}!"}},
            {"type": "link", "props": {"label": "Book", "url": "https://valstorm.com/book"}},
            {"type": "opt_out", "props": {"content": "Reply STOP to opt out."}},
        ]
    )
    assert errs == []
    assert len(blocks) == 3
    compiled = compile_sms_blocks_to_text(blocks)
    assert compiled == "Hi {{contact.first_name}}!\nBook: https://valstorm.com/book\nReply STOP to opt out."

    metrics = analyze_sms_metrics(compiled)
    assert metrics["encoding"] == "GSM-7"
    assert metrics["segment_count"] == 1
    assert metrics["has_opt_out"] is True

    _, bad_errs = validate_sms_blocks([{"type": "hero", "props": {}}])
    assert bad_errs and "unsupported SMS block type" in bad_errs[0]

    url = resolve_admin_sms_builder_url("smte_123", org_id="org_abc", api_base_url="http://localhost:8010/v1")
    assert url == "http://localhost:5190/view/sms_template/smte_123?org_id=org_abc"

    non_admin_card = build_sms_preview_card_block(
        template_id="smte_123",
        name="Test SMS",
        body="Hello!",
        is_admin=False,
        admin_edit_url="https://admin.valstorm.com/view/sms_template/smte_123",
    )
    assert "```valstorm-sms-preview" in non_admin_card
    assert '"admin_edit_url": null' in non_admin_card


@pytest.mark.asyncio
async def test_sms_tools_enforce_permissions_and_zero_extra_columns():
    # 1. Denied user
    denied_client = MagicMock()
    denied_client.get_object_access = AsyncMock(
        return_value={
            "object": "sms_template",
            "can_read": False,
            "can_create": False,
            "can_update": False,
            "is_admin": False,
        }
    )
    denied_tools = _tool_map(denied_client)
    access_res = json.loads(await denied_tools["sms_template_check_access"]())
    assert access_res["allowed"] is False

    create_denied = await denied_tools["sms_template_create_or_stage_draft"](
        name="Denied SMS",
        blocks=[{"type": "text", "props": {"content": "Hi"}}],
    )
    assert "Permission denied" in create_denied

    # 2. Admin creating v1 -> ONLY name, body, code written (zero extra columns!) + admin link included
    admin_client = MagicMock()
    admin_client.base_url = "http://localhost:8010/v1"
    admin_client.get_object_access = AsyncMock(
        return_value={
            "object": "sms_template",
            "organization_id": "org_1",
            "can_read": True,
            "can_create": True,
            "can_update": True,
            "is_admin": True,
        }
    )
    admin_client.schema_inspect = AsyncMock(
        return_value={"properties": {"first_name": {"type": "string"}}}
    )
    admin_client.records_create = AsyncMock(return_value=[{"id": "smte_created_1"}])
    admin_client.stage_sms_template_draft = AsyncMock(
        return_value={"id": "smte_created_1", "name": "Reminder", "version": 1, "has_draft": True}
    )
    admin_client.commit_sms_template_draft = AsyncMock(
        return_value={"id": "smte_created_1", "name": "Reminder", "body": "New v2", "version": 2, "has_draft": False}
    )
    admin_client.preview_sms_template = AsyncMock(
        return_value={
            "template_id": "smte_created_1",
            "name": "Reminder",
            "body": "Hi {{contact.first_name}}!",
            "version": 2,
            "has_draft": False,
            "previewing_draft": False,
        }
    )
    admin_client.sql_query = AsyncMock(return_value=[{"id": "smte_created_1", "name": "Reminder", "code": {"version": 2, "blocks": [{"id": "b1", "type": "text"}]}}])

    tools = _tool_map(admin_client)
    res_v1 = await tools["sms_template_create_or_stage_draft"](
        name="Reminder",
        blocks=[
            {"type": "text", "props": {"content": "Hi {{contact.first_name}}!"}},
            {"type": "opt_out", "props": {"content": "Reply STOP to opt out."}},
        ],
    )
    assert "```valstorm-sms-preview" in res_v1
    assert "http://localhost:5190/view/sms_template/smte_created_1?org_id=org_1" in res_v1
    created_payload = admin_client.records_create.call_args[0][1][0]
    assert set(created_payload.keys()) == {"name", "body", "code"}
    assert created_payload["code"]["version"] == 1

    # 3. Stage draft & commit -> v2
    res_draft = await tools["sms_template_create_or_stage_draft"](
        name="Reminder",
        template_id="smte_created_1",
        blocks=[{"type": "text", "props": {"content": "New v2"}}],
    )
    assert '"status": "draft_staged"' in res_draft
    assert '"is_draft": true' in res_draft

    res_commit = await tools["sms_template_manage_draft"](
        template_id="smte_created_1",
        action="commit",
    )
    assert '"status": "draft_committed"' in res_commit
    assert '"version": 2' in res_commit

    # 4. Preview tool for non-admin omits Admin URL
    non_admin_client = MagicMock()
    non_admin_client.get_object_access = AsyncMock(
        return_value={"object": "sms_template", "org_id": "org_1", "can_read": True, "is_admin": False}
    )
    non_admin_client.preview_sms_template = admin_client.preview_sms_template
    non_admin_client.sql_query = admin_client.sql_query
    non_admin_preview = await _tool_map(non_admin_client)["sms_template_preview"](
        template_id="smte_created_1"
    )
    assert "```valstorm-sms-preview" in non_admin_preview
    assert '"admin_edit_url": null' in non_admin_preview
    assert "must be an admin" in non_admin_preview
