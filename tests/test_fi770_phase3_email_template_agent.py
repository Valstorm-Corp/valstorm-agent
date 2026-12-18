"""
FI-770 Phase 3 — Valstorm UI Developer Email Template Tools & Chief of Staff Routing.

Covers:
1. Built-in `valstorm-ui-developer` profile, legacy/friendly aliases, strict tool isolation,
   and Chief of Staff Delegation Matrix + `delegate_task` docstring.
2. Deterministic block validation (all 13 block types), merge-field schema validation,
   responsive Outlook-safe HTML + plain-text compilation, and environment-aware Admin URLs.
3. Three-persona permission enforcement (no access, non-admin with access, admin with access)
   across `email_template_check_access`, `email_template_inspect_context`,
   `email_template_create_or_stage_draft`, and `email_template_manage_draft`.
4. Fenced ```valstorm-email-preview``` card output (role-aware `admin_edit_url` hidden for non-admins).
"""

from __future__ import annotations

import json
import re
from unittest.mock import AsyncMock, MagicMock

import pytest
from core.context import BUILTIN_PROFILES, PROFILE_ALIASES, load_profile
from tools.delegation import delegate_task
from tools.email_template_tools import (
    ALLOWED_EMAIL_BLOCK_TYPES,
    compile_email_blocks_to_html,
    compile_html_to_plain_text,
    create_email_template_tools,
    extract_mustache_variables,
    resolve_admin_email_builder_url,
    validate_email_blocks,
    validate_merge_fields,
)
from tools.valstorm_tools import create_valstorm_tools


def _extract_preview_card(text: str) -> dict:
    match = re.search(r"```valstorm-email-preview\s*\n(.*?)\n```", text, re.S)
    assert match is not None, f"Expected fenced valstorm-email-preview block in:\n{text}"
    return json.loads(match.group(1))


def _make_mock_client(
    *,
    base_url: str = "http://localhost:8010/v1",
    access: dict | None = None,
    schemas: dict[str, dict] | None = None,
    sql_rows: list[dict] | None = None,
):
    client = MagicMock()
    client.base_url = base_url
    client.get_object_access = AsyncMock(
        return_value=access
        or {
            "object": "email_template",
            "user_id": "user_admin_1",
            "organization_id": "org_test_1",
            "is_admin": True,
            "can_read": True,
            "can_create": True,
            "can_update": True,
            "can_delete": True,
            "can_edit_in_admin": True,
        }
    )
    client.sql_query = AsyncMock(return_value=sql_rows if sql_rows is not None else [])

    async def _schema_inspect(api_name=None):
        if schemas and api_name in schemas:
            return schemas[api_name]
        return {"api_name": api_name or "contact", "properties": {"first_name": {"type": "string"}, "email": {"type": "string"}}}

    client.schema_inspect = AsyncMock(side_effect=_schema_inspect)
    client.records_create = AsyncMock(
        return_value=[{"id": "emat_created_001", "name": "Welcome Email", "subject": "Welcome {{contact.first_name}}!"}]
    )
    client.stage_email_template_draft = AsyncMock(
        return_value={
            "id": "emat_live_001",
            "name": "Welcome Email",
            "subject": "Live Subject",
            "version": 1,
            "has_draft": True,
            "draft": {"subject": "Draft v2 Subject", "preheader": "Updated snippet"},
        }
    )
    client.commit_email_template_draft = AsyncMock(
        return_value={
            "id": "emat_live_001",
            "name": "Welcome Email",
            "subject": "Draft v2 Subject",
            "version": 2,
            "has_draft": False,
            "preheader": "Updated snippet",
        }
    )
    client.discard_email_template_draft = AsyncMock(
        return_value={
            "id": "emat_live_001",
            "name": "Welcome Email",
            "subject": "Live Subject",
            "version": 1,
            "has_draft": False,
            "preheader": "Original snippet",
        }
    )
    client.preview_email_template = AsyncMock(
        return_value={
            "subject": "Welcome {{contact.first_name}}!",
            "preheader": "Glad you're here",
            "html_content": "<h1>Welcome</h1>",
            "plain_text_content": "Welcome",
            "version": 1,
            "has_draft": False,
            "previewing_draft": False,
        }
    )
    return client


# ---------------------------------------------------------------------------
# 1. Profile, Aliases, Chief of Staff Delegation & Tool Isolation
# ---------------------------------------------------------------------------


def test_valstorm_ui_developer_profile_aliases_and_chief_of_staff_routing(tmp_path, monkeypatch):
    monkeypatch.setenv("VALSTORM_PROFILES_DIR", str(tmp_path))

    assert "valstorm-ui-developer" in BUILTIN_PROFILES
    prof = BUILTIN_PROFILES["valstorm-ui-developer"]
    assert prof["name"] == "Valstorm UI Developer"
    assert prof["api_name"] == "valstorm-ui-developer"

    allowed = set(prof["allowed_tools"])
    assert {
        "email_template_check_access",
        "email_template_inspect_context",
        "email_template_create_or_stage_draft",
        "email_template_manage_draft",
        "clarify",
    } <= allowed

    # Strict isolation: must NOT hold devops/finance/meta/terminal tools
    for forbidden in ("terminal_exec", "write_file", "quickbooks_delete_invoice", "azure_deploy_valstorm_stack", "valstorm_record_cud"):
        assert forbidden not in allowed

    # Friendly aliases resolve to valstorm-ui-developer
    for alias in ("ui-developer", "email-template-builder", "email-builder", "template-creator"):
        assert PROFILE_ALIASES[alias] == "valstorm-ui-developer"
        assert load_profile(alias)["api_name"] == "valstorm-ui-developer"

    # Chief of Staff delegates email templates to valstorm-ui-developer & preserves preview card
    cos_prompt = BUILTIN_PROFILES["chief-of-staff"]["system_prompt"]
    assert "valstorm-ui-developer" in cos_prompt
    assert "valstorm-email-preview" in cos_prompt

    # delegate_task docstring advertises valstorm-ui-developer
    assert "valstorm-ui-developer" in (delegate_task.__doc__ or "")


def test_db_backed_chief_of_staff_profile_gets_valstorm_ui_developer_delegation(tmp_path, monkeypatch):
    # Simulate an older tenant DB / disk `chief-of-staff` profile that predates FI-770
    legacy_cos = {
        "id": "aia_f9be92e788ac501d",
        "name": "Chief of Staff",
        "api_name": "chief-of-staff",
        "system_prompt": "You are Chief of Staff. Delegate to marketer and valstorm-developer.",
        "allowed_tools": ["delegate_task"],
    }
    (tmp_path / "chief-of-staff.json").write_text(json.dumps(legacy_cos), encoding="utf-8")
    monkeypatch.setenv("VALSTORM_PROFILES_DIR", str(tmp_path))

    loaded = load_profile("chief-of-staff")
    assert "valstorm-ui-developer" in loaded["system_prompt"]
    assert "valstorm-email-preview" in loaded["system_prompt"]
    assert "email_template_preview" in loaded["allowed_tools"]


def test_register_valstorm_tools_includes_all_four_email_template_tools():
    client = _make_mock_client()
    tool_names = {t.__name__ for t in create_valstorm_tools(client=client)}
    assert {
        "email_template_check_access",
        "email_template_inspect_context",
        "email_template_create_or_stage_draft",
        "email_template_manage_draft",
    } <= tool_names


# ---------------------------------------------------------------------------
# 2. Block Validation, Merge-Field Checking, HTML/Plain-Text & Admin URLs
# ---------------------------------------------------------------------------


def test_validate_email_blocks_and_merge_fields():
    assert len(ALLOWED_EMAIL_BLOCK_TYPES) == 13

    valid_blocks = [
        {"type": "header", "props": {"brandName": "Acme"}},
        {"type": "hero", "props": {"title": "Hi {{contact.first_name}}", "buttonText": "Open", "buttonLink": "https://acme.com"}},
        {
            "type": "columns",
            "props": {"columns": 2},
            "children": [
                [{"type": "text", "props": {"content": "Left {{contact.nonexistent_field}}"}}],
                [{"type": "button", "props": {"text": "Go", "link": "https://acme.com"}}],
            ],
        },
        {"type": "footer", "props": {"companyName": "Acme Inc", "unsubscribeText": "Unsubscribe", "unsubscribeUrl": "{{unsubscribe_url}}"}},
    ]
    normalized, errors = validate_email_blocks(valid_blocks)
    assert errors == []
    assert len(normalized) == 4
    assert all(b.get("id") for b in normalized)
    assert normalized[2]["children"][0][0].get("id")

    # Unsupported block type rejected with helpful message
    _, bad_errors = validate_email_blocks([{"type": "carousel_widget", "props": {}}])
    assert len(bad_errors) == 1
    assert "carousel_widget" in bad_errors[0]

    # Merge-field extraction & validation
    tokens = extract_mustache_variables(["Hi {{contact.first_name}}", "{{contact.nonexistent_field}}", "{{unsubscribe_url}}"])
    warnings = validate_merge_fields(tokens, {"contact": {"first_name", "last_name", "email"}})
    assert any("contact.nonexistent_field" in w for w in warnings)
    assert not any("contact.first_name" in w for w in warnings)
    assert not any("unsubscribe_url" in w for w in warnings)


def test_compile_email_blocks_to_html_and_plain_text():
    blocks = [
        {"id": "b1", "type": "header", "props": {"brandName": "Valstorm", "tagline": "Ops Engine"}},
        {"id": "b2", "type": "hero", "props": {"eyebrow": "WELCOME", "title": "Hello {{contact.first_name}}", "subtitle": "Let's get started.", "buttonText": "Start", "buttonLink": "https://valstorm.com/start"}},
        {"id": "b3", "type": "callout", "props": {"title": "Tip", "content": "Reply anytime for help."}},
        {"id": "b4", "type": "spacer", "props": {"height": "20px"}},
        {"id": "b5", "type": "footer", "props": {"companyName": "Valstorm LLC", "unsubscribeText": "Unsubscribe", "unsubscribeUrl": "{{unsubscribe_url}}"}},
    ]
    html = compile_email_blocks_to_html(
        blocks,
        background_color="#f4f4f4",
        content_background_color="#ffffff",
        preheader="Welcome aboard snippet",
        subject="Welcome!",
    )
    assert "<!DOCTYPE html>" in html
    assert "@media only screen and (max-width: 620px)" in html
    assert "<!--[if mso]>" in html
    assert "Welcome aboard snippet" in html
    assert "Hello {{contact.first_name}}" in html
    assert "https://valstorm.com/start" in html

    plain = compile_html_to_plain_text(html)
    assert "Hello {{contact.first_name}}" in plain
    assert "Start (https://valstorm.com/start)" in plain
    assert "Valstorm LLC" in plain
    assert "Welcome aboard snippet" not in plain
    assert "@media" not in plain


def test_resolve_admin_email_builder_url_per_environment(monkeypatch):
    monkeypatch.delenv("VALSTORM_ADMIN_URL", raising=False)
    assert (
        resolve_admin_email_builder_url("emat_1", "org_abc", "http://localhost:8010/v1")
        == "http://localhost:5190/view/email_template/emat_1?org_id=org_abc"
    )
    assert (
        resolve_admin_email_builder_url("emat_1", "org_abc", "http://open-api:8000/v1")
        == "http://localhost:5190/view/email_template/emat_1?org_id=org_abc"
    )
    assert (
        resolve_admin_email_builder_url("emat_1", "org_abc", "https://api-dev.valstorm.com/v1")
        == "https://admin-dev.valstorm.com/view/email_template/emat_1?org_id=org_abc"
    )
    assert (
        resolve_admin_email_builder_url("emat_1", "org_abc", "https://api.valstorm.com/v1")
        == "https://admin.valstorm.com/view/email_template/emat_1?org_id=org_abc"
    )

    monkeypatch.setenv("VALSTORM_ADMIN_URL", "https://custom-admin.example.com/")
    assert (
        resolve_admin_email_builder_url("emat_1", "org_abc", "https://api.valstorm.com/v1")
        == "https://custom-admin.example.com/view/email_template/emat_1?org_id=org_abc"
    )


# ---------------------------------------------------------------------------
# 3. Three-Persona Permission Gating & Full Tool Lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_permission_user_is_blocked_immediately():
    client = _make_mock_client(
        access={
            "object": "email_template",
            "user_id": "user_locked",
            "organization_id": "org_test_1",
            "is_admin": False,
            "can_read": False,
            "can_create": False,
            "can_update": False,
            "can_delete": False,
            "can_edit_in_admin": False,
        }
    )
    tools = {t.__name__: t for t in create_email_template_tools(client=client)}

    access_res = json.loads(await tools["email_template_check_access"]())
    assert access_res["can_read"] is False
    assert access_res["can_create"] is False
    assert access_res["allowed"] is False

    create_res = await tools["email_template_create_or_stage_draft"](
        name="Blocked",
        subject="Blocked",
        blocks=[{"type": "text", "props": {"content": "Hi"}}],
    )
    assert "permission" in create_res.lower()
    client.records_create.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_admin_with_permission_creates_v1_with_preview_only_and_no_admin_link():
    client = _make_mock_client(
        base_url="https://api.valstorm.com/v1",
        access={
            "object": "email_template",
            "user_id": "user_marketer",
            "organization_id": "org_test_1",
            "is_admin": False,
            "can_read": True,
            "can_create": True,
            "can_update": True,
            "can_delete": False,
            "can_edit_in_admin": False,
        },
    )
    tools = {t.__name__: t for t in create_email_template_tools(client=client)}

    output = await tools["email_template_create_or_stage_draft"](
        name="Welcome Email",
        subject="Welcome {{contact.first_name}}!",
        preheader="Quick start guide",
        blocks=[
            {"type": "header", "props": {"brandName": "Valstorm"}},
            {"type": "text", "props": {"content": "Hi {{contact.first_name}}, glad you're here!"}},
        ],
        target_objects="contact",
    )

    # Verify DB payload wrote ONLY canonical columns (version & preheader inside `code`!)
    client.records_create.assert_awaited_once()
    api_name, created_rows = client.records_create.await_args.args
    assert api_name == "email_template"
    row = created_rows[0]
    assert set(row.keys()) == {"name", "subject", "body", "html_message", "text_message", "code"}
    assert row["code"]["version"] == 1
    assert row["code"]["preheader"] == "Quick start guide"
    assert "Hi {{contact.first_name}}" in row["text_message"]

    # Verify fenced preview card omits admin_edit_url for non-admins!
    card = _extract_preview_card(output)
    assert card["template_id"] == "emat_created_001"
    assert card["version"] == 1
    assert card["preview_uri"] == "app://template-preview/email/emat_created_001"
    assert card["is_admin"] is False
    assert card["admin_edit_url"] is None
    assert "admin.valstorm.com" not in output
    assert "must be an admin" in output.lower()


@pytest.mark.asyncio
async def test_admin_creates_v1_stages_draft_commits_to_v2_and_discards():
    client = _make_mock_client(
        base_url="https://api-dev.valstorm.com/v1",
        sql_rows=[{"id": "emat_live_001", "name": "Welcome Email", "subject": "Live Subject", "code": {"version": 1}}],
    )
    tools = {t.__name__: t for t in create_email_template_tools(client=client)}

    # 1. Inspect context discovers templates + schema fields
    ctx_out = json.loads(await tools["email_template_inspect_context"](object_names="contact"))
    assert len(ctx_out["existing_templates"]) == 1
    assert "first_name" in ctx_out["schema_fields"]["contact"]

    # 2. Admin creates v1 -> receives preview card WITH direct Admin deep link
    create_out = await tools["email_template_create_or_stage_draft"](
        name="Welcome Email",
        subject="Welcome {{contact.first_name}}!",
        blocks=[{"type": "heading", "props": {"level": "h1", "text": "Welcome!"}}],
    )
    card1 = _extract_preview_card(create_out)
    assert card1["is_admin"] is True
    assert card1["admin_edit_url"] == "https://admin-dev.valstorm.com/view/email_template/emat_created_001?org_id=org_test_1"

    # 3. Stage draft on existing template -> calls stage_email_template_draft
    stage_out = await tools["email_template_create_or_stage_draft"](
        template_id="emat_live_001",
        name="Welcome Email",
        subject="Draft v2 Subject",
        preheader="Updated snippet",
        blocks=[{"type": "hero", "props": {"title": "Updated Hero"}}],
    )
    client.stage_email_template_draft.assert_awaited_once()
    card_draft = _extract_preview_card(stage_out)
    assert card_draft["has_draft"] is True
    assert card_draft["is_draft"] is True
    assert card_draft["version"] == 1

    # 4. Commit draft -> v2
    commit_out = await tools["email_template_manage_draft"](template_id="emat_live_001", action="commit")
    client.commit_email_template_draft.assert_awaited_once_with("emat_live_001")
    card_v2 = _extract_preview_card(commit_out)
    assert card_v2["version"] == 2
    assert card_v2["has_draft"] is False

    # 5. Discard draft
    discard_out = await tools["email_template_manage_draft"](template_id="emat_live_001", action="discard")
    client.discard_email_template_draft.assert_awaited_once_with("emat_live_001")
    card_disc = _extract_preview_card(discard_out)
    assert card_disc["has_draft"] is False

    # 6. Dedicated preview tool returns fenced clickable card + Admin link
    preview_out = await tools["email_template_preview"](template_id="emat_live_001")
    client.preview_email_template.assert_awaited_once()
    card_prev = _extract_preview_card(preview_out)
    assert card_prev["template_id"] == "emat_live_001"
    assert card_prev["preview_uri"] == "app://template-preview/email/emat_live_001"
    assert card_prev["is_admin"] is True
    assert card_prev["admin_edit_url"] == "https://admin-dev.valstorm.com/view/email_template/emat_live_001?org_id=org_test_1"
