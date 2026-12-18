"""SMS Template Builder Tools for Valstorm Agent Runtime (FI-771).

Provides deterministic, schema-validated tools used by `Valstorm UI Developer`
(and `sms_template_preview` directly on `Chief of Staff`) to:
1. Check authoritative `sms_template` object permissions & org-admin status.
2. Inspect org schemas (real `{{merge_fields}}`) and existing SMS templates.
3. Create Version 1 SMS templates (`text`, `link`, `opt_out` blocks) or stage safe drafts
   inside `sms_template.code["draft"]` (zero extra table columns), computing live GSM-7 vs.
   UCS-2 character & segment counts and opt-out checks.
4. Commit staged drafts (`v(N) -> v(N+1)`) or discard staged drafts cleanly.
5. Emit role-aware fenced ```valstorm-sms-preview``` blocks (hiding Admin links from non-admins).
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from typing import Any
from urllib.parse import quote

from core.tools import ToolRegistry, tool
from tools.email_template_tools import (
    _extract_schema_field_names,
    _resolve_org_id,
    extract_mustache_variables,
    validate_merge_fields,
)
from tools.valstorm_client import ValstormApiClient

ALLOWED_SMS_BLOCK_TYPES: tuple[str, ...] = ("text", "link", "opt_out")
_ALLOWED_SMS_BLOCK_SET: set[str] = set(ALLOWED_SMS_BLOCK_TYPES)

_GSM7_BASIC = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ "
    "!\"#¤%&'()*+,-./0123456789:;<=>?¡"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿"
    "abcdefghijklmnopqrstuvwxyzäöñüà"
)
_GSM7_EXTENDED = set("^{}\\[~]|€\f")
_OPT_OUT_RE = re.compile(r"\b(stop|unsubscribe|opt[\s-]?out|cancel|end|quit)\b", re.IGNORECASE)

_NON_ADMIN_NOTICE = (
    "Let me know if there are any changes you'd like me to make! "
    "You must be an admin to manually edit templates in the Admin App."
)


def analyze_sms_metrics(text: str | None) -> dict[str, Any]:
    """Computes GSM-7 vs. UCS-2 encoding, character/septet length, segment count, and opt-out detection."""
    raw = str(text or "")
    if not raw:
        return {
            "char_count": 0,
            "encoding": "GSM-7",
            "segment_count": 0,
            "chars_per_segment": 160,
            "remaining_in_segment": 160,
            "has_opt_out": False,
        }

    is_gsm7 = True
    septets = 0
    for ch in raw:
        if ch in _GSM7_BASIC:
            septets += 1
        elif ch in _GSM7_EXTENDED:
            septets += 2
        else:
            is_gsm7 = False
            break

    char_count = septets if is_gsm7 else len(raw)
    encoding = "GSM-7" if is_gsm7 else "UCS-2"
    single_limit = 160 if is_gsm7 else 70
    multi_limit = 153 if is_gsm7 else 67

    if char_count <= single_limit:
        segment_count = 1
        chars_per_segment = single_limit
        remaining = single_limit - char_count
    else:
        segment_count = math.ceil(char_count / multi_limit)
        chars_per_segment = multi_limit
        remaining = (segment_count * multi_limit) - char_count

    return {
        "char_count": char_count,
        "encoding": encoding,
        "segment_count": segment_count,
        "chars_per_segment": chars_per_segment,
        "remaining_in_segment": remaining,
        "has_opt_out": bool(_OPT_OUT_RE.search(raw)),
    }


def validate_sms_blocks(raw_blocks: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Validates and normalizes SMS Builder block JSON (`text`, `link`, `opt_out`)."""
    errors: list[str] = []
    blocks = raw_blocks
    if isinstance(blocks, str):
        try:
            blocks = json.loads(blocks)
        except Exception as exc:
            return [], [f"blocks: must be valid JSON ({exc})"]

    if not isinstance(blocks, list):
        return [], ["blocks: expected a list of block objects."]

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(blocks):
        loc = f"blocks[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{loc}: each block must be a JSON object.")
            continue

        b_type = str(item.get("type") or "").strip().lower()
        if b_type not in _ALLOWED_SMS_BLOCK_SET:
            errors.append(
                f"{loc}: unsupported SMS block type '{b_type}'. "
                f"Allowed types: {', '.join(ALLOWED_SMS_BLOCK_TYPES)}."
            )
            continue

        b_id = str(item.get("id") or "").strip()
        if not b_id or b_id in seen_ids:
            b_id = f"sms_blk_{b_type}_{uuid.uuid4().hex[:8]}"
        seen_ids.add(b_id)

        props = item.get("props")
        if props is None:
            props = {}
        if not isinstance(props, dict):
            errors.append(f"{loc}.props: must be a JSON object.")
            continue

        clean_props = dict(props)
        if b_type in ("text", "opt_out"):
            txt = str(clean_props.get("content") or clean_props.get("text") or "").strip()
            if not txt:
                errors.append(f"{loc}.props.content: must be a non-empty string.")
                continue
            clean_props["content"] = txt
        elif b_type == "link":
            url = str(clean_props.get("url") or "").strip()
            if not url:
                errors.append(f"{loc}.props.url: must be a non-empty URL string.")
                continue
            clean_props["url"] = url
            if clean_props.get("label"):
                clean_props["label"] = str(clean_props["label"]).strip()

        default_names = {"text": "Text", "link": "Link", "opt_out": "Opt-Out Footer"}
        normalized.append(
            {
                "id": b_id,
                "type": b_type,
                "name": str(item.get("name") or default_names[b_type]),
                "props": clean_props,
            }
        )

    return normalized, errors


def compile_sms_blocks_to_text(blocks: list[dict[str, Any]]) -> str:
    """Compiles structured SMS Builder blocks into plain SMS body text."""
    parts: list[str] = []
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        b_type = str(block.get("type") or "").strip().lower()
        props = block.get("props") if isinstance(block.get("props"), dict) else {}
        if b_type in ("text", "opt_out"):
            txt = str(props.get("content") or props.get("text") or "").strip()
            if txt:
                parts.append(txt)
        elif b_type == "link":
            label = str(props.get("label") or "").strip()
            url = str(props.get("url") or "").strip()
            if label and url:
                parts.append(f"{label}: {url}")
            elif url:
                parts.append(url)
    return "\n".join(parts)


def resolve_admin_sms_builder_url(
    template_id: str,
    org_id: str | None = None,
    api_base_url: str | None = None,
) -> str:
    """Resolves the environment-aware Admin App SMS Builder deep link for a template ID."""
    override = (os.environ.get("VALSTORM_ADMIN_URL") or "").strip().rstrip("/")
    if override:
        admin_base = override
    else:
        api = (api_base_url or os.environ.get("VALSTORM_API_URL") or "").strip().lower()
        if any(tok in api for tok in ("localhost", "127.0.0.1", "host.docker.internal", "open-api")):
            admin_base = "http://localhost:5190"
        elif "api-dev.valstorm.com" in api or "dev.valstorm.com" in api:
            admin_base = "https://admin-dev.valstorm.com"
        else:
            admin_base = "https://admin.valstorm.com"

    clean_id = quote(str(template_id).strip(), safe="")
    url = f"{admin_base}/view/sms_template/{clean_id}"
    if org_id and str(org_id).strip():
        url = f"{url}?org_id={quote(str(org_id).strip(), safe='')}"
    return url


def build_sms_preview_card_block(
    *,
    template_id: str,
    name: str,
    body: str,
    version: int = 1,
    has_draft: bool = False,
    is_draft: bool = False,
    is_admin: bool = False,
    admin_edit_url: str | None = None,
    block_count: int | None = None,
) -> str:
    """Builds the fenced ```valstorm-sms-preview``` JSON block rendered by Valstorm Desktop/Web."""
    metrics = analyze_sms_metrics(body)
    payload = {
        "template_id": template_id,
        "name": name,
        "body": body,
        "version": int(version or 1),
        "has_draft": bool(has_draft),
        "is_draft": bool(is_draft),
        "char_count": metrics["char_count"],
        "segment_count": metrics["segment_count"],
        "encoding": metrics["encoding"],
        "has_opt_out": metrics["has_opt_out"],
        "preview_uri": f"app://template-preview/sms/{template_id}",
        "is_admin": bool(is_admin),
        "admin_edit_url": admin_edit_url if is_admin else None,
        **({"block_count": int(block_count)} if block_count is not None else {}),
    }
    return f"```valstorm-sms-preview\n{json.dumps(payload, indent=2)}\n```"


def create_sms_template_tools(client: ValstormApiClient | None = None) -> list[Any]:
    """Creates SMS Template Builder tools bound to a specific ValstormApiClient instance."""
    api_client = client or ValstormApiClient()

    @tool
    async def sms_template_check_access() -> str:
        """Checks whether the current user has permission to view/create/update `sms_template` records and whether they are an org admin.

        ALWAYS call this FIRST before asking clarifying questions or building an SMS template.
        If the user lacks `sms_template` permissions, immediately inform them politely and stop.
        """
        access = await api_client.get_object_access("sms_template")
        can_read = bool(access.get("can_read"))
        can_create = bool(access.get("can_create"))
        can_update = bool(access.get("can_update"))
        is_admin = bool(access.get("is_admin"))
        allowed = can_read or can_create or can_update

        if not allowed:
            guidance = (
                "ACCESS DENIED: This user does not have permission to view or create SMS templates. "
                "Politely inform them that they lack SMS Template permissions and ask their administrator for access."
            )
        elif not can_create and not can_update:
            guidance = (
                "READ-ONLY: This user can view existing SMS templates but does not have permission "
                "to create or edit them. Inform them politely if they asked to create/update a template."
            )
        elif is_admin:
            guidance = (
                "FULL ACCESS (ADMIN): User can create/update SMS templates AND edit them manually in the Admin App. "
                "Include BOTH the clickable phone-bubble preview card AND the direct Admin SMS Builder link underneath."
            )
        else:
            guidance = (
                "NON-ADMIN WITH TEMPLATE PERMISSIONS: User can create/update SMS templates through AI, "
                "but is NOT an Admin. Include ONLY the clickable phone-bubble preview card (NO Admin link) and say: "
                f'"{_NON_ADMIN_NOTICE}"'
            )

        return json.dumps({**access, "allowed": allowed, "guidance": guidance}, indent=2)

    @tool
    async def sms_template_inspect_context(
        object_names: str | None = None,
        limit_templates: int = 10,
    ) -> str:
        """Silently discovers existing SMS templates and real CRM schema fields for accurate `{{merge_fields}}`.

        Args:
            object_names: Optional comma-separated schema API names to inspect (e.g. 'contact,lead,deal'). Defaults to 'contact,lead,account,deal'.
            limit_templates: Maximum existing SMS templates to list for style/naming awareness (default: 10).
        """
        access = await api_client.get_object_access("sms_template")
        if not access.get("can_read"):
            return json.dumps(
                {
                    "error": "Permission denied: user cannot read sms_template records.",
                    "can_read": False,
                }
            )

        safe_limit = max(1, min(25, int(limit_templates or 10)))
        existing_templates: list[dict[str, Any]] = []
        try:
            rows = await api_client.sql_query(
                f"SELECT id, name, body, code FROM sms_template LIMIT {safe_limit}",
                limit=safe_limit,
            )
            if isinstance(rows, dict):
                rows = rows.get("data") or rows.get("records") or []
            for r in rows or []:
                if not isinstance(r, dict):
                    continue
                raw_code = r.get("code")
                if isinstance(raw_code, str):
                    try:
                        raw_code = json.loads(raw_code)
                    except Exception:
                        raw_code = {}
                ver = raw_code.get("version", 1) if isinstance(raw_code, dict) else 1
                has_draft = bool(isinstance(raw_code, dict) and raw_code.get("draft"))
                existing_templates.append(
                    {
                        "id": r.get("id"),
                        "name": r.get("name"),
                        "body_preview": str(r.get("body") or "")[:120],
                        "version": ver,
                        "has_draft": has_draft,
                    }
                )
        except Exception:
            existing_templates = []

        target_list = [
            s.strip().lower()
            for s in (object_names or "contact,lead,account,deal").split(",")
            if s.strip()
        ]
        schema_fields: dict[str, list[str]] = {}
        for obj_name in target_list[:6]:
            try:
                schema_obj = await api_client.schema_inspect(api_name=obj_name)
                names = sorted(_extract_schema_field_names(schema_obj))
                if names:
                    schema_fields[obj_name] = names[:40]
            except Exception:
                continue

        return json.dumps(
            {
                "existing_templates": existing_templates,
                "schema_fields": schema_fields,
                "allowed_block_types": list(ALLOWED_SMS_BLOCK_TYPES),
            },
            indent=2,
        )

    @tool
    async def sms_template_preview(
        template_id: str,
        use_draft: bool = False,
    ) -> str:
        """Returns the clickable read-only phone-bubble preview card (```valstorm-sms-preview```) and role-aware Admin link for an existing SMS template.

        ALWAYS call this tool whenever a user asks to preview, view, look at, or inspect an SMS template!

        Args:
            template_id: The `smte_...` (or legacy `temp_...`) SMS template record ID.
            use_draft: Set True to preview the staged draft instead of the live version (if a draft exists).
        """
        clean_id = (template_id or "").strip()
        if not clean_id:
            return "Validation error: 'template_id' is required."

        access = await api_client.get_object_access("sms_template")
        if not access.get("can_read"):
            return (
                "Permission denied: You do not have permission to view SMS templates "
                "in this organization. Please ask your organization administrator for SMS Template access."
            )

        is_admin = bool(access.get("is_admin"))
        org_id = _resolve_org_id(access)
        api_base = getattr(api_client, "base_url", None)

        preview_res = await api_client.preview_sms_template(
            {
                "template_id": clean_id,
                "preserve_unresolved": True,
                "use_draft": bool(use_draft),
            }
        )

        tmpl_name = str((preview_res or {}).get("name") or "SMS Template")
        block_count: int | None = None
        try:
            safe_id = clean_id.replace("'", "")
            rows = await api_client.sql_query(
                f"SELECT id, name, code FROM sms_template WHERE id = '{safe_id}' LIMIT 1",
                limit=1,
            )
            if isinstance(rows, dict):
                rows = rows.get("data") or rows.get("records") or []
            if rows and isinstance(rows[0], dict):
                if rows[0].get("name"):
                    tmpl_name = str(rows[0]["name"])
                raw_code = rows[0].get("code")
                if isinstance(raw_code, str):
                    try:
                        raw_code = json.loads(raw_code)
                    except Exception:
                        raw_code = None
                if isinstance(raw_code, dict) and isinstance(raw_code.get("blocks"), list):
                    block_count = len(raw_code["blocks"])
                elif isinstance(raw_code, list):
                    block_count = len(raw_code)
        except Exception:
            pass

        body = str((preview_res or {}).get("body") or "")
        saved_version = int((preview_res or {}).get("version") or 1)
        has_draft = bool((preview_res or {}).get("has_draft"))
        previewing_draft = bool((preview_res or {}).get("previewing_draft"))
        metrics = analyze_sms_metrics(body)

        admin_url = resolve_admin_sms_builder_url(clean_id, org_id, api_base) if is_admin else None
        card_block = build_sms_preview_card_block(
            template_id=clean_id,
            name=tmpl_name,
            body=body,
            version=saved_version,
            has_draft=has_draft,
            is_draft=previewing_draft,
            is_admin=is_admin,
            admin_edit_url=admin_url,
            block_count=block_count,
        )
        summary = {
            "status": "preview_ready",
            "template_id": clean_id,
            "name": tmpl_name,
            "body": body,
            "version": saved_version,
            "has_draft": has_draft,
            "previewing_draft": previewing_draft,
            **metrics,
            "is_admin": is_admin,
            "preview_uri": f"app://template-preview/sms/{clean_id}",
            "admin_edit_url": admin_url,
            "next_step_guidance": (
                "Include the fenced ```valstorm-sms-preview``` block VERBATIM so the user gets the clickable phone-bubble preview card that opens in a new tab. "
                + (
                    f"Right underneath the card, include the direct Admin SMS Builder link ({admin_url}) and ask if they want any changes."
                    if is_admin and admin_url
                    else f"Do NOT include any Admin link. Tell the user: {_NON_ADMIN_NOTICE}"
                )
            ),
        }
        return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

    @tool
    async def sms_template_create_or_stage_draft(
        name: str,
        blocks: str | list[dict[str, Any]],
        template_id: str | None = None,
        target_objects: str | None = None,
    ) -> str:
        """Creates a Version 1 `sms_template` (when `template_id` is omitted) OR stages a safe Draft inside `code["draft"]` on an existing SMS template.

        Validates all blocks (`text`, `link`, `opt_out`), checks `{{object.field}}` merge fields against
        real org schemas, compiles SMS text + GSM-7/UCS-2 segment metrics, enforces permissions, writes
        ONLY canonical `sms_template` columns (zero extra columns), and returns the fenced
        ```valstorm-sms-preview``` card block to embed verbatim.

        Args:
            name: Clear template name (e.g. 'Appointment Reminder SMS').
            blocks: List of SMS Builder block dicts (or JSON string) using supported types: text, link, opt_out.
            template_id: Optional existing `smte_...` ID. Omit to create Version 1; provide to stage a safe draft without overwriting live sends.
            target_objects: Optional comma-separated schema names (e.g. 'contact,deal') to validate merge fields against.
        """
        is_update = bool(template_id and str(template_id).strip())
        access = await api_client.get_object_access("sms_template")
        required_op = "can_update" if is_update else "can_create"
        if not access.get(required_op):
            verb = "update" if is_update else "create"
            return (
                f"Permission denied: You do not have permission to {verb} SMS templates "
                f"in this organization. Please ask your organization administrator for SMS Template access."
            )

        clean_name = (name or "").strip()
        if not clean_name:
            return "Validation error: 'name' is required."

        normalized_blocks, block_errors = validate_sms_blocks(blocks)
        if block_errors:
            return "Block validation failed:\n- " + "\n- ".join(block_errors)
        if not normalized_blocks:
            return "Validation error: 'blocks' must contain at least one SMS block."

        compiled_body = compile_sms_blocks_to_text(normalized_blocks)
        metrics = analyze_sms_metrics(compiled_body)

        # Validate merge fields against real org schemas
        warnings: list[str] = []
        tokens = extract_mustache_variables([compiled_body])
        obj_names_to_check: set[str] = {
            s.strip().lower() for s in (target_objects or "").split(",") if s.strip()
        }
        for tok in tokens:
            if "." in tok:
                obj_names_to_check.add(tok.split(".", 1)[0].strip().lower())
        if obj_names_to_check:
            schema_map: dict[str, set[str]] = {}
            for obj_name in sorted(obj_names_to_check)[:5]:
                try:
                    s_obj = await api_client.schema_inspect(api_name=obj_name)
                    fields = _extract_schema_field_names(s_obj)
                    if fields:
                        schema_map[obj_name] = fields
                except Exception:
                    continue
            if schema_map:
                warnings = validate_merge_fields(tokens, schema_map)

        if metrics["encoding"] == "UCS-2":
            warnings.append(
                f"Message uses Unicode (UCS-2) characters (e.g. emoji/smart quotes), reducing segment limit to {metrics['chars_per_segment']} chars ({metrics['segment_count']} segments)."
            )
        elif metrics["segment_count"] > 1:
            warnings.append(
                f"Message is {metrics['char_count']} chars ({metrics['segment_count']} SMS segments)."
            )

        is_admin = bool(access.get("is_admin"))
        org_id = _resolve_org_id(access)
        api_base = getattr(api_client, "base_url", None)

        if is_update:
            clean_tid = str(template_id).strip()
            staged = await api_client.stage_sms_template_draft(
                clean_tid,
                {
                    "body": compiled_body,
                    "code": {"blocks": normalized_blocks},
                },
            )
            saved_id = str((staged or {}).get("id") or clean_tid)
            saved_version = int((staged or {}).get("version") or 1)
            admin_url = (
                resolve_admin_sms_builder_url(saved_id, org_id, api_base) if is_admin else None
            )
            card_block = build_sms_preview_card_block(
                template_id=saved_id,
                name=(staged or {}).get("name") or clean_name,
                body=compiled_body,
                version=saved_version,
                has_draft=True,
                is_draft=True,
                is_admin=is_admin,
                admin_edit_url=admin_url,
                block_count=len(normalized_blocks),
            )
            summary = {
                "status": "draft_staged",
                "template_id": saved_id,
                "name": (staged or {}).get("name") or clean_name,
                "body": compiled_body,
                "version": saved_version,
                "next_version": saved_version + 1,
                "has_draft": True,
                **metrics,
                "is_admin": is_admin,
                "preview_uri": f"app://template-preview/sms/{saved_id}",
                "admin_edit_url": admin_url,
                "warnings": warnings,
                "next_step_guidance": (
                    f"Show the ```valstorm-sms-preview``` card verbatim. Live v{saved_version} is untouched. "
                    f"Ask whether the user wants to save this draft as v{saved_version + 1}, tweak anything, or discard the draft."
                    + (
                        f" Include the direct Admin SMS Builder link: {admin_url}"
                        if is_admin and admin_url
                        else f" Do NOT include any Admin URL. Tell the user: {_NON_ADMIN_NOTICE}"
                    )
                ),
            }
            return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

        # Create Version 1 — ZERO extra table columns; version lives inside `code`!
        record_payload = {
            "name": clean_name,
            "body": compiled_body,
            "code": {
                "blocks": normalized_blocks,
                "version": 1,
            },
        }
        created_res = await api_client.records_create("sms_template", [record_payload])
        created_rec = (
            created_res[0]
            if isinstance(created_res, list) and created_res
            else (
                created_res.get("data", [{}])[0]
                if isinstance(created_res, dict)
                and isinstance(created_res.get("data"), list)
                and created_res["data"]
                else (created_res if isinstance(created_res, dict) else {})
            )
        )
        saved_id = str(created_rec.get("id") or "")
        admin_url = (
            resolve_admin_sms_builder_url(saved_id, org_id, api_base)
            if (is_admin and saved_id)
            else None
        )
        card_block = build_sms_preview_card_block(
            template_id=saved_id,
            name=clean_name,
            body=compiled_body,
            version=1,
            has_draft=False,
            is_draft=False,
            is_admin=is_admin,
            admin_edit_url=admin_url,
            block_count=len(normalized_blocks),
        )
        summary = {
            "status": "created_v1",
            "template_id": saved_id,
            "name": clean_name,
            "body": compiled_body,
            "version": 1,
            "has_draft": False,
            **metrics,
            "is_admin": is_admin,
            "preview_uri": f"app://template-preview/sms/{saved_id}",
            "admin_edit_url": admin_url,
            "warnings": warnings,
            "next_step_guidance": (
                "Include the fenced ```valstorm-sms-preview``` block verbatim so the user can click to preview Version 1 in a new tab. "
                + (
                    f"Underneath the preview, provide the direct Admin SMS Builder link ({admin_url}), "
                    "ask if they'd like you to update anything, and note they can tweak any block manually in the Admin App."
                    if is_admin and admin_url
                    else f"Do NOT include any Admin link. Tell the user: {_NON_ADMIN_NOTICE}"
                )
            ),
        }
        return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

    @tool
    async def sms_template_manage_draft(
        template_id: str,
        action: str,
    ) -> str:
        """Commits (`action='commit'`) a staged SMS template draft as the next live version (`v(N+1)`) or discards (`action='discard'`) it.

        Args:
            template_id: The `smte_...` template record ID.
            action: Either 'commit' (save draft as next live version) or 'discard' (drop draft and keep live version).
        """
        clean_id = (template_id or "").strip()
        clean_action = (action or "").strip().lower()
        if not clean_id:
            return "Validation error: 'template_id' is required."
        if clean_action not in ("commit", "discard"):
            return "Validation error: 'action' must be either 'commit' or 'discard'."

        access = await api_client.get_object_access("sms_template")
        if not access.get("can_update"):
            return (
                "Permission denied: You do not have permission to update SMS templates "
                "in this organization."
            )

        is_admin = bool(access.get("is_admin"))
        org_id = _resolve_org_id(access)
        api_base = getattr(api_client, "base_url", None)

        if clean_action == "commit":
            res = await api_client.commit_sms_template_draft(clean_id)
            status_label = "draft_committed"
        else:
            res = await api_client.discard_sms_template_draft(clean_id)
            status_label = "draft_discarded"

        saved_version = int((res or {}).get("version") or 1)
        body = str((res or {}).get("body") or "")
        admin_url = resolve_admin_sms_builder_url(clean_id, org_id, api_base) if is_admin else None
        card_block = build_sms_preview_card_block(
            template_id=clean_id,
            name=(res or {}).get("name") or "SMS Template",
            body=body,
            version=saved_version,
            has_draft=False,
            is_draft=False,
            is_admin=is_admin,
            admin_edit_url=admin_url,
        )
        summary = {
            "status": status_label,
            "template_id": clean_id,
            "body": body,
            "version": saved_version,
            "has_draft": False,
            **analyze_sms_metrics(body),
            "is_admin": is_admin,
            "preview_uri": f"app://template-preview/sms/{clean_id}",
            "admin_edit_url": admin_url,
            "non_admin_notice": None if is_admin else _NON_ADMIN_NOTICE,
        }
        return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

    return [
        sms_template_check_access,
        sms_template_inspect_context,
        sms_template_preview,
        sms_template_create_or_stage_draft,
        sms_template_manage_draft,
    ]


def register_sms_template_tools(
    registry: ToolRegistry,
    client: ValstormApiClient | None = None,
) -> ToolRegistry:
    """Registers the SMS Template Builder tools into a ToolRegistry."""
    for t in create_sms_template_tools(client=client):
        registry.register(t)
    return registry
