"""CLM & E-Signature Builder Tools for Valstorm Agent Runtime.

Enables the Valstorm AI Assistant to conversationally:
  1. Inspect a VFS PDF (`clm_inspect_pdf`) to discover page dimensions, AcroForm widgets,
     and text anchor coordinates (0-100% normalized x/y).
  2. Create or update an object-agnostic `contract_template` (`clm_upsert_template`) with
     placed fields, declarative read-only SQL merge queries (`merge_sql`), and/or Python Functions.
  3. Test-resolve merge data against any record (`clm_resolve_merge_data`).
  4. Generate a merged contract envelope (`clm_create_envelope`) ready for immediate desktop
     signing (`app://clm/sign/{version_id}`) or tokenized signing link delivery.
  5. Inspect signing status, SHA-256 verification hashes, and audit trail (`clm_get_envelope_status`).
"""

from __future__ import annotations

import json
from typing import Any

from core.tools import ToolRegistry, tool
from tools.valstorm_client import ValstormApiClient

VALID_FIELD_TYPES = {"text", "signature", "initials", "date", "checkbox", "table"}


def validate_clm_fields(fields: list[dict[str, Any]]) -> list[str]:
    """Validate CLM field placement coordinates and required properties."""
    errors: list[str] = []
    if not isinstance(fields, list):
        return ["field_metadata must be a list of field objects"]

    seen_ids: set[str] = set()
    for idx, field in enumerate(fields):
        if not isinstance(field, dict):
            errors.append(f"Field #{idx} must be an object")
            continue
        fid = str(field.get("id") or "").strip()
        if not fid:
            errors.append(f"Field #{idx} is missing required 'id'")
        elif fid in seen_ids:
            errors.append(f"Duplicate field id '{fid}'")
        else:
            seen_ids.add(fid)

        ftype = str(field.get("type") or "text").lower()
        if ftype not in VALID_FIELD_TYPES:
            errors.append(f"Field '{fid or idx}' has unsupported type '{ftype}'")

        page = field.get("page", 1)
        if not isinstance(page, int) or page < 1:
            errors.append(f"Field '{fid or idx}' page must be an integer >= 1")

        for coord in ("x", "y", "width", "height"):
            val = field.get(coord)
            if not isinstance(val, (int, float)):
                errors.append(f"Field '{fid or idx}' missing numeric '{coord}'")
            elif val < 0 or val > 100:
                errors.append(f"Field '{fid or idx}' '{coord}' ({val}) must be within 0..100")
    return errors


def create_clm_tools(client: ValstormApiClient | None = None) -> list[Any]:
    """Create CLM & E-Signature tools bound to a ValstormApiClient instance."""
    api_client = client or ValstormApiClient()

    @tool
    async def clm_inspect_pdf(file_id: str) -> str:
        """Inspect a PDF in Valstorm VFS to discover page sizes, AcroForm widgets, and text line coordinates (0-100%).

        Call this before placing fields on a PDF so coordinates align cleanly with signature lines and labels.
        """
        resp = await api_client._request_with_retry(
            "POST",
            "/v1/clm/inspect-pdf",
            json={"file_id": file_id},
        )
        return json.dumps(resp.json(), indent=2)

    @tool
    async def clm_upsert_template(
        name: str,
        file_id: str,
        field_metadata_json: str = "[]",
        signers_json: str = '["Sender", "Signer 1"]',
        merge_sql_json: str = "[]",
        function_id: str | None = None,
        post_sign_function_id: str | None = None,
        target_vault_id: str | None = None,
        category: str | None = None,
        template_id: str | None = None,
    ) -> str:
        """Create or update an object-agnostic CLM Contract Template with placed fields and SQL/Function merge sources.

        Args:
            name: Display name for the template.
            file_id: VFS file ID (`file_...`) of the source PDF.
            field_metadata_json: JSON list of placed fields (`{id, name, type, page, x, y, width, height, signerRole, mapping, required}`).
            signers_json: JSON list of signer role names (e.g. `["Sender", "Signer 1", "Provider"]`).
            merge_sql_json: Optional JSON list of read-only SQL merge sources (`[{name, sql, mode}]`).
            function_id: Optional Valstorm Python Function ID to compute merge fields.
            post_sign_function_id: Optional Valstorm Python Function ID executed after all signers finish.
            target_vault_id: Optional private VFS vault ID where signed PDFs are stored.
            category: Optional template category.
            template_id: Optional existing `ctte_...` ID to update in place.
        """
        try:
            fields = json.loads(field_metadata_json) if field_metadata_json else []
            signers = json.loads(signers_json) if signers_json else ["Sender", "Signer 1"]
            merge_sql = json.loads(merge_sql_json) if merge_sql_json else []
        except json.JSONDecodeError as err:
            return json.dumps({"status": "error", "error": f"Invalid JSON argument: {err}"})

        validation_errors = validate_clm_fields(fields)
        if validation_errors:
            return json.dumps({"status": "error", "validation_errors": validation_errors}, indent=2)

        payload: dict[str, Any] = {
            "name": name,
            "file_id": file_id,
            "signers": signers,
            "field_metadata": fields,
            "merge_sql": merge_sql,
        }
        if template_id:
            payload["template_id"] = template_id
        if function_id:
            payload["function_id"] = function_id
        if post_sign_function_id:
            payload["post_sign_function_id"] = post_sign_function_id
        if target_vault_id:
            payload["target_vault_id"] = target_vault_id
        if category:
            payload["category"] = category

        resp = await api_client._request_with_retry("POST", "/v1/clm/templates", json=payload)
        data = resp.json()
        tid = data.get("id", "")
        return json.dumps(
            {
                "status": "success",
                "template": data,
                "desktop_builder_uri": f"app://clm/builder/{tid}" if tid else None,
            },
            indent=2,
        )

    @tool
    async def clm_resolve_merge_data(
        template_id: str,
        record_object: str | None = None,
        record_id: str | None = None,
        extra_data_json: str = "{}",
    ) -> str:
        """Test-resolve object-agnostic merge fields (record + SQL + Python Function) for a template against any record."""
        try:
            extra_data = json.loads(extra_data_json) if extra_data_json else {}
        except json.JSONDecodeError as err:
            return json.dumps({"status": "error", "error": f"Invalid extra_data_json: {err}"})

        resp = await api_client._request_with_retry(
            "POST",
            "/v1/clm/resolve-data",
            json={
                "template_id": template_id,
                "record_object": record_object,
                "record_id": record_id,
                "extra_data": extra_data,
            },
        )
        return json.dumps(resp.json(), indent=2)

    @tool
    async def clm_create_envelope(
        template_id: str,
        record_object: str | None = None,
        record_id: str | None = None,
        signers_json: str = "[]",
        contract_name: str | None = None,
        signing_mode: str = "in_person",
        send_invites: bool = False,
        extra_data_json: str = "{}",
    ) -> str:
        """Generate a merged contract envelope ready for immediate desktop signing (`app://clm/sign/{version_id}`) or email link dispatch.

        IMPORTANT: Before setting `send_invites=True` to email an external recipient, confirm with the user.
        """
        try:
            signers = json.loads(signers_json) if signers_json else []
            extra_data = json.loads(extra_data_json) if extra_data_json else {}
        except json.JSONDecodeError as err:
            return json.dumps({"status": "error", "error": f"Invalid JSON argument: {err}"})

        resp = await api_client._request_with_retry(
            "POST",
            "/v1/clm/envelopes",
            json={
                "template_id": template_id,
                "record_object": record_object,
                "record_id": record_id,
                "signers": signers,
                "contract_name": contract_name,
                "signing_mode": signing_mode,
                "send_invites": send_invites,
                "extra_data": extra_data,
            },
        )
        return json.dumps(resp.json(), indent=2)

    @tool
    async def clm_get_envelope_status(version_id: str) -> str:
        """Inspect signing progress, SHA-256 verification hashes, and audit trail for a contract version (`ctve_...`)."""
        resp = await api_client._request_with_retry("GET", f"/v1/clm/envelopes/{version_id}/session")
        return json.dumps(resp.json(), indent=2)

    return [
        clm_inspect_pdf,
        clm_upsert_template,
        clm_resolve_merge_data,
        clm_create_envelope,
        clm_get_envelope_status,
    ]


def register_clm_tools(
    registry: ToolRegistry,
    client: ValstormApiClient | None = None,
) -> ToolRegistry:
    """Register all CLM & E-Signature tools into a ToolRegistry."""
    for t in create_clm_tools(client=client):
        registry.register(t)
    return registry
