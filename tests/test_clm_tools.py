"""Tests for Valstorm Agent Runtime CLM & E-Signature tools."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tools.clm_tools import create_clm_tools, validate_clm_fields
from tools.valstorm_tools import create_valstorm_tools


class _MockResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class _MockClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []

    async def _request_with_retry(self, method: str, endpoint: str, **kwargs: Any) -> _MockResponse:
        self.calls.append((method, endpoint, kwargs.get("json")))
        if endpoint == "/v1/clm/inspect-pdf":
            return _MockResponse({"page_count": 1, "text_anchors": [{"text": "Signature:", "x": 10, "y": 72}]})
        if endpoint == "/v1/clm/templates":
            return _MockResponse({"id": "ctte_ai001", "name": kwargs["json"]["name"]})
        if endpoint == "/v1/clm/resolve-data":
            return _MockResponse({"merge_data": {"record": {"name": "Jane Doe"}}, "available_keys": ["record.name"]})
        if endpoint == "/v1/clm/envelopes":
            return _MockResponse(
                {
                    "status": "success",
                    "contract_id": "ctrc_ai001",
                    "version_id": "ctve_ai001",
                    "desktop_sign_uri": "app://clm/sign/ctve_ai001",
                }
            )
        return _MockResponse({"version_id": "ctve_ai001", "envelope_status": "Signed"})


def test_validate_clm_fields_catches_invalid_coordinates() -> None:
    assert validate_clm_fields(
        [{"id": "f1", "type": "signature", "page": 1, "x": 10, "y": 70, "width": 30, "height": 8}]
    ) == []
    errs = validate_clm_fields(
        [{"id": "", "type": "unknown", "page": 0, "x": -5, "y": 120, "width": 10, "height": 10}]
    )
    assert len(errs) >= 4


def test_valstorm_tools_registry_includes_clm_tools() -> None:
    client = _MockClient()
    tool_names = {t.__name__ for t in create_valstorm_tools(client=client)}  # type: ignore[arg-type]
    assert {
        "clm_inspect_pdf",
        "clm_upsert_template",
        "clm_resolve_merge_data",
        "clm_create_envelope",
        "clm_get_envelope_status",
    }.issubset(tool_names)


@pytest.mark.asyncio
async def test_clm_agent_tools_end_to_end_flow() -> None:
    client = _MockClient()
    tools = {t.__name__: t for t in create_clm_tools(client=client)}  # type: ignore[arg-type]

    inspected = json.loads(await tools["clm_inspect_pdf"](file_id="file_pdf123"))
    assert inspected["page_count"] == 1

    upserted = json.loads(
        await tools["clm_upsert_template"](
            name="Consent Form",
            file_id="file_pdf123",
            field_metadata_json=json.dumps(
                [
                    {
                        "id": "sig_1",
                        "name": "Patient Signature",
                        "type": "signature",
                        "page": 1,
                        "x": 12,
                        "y": 72,
                        "width": 35,
                        "height": 8,
                        "signerRole": "Signer 1",
                        "required": True,
                    }
                ]
            ),
            merge_sql_json=json.dumps([{"name": "patient", "sql": "SELECT name FROM contact WHERE id = :record_id"}]),
        )
    )
    assert upserted["status"] == "success"
    assert upserted["desktop_builder_uri"] == "app://clm/builder/ctte_ai001"

    env = json.loads(
        await tools["clm_create_envelope"](
            template_id="ctte_ai001",
            record_object="contact",
            record_id="con_1",
            signers_json=json.dumps([{"role": "Signer 1", "name": "Jane Doe", "email": "jane@example.com"}]),
        )
    )
    assert env["desktop_sign_uri"] == "app://clm/sign/ctve_ai001"
