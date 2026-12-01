"""FI-623 TDD test suite for Declarative HIPAA Tool Classification & `hipaa_mode` Tool Gating in Agent Runtime."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.hipaa_policy import (
    HipaaToolBlockedError,
    assert_text_free_of_phi,
    assert_tool_allowed,
    assert_url_free_of_phi,
    classify_tool_hipaa,
    detect_phi_in_arguments,
    detect_phi_in_text,
    detect_phi_in_url,
    normalize_hipaa_tier,
)
from core.tools import ToolRegistry, tool
from tools.remote_plugins import (
    clear_remote_plugin_tools_cache,
    discover_and_register_remote_plugin_tools_async,
)
from tools.valstorm_client import (
    get_current_tenant_context,
    set_current_valstorm_auth,
)
from tools.web_tools import WebScraperClient, register_web_tools


# ---------------------------------------------------------------------------
# 1. Declarative @tool Metadata & Clean LLM JSON Schema
# ---------------------------------------------------------------------------


def test_tool_decorator_attaches_hipaa_metadata_without_polluting_llm_schema():
    @tool(hipaa_tier="tier_3", hipaa_provider="sendgrid", plugin="sendgrid")
    def sendgrid_blast(subject: str) -> str:
        """Send an email."""
        return subject

    @tool(hipaa_tier="tier_2", hipaa_provider="telnyx", plugin="telnyx")
    def telnyx_text(msg: str) -> str:
        """Send an SMS."""
        return msg

    assert getattr(sendgrid_blast, "_hipaa_tier") == "blocked"
    assert getattr(sendgrid_blast, "_hipaa_provider") == "sendgrid"
    assert getattr(sendgrid_blast, "_tool_plugin") == "sendgrid"
    assert getattr(telnyx_text, "_hipaa_tier") == "baa_attested"

    # LLM JSON schema must stay strictly standard (name, description, parameters)
    schema = getattr(sendgrid_blast, "_tool_schema")
    assert set(schema.keys()) == {"name", "description", "parameters"}
    assert normalize_hipaa_tier("tier_1") == "auto"


# ---------------------------------------------------------------------------
# 2. ToolRegistry.filter_for_hipaa Schema Gating
# ---------------------------------------------------------------------------


def _build_mixed_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @tool
    def valstorm_sql_query(query: str) -> str:
        """SQL query."""
        return query

    @tool(hipaa_tier="blocked", hipaa_provider="sendgrid", plugin="sendgrid")
    def sendgrid_send_email(to: str) -> str:
        """SendGrid email."""
        return to

    @tool(plugin="quickbooks")
    def quickbooks_list_customers() -> str:
        """QBO customers."""
        return "[]"

    @tool(plugin="meta")
    def meta_list_campaigns() -> str:
        """Meta ads."""
        return "[]"

    @tool(plugin="github")
    def github_list_repositories() -> str:
        """GitHub repos."""
        return "[]"

    @tool(plugin="telnyx")
    def telnyx_send_sms(to: str) -> str:
        """Telnyx SMS."""
        return to

    @tool(plugin="twilio")
    def twilio_send_sms(to: str) -> str:
        """Twilio SMS."""
        return to

    @tool(plugin="slack")
    def slack_post_message(channel: str) -> str:
        """Slack message."""
        return channel

    for fn in (
        valstorm_sql_query,
        sendgrid_send_email,
        quickbooks_list_customers,
        meta_list_campaigns,
        github_list_repositories,
        telnyx_send_sms,
        twilio_send_sms,
        slack_post_message,
    ):
        reg.register(fn)

    register_web_tools(reg)
    return reg


def test_registry_filter_for_hipaa_excludes_tier3_web_search_and_unattested_tier2():
    full = _build_mixed_registry()

    # Non-HIPAA mode preserves all tools
    std = full.filter_for_hipaa(hipaa_mode=False)
    std_names = {s["name"] for s in std.get_schemas()}
    assert "web_search" in std_names
    assert "web_scrape" in std_names
    assert "sendgrid_send_email" in std_names
    assert "quickbooks_list_customers" in std_names
    assert "telnyx_send_sms" in std_names

    # HIPAA mode with no Tier 2 attestations keeps auto + non_phi_only tools,
    # excludes explicitly blocked tools and unattested Tier 2 PHI providers
    hipaa_strict = full.filter_for_hipaa(hipaa_mode=True, hipaa_config={})
    strict_names = {s["name"] for s in hipaa_strict.get_schemas()}
    assert "valstorm_sql_query" in strict_names
    assert "web_scrape" in strict_names
    assert "web_crawl_domain" in strict_names
    assert "web_search" in strict_names
    assert "quickbooks_list_customers" in strict_names
    assert "meta_list_campaigns" in strict_names
    assert "github_list_repositories" in strict_names
    assert "sendgrid_send_email" not in strict_names  # explicitly decorated hipaa_tier="blocked" in fixture
    assert "telnyx_send_sms" not in strict_names
    assert "twilio_send_sms" not in strict_names
    assert "slack_post_message" not in strict_names

    # HIPAA mode with Telnyx & Slack attested dynamically enables only those Tier 2 plugins
    hipaa_attested = full.filter_for_hipaa(
        hipaa_mode=True,
        hipaa_config={"baa_approved_providers": ["telnyx", "slack"]},
    )
    attested_names = {s["name"] for s in hipaa_attested.get_schemas()}
    assert "telnyx_send_sms" in attested_names
    assert "slack_post_message" in attested_names
    assert "twilio_send_sms" not in attested_names
    assert "sendgrid_send_email" not in attested_names
    assert "web_search" in attested_names
    assert "web_scrape" in attested_names


# ---------------------------------------------------------------------------
# 3. Fail-Closed Runtime Execution & `web_scrape` PHI URL Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_registry_execute_fail_closed_and_web_scrape_phi_guard(monkeypatch):
    called_search = False
    called_scrape_urls: list[str] = []

    async def _fake_search(self, query, limit=5, auto_scrape_top=0, tenant_id=None):
        nonlocal called_search
        called_search = True
        return {"hits": [{"title": "X", "url": "https://x.test", "snippet": "Y"}]}

    async def _fake_scrape(self, url, force_refresh=False, include_html=False, tenant_id=None):
        called_scrape_urls.append(url)
        return {"title": "Public Page", "markdown": "Hello world", "cached": False, "tier_used": "fast_http"}

    monkeypatch.setattr(WebScraperClient, "search", _fake_search)
    monkeypatch.setattr(WebScraperClient, "scrape", _fake_scrape)

    reg = ToolRegistry()
    register_web_tools(reg)

    # Activate HIPAA mode on TenantRuntimeContext
    set_current_valstorm_auth(
        "tok_test",
        "https://api.valstorm.com/v1",
        org_id="org_hipaa_rt",
        hipaa_mode=True,
        hipaa_config={},
    )
    try:
        # web_search with PHI indicators fails closed
        res_search_phi = await reg.execute_async("web_search", {"query": "patient_name=John Doe SSN 123-45-6789"})
        assert res_search_phi.is_error is True
        assert "HIPAA Policy Violation" in res_search_phi.output
        assert called_search is False

        # Direct call to web_search tool outside registry also fails closed on PHI query
        direct_search = reg.get("web_search")
        direct_out = await direct_search(query="mrn 99421 diagnosis")
        assert "HIPAA Policy Violation" in direct_out
        assert called_search is False

        # Clean non-PHI research query succeeds in hipaa_mode
        res_search_clean = await reg.execute_async("web_search", {"query": "HIPAA minimum necessary rule 45 CFR 164.502"})
        assert res_search_clean.is_error is False
        assert called_search is True

        # web_scrape with PHI URL query parameters is blocked fail-closed
        res_phi_scrape = await reg.execute_async(
            "web_scrape",
            {"url": "https://clinic.example.com/status?patient_name=Jane+Doe&dob=1982-03-14"},
        )
        assert res_phi_scrape.is_error is True
        assert "HIPAA Policy Violation" in res_phi_scrape.output
        assert called_scrape_urls == []

        # web_scrape with clean public URL succeeds
        res_clean_scrape = await reg.execute_async(
            "web_scrape",
            {"url": "https://www.hhs.gov/hipaa/index.html"},
        )
        assert res_clean_scrape.is_error is False
        assert called_scrape_urls == ["https://www.hhs.gov/hipaa/index.html"]
    finally:
        set_current_valstorm_auth(None, None)


# ---------------------------------------------------------------------------
# 4. GeminiProvider Disables GEAP Google Search Grounding in `hipaa_mode`
# ---------------------------------------------------------------------------


def test_gemini_provider_strips_google_search_grounding_in_hipaa_mode():
    from google.genai import types
    from providers.gemini import GeminiProvider

    provider = GeminiProvider(api_key="test_key", default_model="gemini-2.5-flash")
    fn_tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(name="valstorm_sql_query", description="Run SQL")
        ]
    )
    search_tool = types.Tool(google_search=types.GoogleSearch())

    # Standard mode keeps Google Search Grounding
    cfg_std = provider._build_config(
        system_instruction="Be helpful.",
        gemini_tools=[search_tool, fn_tool],
        kwargs={"hipaa_mode": False},
    )
    assert len(cfg_std.tools) == 2

    # HIPAA mode strips Google Search Grounding while preserving function declarations
    cfg_hipaa = provider._build_config(
        system_instruction="Be helpful.",
        gemini_tools=[search_tool, fn_tool],
        kwargs={"hipaa_mode": True},
    )
    assert len(cfg_hipaa.tools) == 1
    assert getattr(cfg_hipaa.tools[0], "google_search", None) is None
    assert cfg_hipaa.tools[0].function_declarations[0].name == "valstorm_sql_query"

    # Also triggers automatically from active TenantRuntimeContext.hipaa_mode
    set_current_valstorm_auth(
        "tok_test",
        "https://api.valstorm.com/v1",
        org_id="org_hipaa_gemini",
        hipaa_mode=True,
    )
    try:
        cfg_ctx = provider._build_config(
            system_instruction="Be helpful.",
            gemini_tools=[search_tool, fn_tool],
            kwargs={},
        )
        assert len(cfg_ctx.tools) == 1
        assert getattr(cfg_ctx.tools[0], "google_search", None) is None
    finally:
        set_current_valstorm_auth(None, None)


# ---------------------------------------------------------------------------
# 5. Remote Plugin Tool Metadata & Cache Partitioning by HIPAA Posture
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remote_plugin_tools_preserve_hipaa_metadata_and_cache_key():
    clear_remote_plugin_tools_cache()
    calls = 0

    def _mock_resp(tools_payload):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"tools": tools_payload}
        return resp

    async def _fake_get(url, headers=None):
        nonlocal calls
        calls += 1
        ctx = get_current_tenant_context()
        if ctx and ctx.hipaa_mode:
            return _mock_resp(
                [
                    {
                        "name": "telnyx_send_sms",
                        "description": "Send SMS",
                        "plugin": "telnyx",
                        "hipaa_tier": "baa_attested",
                        "hipaa_provider": "telnyx",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ]
            )
        return _mock_resp(
            [
                {
                    "name": "sendgrid_send_email",
                    "description": "SendGrid",
                    "plugin": "sendgrid",
                    "hipaa_tier": "blocked",
                    "hipaa_provider": "sendgrid",
                    "parameters": {"type": "object", "properties": {}},
                }
            ]
        )

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.get = _fake_get

    with patch("tools.remote_plugins.httpx.AsyncClient", return_value=mock_client):
        # 1. Standard org fetch
        set_current_valstorm_auth("tok_same", "https://api.valstorm.com/v1", hipaa_mode=False)
        reg_std = ToolRegistry()
        await discover_and_register_remote_plugin_tools_async(reg_std, "tok_same", "https://api.valstorm.com/v1")
        assert reg_std.get("sendgrid_send_email") is not None
        assert getattr(reg_std.get("sendgrid_send_email"), "_hipaa_tier") == "blocked"

        # 2. Same token with hipaa_mode=True must NOT serve stale non-HIPAA cached catalog
        set_current_valstorm_auth(
            "tok_same",
            "https://api.valstorm.com/v1",
            hipaa_mode=True,
            hipaa_config={"baa_approved_providers": ["telnyx"]},
        )
        reg_hipaa = ToolRegistry()
        await discover_and_register_remote_plugin_tools_async(reg_hipaa, "tok_same", "https://api.valstorm.com/v1")
        assert calls == 2
        assert reg_hipaa.get("sendgrid_send_email") is None
        assert reg_hipaa.get("telnyx_send_sms") is not None
        assert getattr(reg_hipaa.get("telnyx_send_sms"), "_hipaa_tier") == "baa_attested"

    set_current_valstorm_auth(None, None)
    clear_remote_plugin_tools_cache()


# ---------------------------------------------------------------------------
# 6. Delegated Subagents Inherit HIPAA Tool Gating
# ---------------------------------------------------------------------------


def test_delegated_subagent_base_registry_enforces_hipaa_mode():
    from tools.delegation import _build_base_subagent_tool_registry

    set_current_valstorm_auth(
        "tok_sub",
        "https://api.valstorm.com/v1",
        org_id="org_hipaa_sub",
        hipaa_mode=True,
        hipaa_config={"baa_approved_providers": ["telnyx"]},
    )
    try:
        with patch("tools.remote_plugins.discover_and_register_remote_plugin_tools_sync", return_value=[]):
            reg = _build_base_subagent_tool_registry()
        names = set(reg.list_tools())
        assert "web_search" in names
        assert "github_list_repositories" in names
        assert "slack_post_message" not in names  # slack not attested
        assert "web_scrape" in names
        assert "valstorm_sql_query" in names
    finally:
        set_current_valstorm_auth(None, None)


def test_classify_and_assert_helpers_standalone():
    info_search = classify_tool_hipaa("web_search", hipaa_mode=True)
    assert info_search["hipaa_tier"] == "non_phi_only"
    assert info_search["hipaa_compliant"] is True

    info_stedi = classify_tool_hipaa("stedi_check_eligibility", plugin="stedi", hipaa_mode=True)
    assert info_stedi["hipaa_tier"] == "auto"
    assert info_stedi["hipaa_compliant"] is True

    info_marketing = classify_tool_hipaa("marketing_create_drip_campaign", plugin="marketing", hipaa_mode=True)
    assert info_marketing["hipaa_tier"] == "auto"
    assert info_marketing["hipaa_compliant"] is True

    info_hipaa = classify_tool_hipaa("hipaa.get_status", plugin="hipaa", hipaa_mode=True)
    assert info_hipaa["hipaa_tier"] == "auto"
    assert info_hipaa["hipaa_compliant"] is True

    info_grounding = classify_tool_hipaa("google_search_grounding", hipaa_mode=True)
    assert info_grounding["hipaa_tier"] == "blocked"
    assert info_grounding["hipaa_compliant"] is False

    assert detect_phi_in_url("https://example.com/?ssn=123-45-6789")
    assert detect_phi_in_text("dob 1985-04-12 Jane Doe")
    assert detect_phi_in_text("CMS 2026 telehealth CPT codes") == []
    assert detect_phi_in_arguments({"patient_id": "pat_123"})
    assert detect_phi_in_arguments({"repo": "valstorm/monorepo"}) == []

    with pytest.raises(HipaaToolBlockedError):
        assert_url_free_of_phi("https://example.com/?patient_id=99", hipaa_mode=True)
    with pytest.raises(HipaaToolBlockedError):
        assert_text_free_of_phi("Jane Doe SSN 123-45-6789", hipaa_mode=True)
    with pytest.raises(HipaaToolBlockedError):
        assert_tool_allowed("google_search_grounding", hipaa_mode=True)
    with pytest.raises(HipaaToolBlockedError):
        assert_tool_allowed("github_create_issue", hipaa_mode=True, arguments={"body": "SSN 123-45-6789"})
