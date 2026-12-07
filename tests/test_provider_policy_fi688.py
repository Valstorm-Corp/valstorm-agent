"""Tests for FI-688: DigitalOcean LLM fallback feature flag, provider allowlist
feature flags (VALSTORM_ALLOWED_AI_PROVIDERS), Azure AI Foundry preset, and
Gemini trailing-model-turn 400 prevention.
"""

import pytest

from core.keystore import KeyStore
from core.models import Message
from providers import (
    OpenAIProvider,
    build_fallback_chain,
    resolve_provider_instance,
)
from providers.gemini import GeminiProvider


def test_do_fallback_disabled_strips_all_do_tiers_even_with_key(monkeypatch):
    """FI-688: VALSTORM_ALLOW_DO_LLM_FALLBACK=false excludes all DO tiers even if DIGITALOCEAN_AI_KEY is set."""
    from providers.policy import ProviderBlockedError, is_do_llm_allowed

    monkeypatch.setenv("VALSTORM_ALLOW_DO_LLM_FALLBACK", "false")
    monkeypatch.delenv("VALSTORM_ALLOWED_AI_PROVIDERS", raising=False)
    monkeypatch.setenv("DIGITALOCEAN_AI_KEY", "dop_v1_" + "a" * 40)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-" + "b" * 40)

    assert is_do_llm_allowed() is False

    # Even with primary='valstorm' (which otherwise proxies DO models through Valstorm Gateway),
    # all DO tiers must be excluded.
    val_tok = "val-" + "a" * 20
    chain = build_fallback_chain(
        tier="reasoner",
        primary_provider="valstorm",
        primary_model="gemini-flash-latest",
        api_key=val_tok,
    )
    provider_names = [t.provider_name.lower() for t in chain.tiers]
    labels = [t.label.lower() for t in chain.tiers]
    models = [t.model.lower() for t in chain.tiers]
    assert not any("do" == p or p.startswith("do-") or "digitalocean" in p for p in provider_names)
    assert not any("do " in l or "digitalocean" in l for l in labels)
    assert not any("gpt-oss-120b" in m for m in models)

    # Explicit DO provider selection raises ProviderBlockedError
    do_tok = "dop_v1_" + "a" * 40
    for do_name in ("do", "digitalocean", "do-oss", "do-deepseek"):
        with pytest.raises(ProviderBlockedError):
            resolve_provider_instance(do_name, api_key=do_tok)


def test_do_fallback_defaults_false_in_cloud_mode(monkeypatch):
    """In cloud mode (VALSTORM_AGENT_MODE=cloud), DO fallback defaults to disabled unless opted in."""
    from providers.policy import is_do_llm_allowed

    monkeypatch.delenv("VALSTORM_ALLOW_DO_LLM_FALLBACK", raising=False)
    monkeypatch.setenv("VALSTORM_AGENT_MODE", "cloud")
    assert is_do_llm_allowed() is False

    # Explicit opt-in still works
    monkeypatch.setenv("VALSTORM_ALLOW_DO_LLM_FALLBACK", "true")
    assert is_do_llm_allowed() is True


def test_allowed_ai_providers_lockdown_to_geap_and_azure(monkeypatch):
    """VALSTORM_ALLOWED_AI_PROVIDERS=valstorm,vertex,azure blocks DO, AI Studio, OpenAI, Anthropic, DeepSeek."""
    from providers.policy import ProviderBlockedError, is_provider_allowed

    monkeypatch.setenv("VALSTORM_ALLOWED_AI_PROVIDERS", "valstorm,vertex,azure")
    monkeypatch.delenv("VALSTORM_ALLOW_DO_LLM_FALLBACK", raising=False)
    monkeypatch.setenv("DIGITALOCEAN_AI_KEY", "dop_v1_" + "a" * 40)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-" + "b" * 40)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-" + "c" * 40)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy" + "d" * 35)
    monkeypatch.setenv("AZURE_AI_FOUNDRY_API_KEY", "az-" + "e" * 24)
    monkeypatch.setenv("AZURE_AI_FOUNDRY_ENDPOINT", "https://valstorm-foundry.openai.azure.com/openai/v1")

    assert is_provider_allowed("vertex")[0] is True
    assert is_provider_allowed("geap")[0] is True
    assert is_provider_allowed("valstorm")[0] is True
    assert is_provider_allowed("azure")[0] is True
    assert is_provider_allowed("azure-ai-foundry")[0] is True
    assert is_provider_allowed("gemini", backend="vertex")[0] is True

    # Non-BAA providers must be blocked
    blocked_tok = "tok-" + "x" * 20
    for blocked in ("do", "digitalocean", "openai", "anthropic", "deepseek", "gemini-aistudio"):
        allowed, _ = is_provider_allowed(blocked)
        assert allowed is False, f"Expected {blocked} to be blocked"
        with pytest.raises(ProviderBlockedError):
            resolve_provider_instance(blocked, api_key=blocked_tok)

    # Consumer AI Studio backend explicitly blocked even for 'gemini'
    assert is_provider_allowed("gemini", backend="aistudio")[0] is False

    # 'gemini' resolves cleanly with forced Vertex/GEAP backend
    g_inst, _, _ = resolve_provider_instance("gemini", model="gemini-flash-latest")
    assert isinstance(g_inst, GeminiProvider)
    assert g_inst.backend == "vertex"

    # Fallback chain contains ONLY allowed providers (valstorm primary + azure fallback), zero DO/OpenAI/Anthropic
    val_tok = "val-" + "a" * 20
    chain = build_fallback_chain(
        tier="reasoner",
        primary_provider="valstorm",
        primary_model="gemini-flash-latest",
        api_key=val_tok,
    )
    names = [t.provider_name for t in chain.tiers]
    assert "valstorm" in names
    assert "azure" in names
    assert all(n in ("valstorm", "vertex", "gemini", "azure") for n in names)


def test_azure_ai_foundry_provider_and_keystore(monkeypatch):
    """Azure AI Foundry / Azure OpenAI resolves cleanly via KeyStore and resolve_provider_instance."""
    monkeypatch.delenv("VALSTORM_ALLOWED_AI_PROVIDERS", raising=False)
    az_tok = "az-" + "1" * 20
    monkeypatch.setenv("AZURE_AI_FOUNDRY_API_KEY", az_tok)
    monkeypatch.setenv("AZURE_AI_FOUNDRY_ENDPOINT", "https://my-foundry.openai.azure.com/openai/v1")
    monkeypatch.setenv("AZURE_AI_FOUNDRY_MODEL", "gpt-4.1")

    ks = KeyStore()
    assert ks.get_api_key("azure") == az_tok
    assert ks.get_api_key("azure-ai-foundry") == az_tok

    inst, model, pname = resolve_provider_instance("azure-ai-foundry")
    assert isinstance(inst, OpenAIProvider)
    assert inst.base_url == "https://my-foundry.openai.azure.com/openai/v1"
    assert model == "gpt-4.1"
    assert pname == "azure"


def test_vision_tool_respects_allowed_ai_providers(monkeypatch):
    """vision_tool._get_vision_providers() obeys VALSTORM_ALLOWED_AI_PROVIDERS."""
    from tools.vision_tool import _get_vision_providers, set_vision_provider_override

    set_vision_provider_override(None)
    monkeypatch.setenv("VALSTORM_ALLOWED_AI_PROVIDERS", "vertex,azure")
    monkeypatch.setattr("tools.vision_tool._get_scoped_valstorm_auth", lambda: None)
    monkeypatch.setattr("tools.vision_tool._is_hipaa_mode_active", lambda: False)
    monkeypatch.setattr(GeminiProvider, "is_enterprise_mode", staticmethod(lambda: True))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy" + "d" * 35)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-" + "b" * 40)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-" + "c" * 40)
    monkeypatch.setenv("AZURE_AI_FOUNDRY_API_KEY", "az-" + "e" * 24)
    monkeypatch.setenv("AZURE_AI_FOUNDRY_ENDPOINT", "https://valstorm-foundry.openai.azure.com/openai/v1")

    candidates = _get_vision_providers()
    prov_names = [name for _, name, _ in candidates]
    backends = [getattr(inst, "backend", None) for inst, _, _ in candidates]
    assert "gemini" in prov_names
    assert "azure" in prov_names
    assert "openai" not in prov_names
    assert "anthropic" not in prov_names
    assert "aistudio" not in backends


def test_gemini_format_messages_never_ends_on_model_turn():
    """FI-688: Prevent Gemini 400 INVALID_ARGUMENT 'Requests ending with a model turn are not supported'."""
    gem_tok = "gem-" + "a" * 20
    provider = GeminiProvider(api_key=gem_tok)
    _, contents = provider._format_messages(
        [
            Message(role="user", content="Check system status"),
            Message(role="assistant", content="Everything looks healthy."),
        ]
    )
    assert contents[0].role == "user"
    assert contents[-1].role == "user"
