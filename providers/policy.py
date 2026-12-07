"""Provider feature flags & allowlist policy for Valstorm Agent Runtime (FI-688).

Environment feature flags:
  - ``VALSTORM_ALLOW_DO_LLM_FALLBACK`` (bool):
      Controls whether DigitalOcean Serverless Inference (``do``, ``digitalocean``,
      ``do-*``) is permitted in fallback cascades or explicit provider selection.
      Defaults to ``false`` in cloud environments (``VALSTORM_AGENT_MODE=cloud`` or
      running inside Kubernetes), and ``true`` in local dev unless explicitly disabled.
  - ``VALSTORM_ALLOWED_AI_PROVIDERS`` (comma-separated allowlist, e.g. ``valstorm,vertex,azure``):
      When set (and not ``*``), strictly restricts all LLM and vision execution to the
      specified provider families, blocking every other provider even if API keys exist
      in the environment or KeyStore.
"""

from __future__ import annotations

import os
from typing import FrozenSet, Optional, Tuple


class ProviderBlockedError(ValueError):
    """Non-retriable error raised when a requested AI provider is blocked by policy/feature flag."""


_DO_ALIASES = frozenset(
    {
        "do",
        "digitalocean",
        "digitalocean_inference",
        "do-deepseek",
        "do-flash",
        "do-kimi",
        "do-oss",
        "do-llama",
    }
)

_AZURE_ALIASES = frozenset(
    {
        "azure",
        "azure-openai",
        "azure_openai",
        "azure-ai-foundry",
        "azure_ai_foundry",
        "azure-foundry",
        "foundry",
    }
)

_AISTUDIO_ALIASES = frozenset(
    {
        "aistudio",
        "ai-studio",
        "gemini-aistudio",
        "google-aistudio",
        "google_aistudio",
        "developer",
    }
)

_VERTEX_ALIASES = frozenset(
    {
        "vertex",
        "vertexai",
        "vertex_ai",
        "vertex-ai",
        "google_vertex_ai",
        "geap",
        "enterprise",
    }
)


def _is_cloud_environment() -> bool:
    if os.getenv("VALSTORM_AGENT_MODE", "").strip().lower() == "cloud":
        return True
    if os.getenv("KUBERNETES_SERVICE_HOST"):
        return True
    return False


def is_do_llm_allowed() -> bool:
    """Returns True if DigitalOcean Serverless Inference is enabled by feature flag."""
    raw = os.getenv("VALSTORM_ALLOW_DO_LLM_FALLBACK", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    # Safe cloud default: disable DO fallback in Valstorm Cloud unless explicitly opted in.
    return not _is_cloud_environment()


def canonical_provider_family(provider_name: str, *, backend: Optional[str] = None) -> str:
    """Maps any provider alias/shortcut to its canonical policy family name."""
    p = (provider_name or "").strip().lower()
    b = (backend or "").strip().lower()

    if p in _DO_ALIASES or p.startswith("do-") or p.startswith("do/") or p.startswith("digitalocean"):
        return "digitalocean"
    if p in _AZURE_ALIASES:
        return "azure"
    if p == "valstorm":
        return "valstorm"
    if p in _AISTUDIO_ALIASES or b in _AISTUDIO_ALIASES:
        return "aistudio"
    if p in _VERTEX_ALIASES or b in _VERTEX_ALIASES:
        return "vertex"
    if p in ("gemini", "google"):
        if b == "valstorm":
            return "valstorm"
        if b in _AISTUDIO_ALIASES:
            return "aistudio"
        return "vertex"
    if p in ("claude", "anthropic"):
        return "anthropic"
    if p in ("chatgpt", "openai"):
        return "openai"
    return p


def get_allowed_providers() -> Optional[FrozenSet[str]]:
    """Parses ``VALSTORM_ALLOWED_AI_PROVIDERS`` into canonical family names, or None if unrestricted."""
    raw = os.getenv("VALSTORM_ALLOWED_AI_PROVIDERS", "").strip()
    if not raw or raw == "*":
        return None
    allowed = set()
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token == "*":
            return None
        allowed.add(canonical_provider_family(token))
    return frozenset(allowed)


def is_provider_allowed(
    provider_name: str,
    *,
    backend: Optional[str] = None,
) -> Tuple[bool, str]:
    """Evaluates whether a provider/backend is permitted under active feature flags.

    Returns ``(True, "")`` when allowed, or ``(False, human_readable_reason)`` when blocked.
    """
    family = canonical_provider_family(provider_name, backend=backend)

    # 1. Explicit DigitalOcean kill-switch (FI-688)
    if family == "digitalocean" and not is_do_llm_allowed():
        return (
            False,
            f"Provider '{provider_name}' (DigitalOcean Serverless Inference) is disabled by "
            "VALSTORM_ALLOW_DO_LLM_FALLBACK=false (FI-688).",
        )

    # 2. Explicit allowlist lockdown (e.g. VALSTORM_ALLOWED_AI_PROVIDERS=valstorm,vertex,azure)
    allowed = get_allowed_providers()
    if allowed is not None and family not in allowed:
        allowed_csv = ",".join(sorted(allowed))
        return (
            False,
            f"Provider '{provider_name}' (family='{family}') is blocked by "
            f"VALSTORM_ALLOWED_AI_PROVIDERS={allowed_csv}.",
        )

    return True, ""


def assert_provider_allowed(provider_name: str, *, backend: Optional[str] = None) -> None:
    """Raises ``ProviderBlockedError`` if the provider/backend is blocked by feature flags."""
    ok, reason = is_provider_allowed(provider_name, backend=backend)
    if not ok:
        raise ProviderBlockedError(reason)
