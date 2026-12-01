"""Declarative HIPAA Tool Classification Metadata & `hipaa_mode` Tool Gating for Agent Runtime (FI-623).

Mirrors `apps/open-api/app/core/hipaa_policy.py` so the Agent Runtime enforces the exact same
3-tier subprocessor classification, per-tool exceptions (`web_search` vs `web_scrape`),
Tier 2 dynamic BAA attestation checks, URL PHI guards, and Google Search Grounding suppression.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, unquote, urlparse


class HipaaToolBlockedError(PermissionError):
    """Raised fail-closed when an agent tool or argument violates `hipaa_mode` policy."""

    def __init__(self, message: str, *, provider: Optional[str] = None, tool_name: Optional[str] = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.tool_name = tool_name


@dataclass(frozen=True)
class HipaaToolPolicy:
    """Declarative HIPAA policy descriptor attached to a tool definition."""

    hipaa_tier: str  # "auto" | "baa_attested" | "non_phi_only" | "blocked"
    provider: str = "valstorm_native"
    reason: str = ""


# ============================================================================
# 3-Tier Subprocessor Registry (Mirrors Open Valstorm `app/core/hipaa_policy.py`)
# ============================================================================

TIER_1_AUTOMATIC_PROVIDERS: frozenset[str] = frozenset(
    {
        "azure",
        "azure_ai_foundry",
        "azure_openai",
        "azure_acs_email",
        "azure_speech",
        "gcp",
        "gcp_vertex",
        "vertex",
        "geap",
        "aws",
        "aws_s3",
        "aws_ses",
        "aws_bedrock",
        "gmail",
        "google_workspace",
        "outlook",
        "microsoft",
        "microsoft_365",
        "valstorm_native",
        "stripe_payment_only",
        "stedi",
    }
)

TIER_2_BAA_ATTESTED_PROVIDERS: frozenset[str] = frozenset(
    {
        "telnyx",
        "twilio",
        "deepgram",
        "openai_direct",
        "anthropic_direct",
        "digitalocean",
        "cloudflare_proxy",
        "salesforce",
        "hubspot",
        "slack",
    }
)

TIER_3_BLOCKED_PHI_PROVIDERS: frozenset[str] = frozenset(
    {
        "sendgrid",
        "firebase_fcm",
        "apple_apns",
        "google_aistudio",
        "aistudio",
        "digitalocean_inference",
        "quickbooks",
        "meta",
        "google_marketing",
        "linkedin",
        "e2b",
        "github",
    }
)

_PROVIDER_ALIASES: Dict[str, str] = {
    "twilio_sendgrid": "sendgrid",
    "sg": "sendgrid",
    "custom": "sendgrid",
    "google": "google_workspace",
    "gsuite": "google_workspace",
    "m365": "microsoft_365",
    "office365": "microsoft_365",
    "msgraph": "microsoft_365",
    "vertexai": "gcp_vertex",
    "vertex_ai": "gcp_vertex",
    "gemini_enterprise": "geap",
    "ai_studio": "google_aistudio",
    "do_inference": "digitalocean_inference",
    "digitalocean_gradient": "digitalocean_inference",
    "fcm": "firebase_fcm",
    "firebase": "firebase_fcm",
    "apns": "apple_apns",
    "qbo": "quickbooks",
    "google_ads": "google_marketing",
    "ga4": "google_marketing",
    "gtm": "google_marketing",
}

_HIPAA_TIER_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "tier_1": "auto",
    "tier1": "auto",
    "t1": "auto",
    "baa_attested": "baa_attested",
    "tier_2": "baa_attested",
    "tier2": "baa_attested",
    "t2": "baa_attested",
    "non_phi_only": "non_phi_only",
    "non_phi": "non_phi_only",
    "public_read_only": "non_phi_only",
    "blocked": "blocked",
    "tier_3": "blocked",
    "tier3": "blocked",
    "t3": "blocked",
}

PLUGIN_TO_HIPAA_PROVIDER: Dict[str, str] = {
    "core": "valstorm_native",
    "valstorm": "valstorm_native",
    "valstorm_native": "valstorm_native",
    "records": "valstorm_native",
    "query": "valstorm_native",
    "schemas": "valstorm_native",
    "files": "valstorm_native",
    "vfs": "valstorm_native",
    "apps": "valstorm_native",
    "sandboxes": "valstorm_native",
    "functions": "valstorm_native",
    "logs": "valstorm_native",
    "hipaa": "valstorm_native",
    "notifications": "valstorm_native",
    "pats": "valstorm_native",
    "scraper": "valstorm_native",
    "web": "valstorm_native",
    "cache": "valstorm_native",
    "credentials": "valstorm_native",
    "tasks": "valstorm_native",
    "telephony": "valstorm_native",
    "metadata": "valstorm_native",
    "utils": "valstorm_native",
    "ai": "valstorm_native",
    "billing": "valstorm_native",
    "booking": "valstorm_native",
    "support": "valstorm_native",
    "data-science": "valstorm_native",
    "data_science": "valstorm_native",
    "inbound": "valstorm_native",
    "email": "valstorm_native",
    "marketing": "valstorm_native",
    "azure": "azure",
    "gcp": "gcp",
    "google-workspace": "google_workspace",
    "google_workspace": "google_workspace",
    "gworkspace": "google_workspace",
    "workspace": "google_workspace",
    "microsoft": "microsoft_365",
    "m365": "microsoft_365",
    "stripe": "stripe_payment_only",
    "stedi": "stedi",
    # Tier 2
    "telnyx": "telnyx",
    "twilio": "twilio",
    "deepgram": "deepgram",
    "slack": "slack",
    "salesforce": "salesforce",
    "hubspot": "hubspot",
    # Non-PHI operational / research / marketing / devops / accounting providers
    "digitalocean": "digitalocean",
    "cloudflare": "cloudflare_proxy",
    "sendgrid": "sendgrid",
    "quickbooks": "quickbooks",
    "meta": "meta",
    "google-marketing": "google_marketing",
    "google_marketing": "google_marketing",
    "ads": "google_marketing",
    "linkedin": "linkedin",
    "github": "github",
    "firebase": "firebase_fcm",
    # Tier 3 hard-blocked
    "e2b": "e2b",
}

NON_PHI_OPERATIONAL_PROVIDERS: frozenset[str] = frozenset(
    {
        "github",
        "meta",
        "google_marketing",
        "linkedin",
        "quickbooks",
        "sendgrid",
        "firebase_fcm",
        "cloudflare_proxy",
        "digitalocean",
        "external_web_search",
        "valstorm_web_scraper",
    }
)

_TOOL_PREFIX_TO_PLUGIN: Tuple[Tuple[str, str], ...] = (
    ("google_workspace_", "google-workspace"),
    ("google_marketing_", "google-marketing"),
    ("google_ads_", "google-marketing"),
    ("google_gsc_", "google-marketing"),
    ("google_ga4_", "google-marketing"),
    ("google_gtm_", "google-marketing"),
    ("digitalocean_", "digitalocean"),
    ("quickbooks_", "quickbooks"),
    ("salesforce_", "salesforce"),
    ("cloudflare_", "cloudflare"),
    ("microsoft_", "microsoft"),
    ("marketing_", "marketing"),
    ("sendgrid_", "sendgrid"),
    ("deepgram_", "deepgram"),
    ("linkedin_", "linkedin"),
    ("firebase_", "firebase"),
    ("hubspot_", "hubspot"),
    ("billing_", "billing"),
    ("booking_", "booking"),
    ("support_", "support"),
    ("telnyx_", "telnyx"),
    ("twilio_", "twilio"),
    ("stedi_", "stedi"),
    ("stripe_", "stripe"),
    ("github_", "github"),
    ("azure_", "azure"),
    ("email_", "email"),
    ("slack_", "slack"),
    ("meta_", "meta"),
    ("gcp_", "gcp"),
    ("ai_", "ai"),
    ("valstorm_", "valstorm_native"),
)

_GOOGLE_MARKETING_UNPREFIXED_TOOLS: frozenset[str] = frozenset(
    {
        "get_setup_guide",
        "verify_connection",
        "list_ads_campaigns",
        "list_gsc_sites",
        "get_ga4_realtime_report",
        "get_gtm_container_details",
    }
)

TOOL_HIPAA_OVERRIDES: Dict[str, Dict[str, str]] = {
    "web_search": {
        "hipaa_tier": "non_phi_only",
        "provider": "external_web_search",
        "reason": (
            "Public web search; allowed in hipaa_mode for non-PHI research, legal, compliance, marketing, "
            "and operational queries only (blocks queries containing PHI)."
        ),
    },
    "scraper.search": {
        "hipaa_tier": "non_phi_only",
        "provider": "external_web_search",
        "reason": (
            "Public web search; allowed in hipaa_mode for non-PHI research, legal, compliance, marketing, "
            "and operational queries only (blocks queries containing PHI)."
        ),
    },
    "web.search": {
        "hipaa_tier": "non_phi_only",
        "provider": "external_web_search",
        "reason": (
            "Public web search; allowed in hipaa_mode for non-PHI research, legal, compliance, marketing, "
            "and operational queries only (blocks queries containing PHI)."
        ),
    },
    "google_search_grounding": {
        "hipaa_tier": "blocked",
        "provider": "google_search_grounding",
        "reason": "Vertex AI / GEAP Google Search Grounding sends queries to Google Search outside HIPAA BAA coverage.",
    },
    "web_scrape": {
        "hipaa_tier": "non_phi_only",
        "provider": "valstorm_web_scraper",
        "reason": "Self-hosted read-only public web retrieval; allowed in hipaa_mode only when URL contains no PHI.",
    },
    "web_crawl_domain": {
        "hipaa_tier": "non_phi_only",
        "provider": "valstorm_web_scraper",
        "reason": "Self-hosted read-only public domain crawl; allowed in hipaa_mode only when URL contains no PHI.",
    },
    "web_content_diff": {
        "hipaa_tier": "non_phi_only",
        "provider": "valstorm_web_scraper",
        "reason": "Self-hosted read-only public webpage diff; allowed in hipaa_mode only when URL contains no PHI.",
    },
    "web_feed_poll": {
        "hipaa_tier": "non_phi_only",
        "provider": "valstorm_web_scraper",
        "reason": "Self-hosted read-only public RSS/Atom feed reader; allowed in hipaa_mode only when URL contains no PHI.",
    },
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)")

_PHI_URL_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "patient",
        "patient_id",
        "patientid",
        "patient_name",
        "patientname",
        "mrn",
        "medical_record_number",
        "dob",
        "date_of_birth",
        "dateofbirth",
        "birth_date",
        "birthdate",
        "ssn",
        "social_security",
        "social_security_number",
        "diagnosis",
        "icd",
        "icd10",
        "icd_10",
        "cpt",
        "insurance",
        "insurance_id",
        "member_id",
        "policy_number",
        "rx",
        "prescription",
        "symptom",
        "symptoms",
        "email",
        "email_address",
        "phone",
        "phone_number",
        "mobile",
        "cell",
        "first_name",
        "firstname",
        "last_name",
        "lastname",
        "full_name",
        "fullname",
        "address",
        "street",
        "zip",
        "zipcode",
        "zip_code",
        "postal_code",
    }
)

_STRICT_CLINICAL_PHI_ARG_KEYS: frozenset[str] = frozenset(
    {
        "patient_id",
        "patientid",
        "patient_name",
        "patientname",
        "mrn",
        "medical_record_number",
        "ssn",
        "social_security",
        "social_security_number",
        "dob",
        "date_of_birth",
        "dateofbirth",
        "birth_date",
        "birthdate",
        "diagnosis",
        "icd10",
        "icd_10",
        "icd_code",
        "rx_number",
        "prescription_number",
        "insurance_member_id",
        "medicaid_id",
        "medicare_id",
        "chart_number",
    }
)

_PHI_TEXT_ASSIGN_RE = re.compile(
    r"\b(?:patient_name|patient_id|patientid|medical_record_number|social_security_number|"
    r"date_of_birth|mrn|dob|ssn|patient)\s*[:=#]\s*\S+",
    re.IGNORECASE,
)
_PHI_TEXT_MRN_NUM_RE = re.compile(r"\b(?:mrn|patient[\s_-]*id)\s+#?\d{3,}\b", re.IGNORECASE)
_PHI_TEXT_DOB_DATE_RE = re.compile(
    r"\b(?:dob|date[\s_-]+of[\s_-]+birth)\s*[:=]?\s*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
    re.IGNORECASE,
)


def normalize_provider_name(provider: str) -> str:
    cleaned = str(provider or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _PROVIDER_ALIASES.get(cleaned, cleaned)


def normalize_hipaa_tier(tier: Optional[str]) -> Optional[str]:
    if tier is None:
        return None
    cleaned = str(tier).strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return None
    if cleaned not in _HIPAA_TIER_ALIASES:
        raise ValueError(
            f"Invalid hipaa_tier '{tier}'. Expected one of: auto (tier_1), baa_attested (tier_2), "
            "non_phi_only, blocked (tier_3)."
        )
    return _HIPAA_TIER_ALIASES[cleaned]


def get_active_hipaa_context() -> Tuple[bool, Dict[str, Any]]:
    """Reads `(hipaa_mode, hipaa_config)` from the active `TenantRuntimeContext`."""
    try:
        from tools.valstorm_client import get_current_tenant_context

        ctx = get_current_tenant_context()
        if ctx is not None:
            return bool(getattr(ctx, "hipaa_mode", False)), dict(getattr(ctx, "hipaa_config", None) or {})
    except Exception:
        pass
    return False, {}


def _normalize_plugin_slug(plugin: Optional[str]) -> Optional[str]:
    if not plugin:
        return None
    cleaned = str(plugin).strip().lower().replace("_", "-")
    if cleaned.startswith("valstorm-plugin-"):
        cleaned = cleaned[len("valstorm-plugin-") :]
    return cleaned or None


def infer_tool_plugin(tool_name: str, explicit_plugin: Optional[str] = None) -> Optional[str]:
    if explicit_plugin:
        return _normalize_plugin_slug(explicit_plugin)
    clean_name = str(tool_name or "").strip().lower()
    if not clean_name:
        return None
    if "." in clean_name:
        return _normalize_plugin_slug(clean_name.split(".", 1)[0])
    if "/" in clean_name:
        return _normalize_plugin_slug(clean_name.split("/", 1)[0])
    if clean_name in _GOOGLE_MARKETING_UNPREFIXED_TOOLS:
        return "google-marketing"
    for prefix, slug in _TOOL_PREFIX_TO_PLUGIN:
        if clean_name.startswith(prefix):
            return slug
    return None


def classify_tool_hipaa(
    tool_name: str,
    *,
    plugin: Optional[str] = None,
    explicit_tier: Optional[str] = None,
    explicit_provider: Optional[str] = None,
    hipaa_mode: Optional[bool] = None,
    hipaa_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classifies a runtime tool into its canonical HIPAA tier and live compliance status."""
    ctx_mode, ctx_cfg = get_active_hipaa_context()
    active_hipaa = ctx_mode if hipaa_mode is None else bool(hipaa_mode)
    cfg = ctx_cfg if hipaa_config is None else dict(hipaa_config or {})

    approved_raw = cfg.get("baa_approved_providers") or []
    approved = {normalize_provider_name(str(p)) for p in approved_raw if p}

    clean_tool = str(tool_name or "").strip()
    clean_tool_lower = clean_tool.lower()
    resolved_plugin = infer_tool_plugin(clean_tool, explicit_plugin=plugin)

    override = TOOL_HIPAA_OVERRIDES.get(clean_tool_lower)
    norm_explicit_tier = normalize_hipaa_tier(explicit_tier) if explicit_tier else None

    if explicit_provider:
        resolved_provider = normalize_provider_name(explicit_provider)
    elif override and override.get("provider"):
        resolved_provider = normalize_provider_name(override["provider"])
    elif resolved_plugin:
        raw_prov = PLUGIN_TO_HIPAA_PROVIDER.get(resolved_plugin) or PLUGIN_TO_HIPAA_PROVIDER.get(
            resolved_plugin.replace("-", "_")
        )
        resolved_provider = normalize_provider_name(raw_prov or resolved_plugin)
    else:
        resolved_provider = "valstorm_native"

    reason = ""
    if norm_explicit_tier is not None:
        resolved_tier = norm_explicit_tier
        reason = f"Explicit tool policy: {resolved_tier} (provider: {resolved_provider})."
    elif override is not None:
        resolved_tier = override["hipaa_tier"]
        reason = override.get("reason", "")
    elif resolved_provider in TIER_1_AUTOMATIC_PROVIDERS:
        resolved_tier = "auto"
        reason = f"Tier 1 automatic BAA/native provider ('{resolved_provider}')."
    elif resolved_provider in TIER_2_BAA_ATTESTED_PROVIDERS and resolved_provider in approved:
        resolved_tier = "baa_attested"
        reason = f"Tier 2 provider ('{resolved_provider}') is attested in organization BAA approved providers."
    elif resolved_provider in NON_PHI_OPERATIONAL_PROVIDERS:
        resolved_tier = "non_phi_only"
        reason = (
            f"Operational/non-PHI provider ('{resolved_provider}') is allowed in hipaa_mode for non-PHI "
            "research, marketing, sales, legal, compliance, accounting, or DevOps workflows only "
            "(PHI arguments are blocked)."
        )
    elif resolved_provider in TIER_3_BLOCKED_PHI_PROVIDERS:
        resolved_tier = "blocked"
        reason = f"Tier 3 provider ('{resolved_provider}') is excluded from HIPAA BAAs and blocked in hipaa_mode."
    elif resolved_provider in TIER_2_BAA_ATTESTED_PROVIDERS:
        resolved_tier = "baa_attested"
        reason = (
            f"Tier 2 provider ('{resolved_provider}') requires signed Enterprise BAA attestation in "
            "`organization.hipaa_config.baa_approved_providers`."
        )
    else:
        resolved_tier = "baa_attested"
        reason = (
            f"Unrecognized external provider ('{resolved_provider}') fails closed in hipaa_mode unless "
            "explicitly attested in `organization.hipaa_config.baa_approved_providers`."
        )

    baa_attested = resolved_provider in approved and resolved_tier == "baa_attested"

    if resolved_tier in ("auto", "non_phi_only"):
        hipaa_compliant = True
    elif resolved_tier == "baa_attested":
        hipaa_compliant = baa_attested
        if baa_attested:
            reason = f"Tier 2 provider ('{resolved_provider}') is attested in organization BAA approved providers."
    else:
        hipaa_compliant = False

    allowed_now = True if not active_hipaa else hipaa_compliant

    return {
        "tool_name": clean_tool,
        "plugin": resolved_plugin or "core",
        "provider": resolved_provider,
        "hipaa_tier": resolved_tier,
        "hipaa_compliant": hipaa_compliant,
        "allowed_now": allowed_now,
        "requires_baa_attestation": resolved_tier == "baa_attested",
        "baa_attested": baa_attested,
        "non_phi_guard_required": resolved_tier == "non_phi_only",
        "reason": reason,
    }


def detect_phi_in_url(url: Optional[str]) -> List[str]:
    """Detects PHI query parameters or email/SSN/phone literals in a URL."""
    if not url or not isinstance(url, str):
        return []
    violations: List[str] = []
    parsed = urlparse(url.strip())

    for raw_k, raw_v in parse_qsl(parsed.query, keep_blank_values=True):
        k_norm = raw_k.strip().lower().replace("-", "_")
        v_decoded = unquote(raw_v or "")
        if k_norm in _PHI_URL_PARAM_KEYS:
            violations.append(f"PHI query parameter '{raw_k}'")
            continue
        if _SSN_RE.search(v_decoded):
            violations.append(f"SSN pattern in query parameter '{raw_k}'")
        elif _EMAIL_RE.search(v_decoded):
            violations.append(f"email address in query parameter '{raw_k}'")
        elif _PHONE_RE.search(v_decoded):
            violations.append(f"phone number in query parameter '{raw_k}'")

    decoded_path = unquote(parsed.path or "")
    if _SSN_RE.search(decoded_path):
        violations.append("SSN pattern in URL path")
    if _EMAIL_RE.search(decoded_path):
        violations.append("email address in URL path")
    if _PHONE_RE.search(decoded_path):
        violations.append("phone number in URL path")

    return violations


def assert_url_free_of_phi(
    url: Optional[str],
    *,
    tool_name: str = "web_scrape",
    hipaa_mode: Optional[bool] = None,
) -> None:
    ctx_mode, _ = get_active_hipaa_context()
    active_hipaa = ctx_mode if hipaa_mode is None else bool(hipaa_mode)
    if not active_hipaa:
        return
    violations = detect_phi_in_url(url)
    if violations:
        summary = ", ".join(violations[:3])
        raise HipaaToolBlockedError(
            f"HIPAA Policy Violation: Tool '{tool_name}' is restricted to non-PHI public retrieval in "
            f"`hipaa_mode`, but the target URL contained potential PHI ({summary}).",
            provider="valstorm_web_scraper",
            tool_name=tool_name,
        )


def detect_phi_in_text(text: Optional[str]) -> List[str]:
    """Deterministically detects likely PHI indicators inside free-text search queries."""
    if not text or not isinstance(text, str):
        return []
    violations: List[str] = []
    if _SSN_RE.search(text):
        violations.append("SSN pattern in query text")
    if _EMAIL_RE.search(text):
        violations.append("email address in query text")
    if _PHONE_RE.search(text):
        violations.append("phone number in query text")
    if _PHI_TEXT_ASSIGN_RE.search(text):
        violations.append("explicit PHI identifier in query text")
    elif _PHI_TEXT_MRN_NUM_RE.search(text):
        violations.append("MRN / patient ID number in query text")
    if _PHI_TEXT_DOB_DATE_RE.search(text):
        violations.append("date of birth in query text")
    return violations


def assert_text_free_of_phi(
    text: Optional[str],
    *,
    tool_name: str = "web_search",
    provider: str = "external_web_search",
    hipaa_mode: Optional[bool] = None,
) -> None:
    ctx_mode, _ = get_active_hipaa_context()
    active_hipaa = ctx_mode if hipaa_mode is None else bool(hipaa_mode)
    if not active_hipaa:
        return
    violations = detect_phi_in_text(text)
    if violations:
        summary = ", ".join(violations[:3])
        raise HipaaToolBlockedError(
            f"HIPAA Policy Violation: Tool '{tool_name}' is restricted to non-PHI queries in "
            f"`hipaa_mode`, but the query contained potential PHI ({summary}).",
            provider=provider,
            tool_name=tool_name,
        )


def detect_phi_in_arguments(arguments: Any, *, _depth: int = 0) -> List[str]:
    """Inspects structured arguments passed to `non_phi_only` tools for clinical/SSN PHI."""
    if _depth > 6 or arguments is None:
        return []
    violations: List[str] = []
    if isinstance(arguments, dict):
        for raw_k, val in arguments.items():
            k_norm = str(raw_k or "").strip().lower().replace("-", "_")
            if k_norm in _STRICT_CLINICAL_PHI_ARG_KEYS and val not in (None, "", [], {}):
                violations.append(f"clinical PHI argument '{raw_k}'")
                continue
            violations.extend(detect_phi_in_arguments(val, _depth=_depth + 1))
            if len(violations) >= 5:
                break
    elif isinstance(arguments, (list, tuple)):
        for item in arguments[:50]:
            violations.extend(detect_phi_in_arguments(item, _depth=_depth + 1))
            if len(violations) >= 5:
                break
    elif isinstance(arguments, str) and arguments:
        if _SSN_RE.search(arguments):
            violations.append("SSN pattern in argument value")
    return violations


def assert_tool_allowed(
    tool_name: str,
    *,
    plugin: Optional[str] = None,
    explicit_tier: Optional[str] = None,
    explicit_provider: Optional[str] = None,
    hipaa_mode: Optional[bool] = None,
    hipaa_config: Optional[Dict[str, Any]] = None,
    arguments: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fail-closed HIPAA runtime check for agent tool invocations."""
    ctx_mode, ctx_cfg = get_active_hipaa_context()
    active_hipaa = ctx_mode if hipaa_mode is None else bool(hipaa_mode)
    cfg = ctx_cfg if hipaa_config is None else dict(hipaa_config or {})

    info = classify_tool_hipaa(
        tool_name,
        plugin=plugin,
        explicit_tier=explicit_tier,
        explicit_provider=explicit_provider,
        hipaa_mode=active_hipaa,
        hipaa_config=cfg,
    )
    if not active_hipaa:
        return info

    tier = info["hipaa_tier"]
    provider = info["provider"]

    if tier == "blocked":
        raise HipaaToolBlockedError(
            f"HIPAA Policy Violation: Tool '{tool_name}' (provider: '{provider}') is blocked in `hipaa_mode`. "
            f"{info['reason']}",
            provider=provider,
            tool_name=tool_name,
        )

    if tier == "baa_attested" and not info["baa_attested"]:
        raise HipaaToolBlockedError(
            f"HIPAA Policy Violation: Tool '{tool_name}' requires a signed Enterprise BAA for provider "
            f"'{provider}' attested in `organization.hipaa_config.baa_approved_providers`.",
            provider=provider,
            tool_name=tool_name,
        )

    if tier == "non_phi_only" and isinstance(arguments, dict):
        for url_key in ("url", "feed_url", "target_url", "href"):
            val = arguments.get(url_key)
            if isinstance(val, str) and val.strip():
                assert_url_free_of_phi(val, tool_name=tool_name, hipaa_mode=True)
        if provider == "external_web_search" or tool_name.strip().lower() in (
            "web_search",
            "scraper.search",
            "web.search",
        ):
            for query_key in ("query", "q", "search_query"):
                q_val = arguments.get(query_key)
                if isinstance(q_val, str) and q_val.strip():
                    assert_text_free_of_phi(
                        q_val,
                        tool_name=tool_name,
                        provider=provider,
                        hipaa_mode=True,
                    )
        arg_violations = detect_phi_in_arguments(arguments)
        if arg_violations:
            summary = ", ".join(arg_violations[:3])
            raise HipaaToolBlockedError(
                f"HIPAA Policy Violation: Tool '{tool_name}' (provider: '{provider}') is restricted to "
                f"non-PHI operational use in `hipaa_mode`, but arguments contained potential PHI ({summary}).",
                provider=provider,
                tool_name=tool_name,
            )

    return info
