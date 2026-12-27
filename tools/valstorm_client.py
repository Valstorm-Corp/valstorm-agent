"""Valstorm Async REST API Client for Agent Runtime.

Provides fast, authenticated HTTP/2 access to Valstorm platform endpoints:
- SQL Query Engine (/query)
- Virtual File Service (/vfs & /v1/search)
- Schema Metadata Discovery (/schema)
- Batch Record Mutations (/object/{api_name})
- Transparent Auto-Refresh on 401 Unauthorized via /oauth2/refresh
"""

import asyncio
import contextvars
from dataclasses import dataclass
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import httpx

from core.keystore import KeyStore


@dataclass
class TenantRuntimeContext:
    """Active tenant execution context for memory, skill, profile, and HIPAA tool scoping."""
    token: Optional[str] = None
    base_url: Optional[str] = None
    org_id: Optional[str] = None
    user_id: Optional[str] = None
    is_cloud_mode: bool = False
    has_working_memory_injected: bool = False
    hipaa_mode: bool = False
    hipaa_config: Optional[Dict[str, Any]] = None


_current_valstorm_auth: contextvars.ContextVar[Optional[Tuple[str, str]]] = contextvars.ContextVar(
    "_current_valstorm_auth", default=None
)
_current_tenant_context: contextvars.ContextVar[Optional[TenantRuntimeContext]] = contextvars.ContextVar(
    "_current_tenant_context", default=None
)


def get_current_tenant_context() -> Optional[TenantRuntimeContext]:
    """Returns the active TenantRuntimeContext for the current async task/turn."""
    return _current_tenant_context.get()


def set_current_tenant_context(ctx: Optional[TenantRuntimeContext]) -> contextvars.Token:
    """Sets the active TenantRuntimeContext for the current async task/turn."""
    return _current_tenant_context.set(ctx)


def is_cloud_runtime_mode() -> bool:
    """Returns True when running in multi-tenant Cloud/serverless runtime mode."""
    mode_env = os.environ.get("VALSTORM_AGENT_MODE", "host").strip().lower()
    sb_env = os.environ.get("VALSTORM_DEFAULT_SANDBOX", "host").strip().lower()
    return mode_env == "cloud" or sb_env in ("cloud", "e2b", "serverless", "azure_sessions", "azure")


def extract_org_id_from_pat(token: str) -> Optional[str]:
    """Extracts the embedded org_id from a Valstorm PAT (`pat_<b64_org>_<secret>` or `vst_pat_<b64_org>_<secret>`)."""
    import base64
    if not token or not isinstance(token, str):
        return None
    raw = token.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if raw.startswith("vst_pat_"):
        body = raw[len("vst_pat_"):]
    elif raw.startswith("pat_"):
        body = raw[len("pat_"):]
    else:
        return None
    parts = body.split("_", 1)
    if not parts or not parts[0]:
        return None
    b64_org = parts[0]
    rem = len(b64_org) % 4
    if rem:
        b64_org += "=" * (4 - rem)
    try:
        decoded = base64.urlsafe_b64decode(b64_org.encode("ascii")).decode("utf-8").strip()
        return decoded or None
    except Exception:
        return None


def set_current_valstorm_auth(
    token: Optional[str],
    base_url: Optional[str],
    org_id: Optional[str] = None,
    user_id: Optional[str] = None,
    is_cloud_mode: Optional[bool] = None,
    has_working_memory_injected: bool = False,
    hipaa_mode: Optional[bool] = None,
    hipaa_config: Optional[Dict[str, Any]] = None,
) -> contextvars.Token:
    """Sets the active scoped Valstorm credentials and TenantRuntimeContext for the current async task/turn."""
    if not token and not base_url:
        _current_tenant_context.set(None)
        return _current_valstorm_auth.set(None)

    effective_url = base_url or os.environ.get("VALSTORM_BASE_URL") or os.environ.get("VALSTORM_API_URL") or "http://localhost:8010/v1"
    resolved_org = org_id
    resolved_user = user_id
    resolved_hipaa_mode = hipaa_mode
    if token and (not resolved_org or not resolved_user or resolved_hipaa_mode is None):
        claims = decode_jwt_payload(token)
        if isinstance(claims, dict) and claims:
            if not resolved_org:
                resolved_org = str(
                    claims.get("organization_id") or claims.get("org_id") or claims.get("org") or ""
                ).strip() or None
            if not resolved_user:
                resolved_user = str(
                    claims.get("user_id") or claims.get("id") or claims.get("sub") or claims.get("user") or ""
                ).strip() or None
            if resolved_hipaa_mode is None and "hipaa_mode" in claims:
                resolved_hipaa_mode = bool(claims.get("hipaa_mode"))
        if not resolved_org:
            resolved_org = extract_org_id_from_pat(token)

    if is_cloud_mode is None:
        resolved_cloud = is_cloud_runtime_mode()
    else:
        resolved_cloud = bool(is_cloud_mode)

    _current_tenant_context.set(
        TenantRuntimeContext(
            token=token,
            base_url=effective_url,
            org_id=resolved_org,
            user_id=resolved_user,
            is_cloud_mode=resolved_cloud,
            has_working_memory_injected=bool(has_working_memory_injected),
            hipaa_mode=bool(resolved_hipaa_mode),
            hipaa_config=dict(hipaa_config or {}) if isinstance(hipaa_config, dict) else {},
        )
    )
    return _current_valstorm_auth.set((token, effective_url) if (token and effective_url) else None)


def get_current_valstorm_auth() -> Optional[Tuple[str, str]]:
    """Gets the active scoped Valstorm credentials for the current async task/turn."""
    return _current_valstorm_auth.get()


def update_current_valstorm_token(new_token: str) -> None:
    """Updates the active scoped ContextVar and TenantRuntimeContext in place after a token refresh."""
    if not new_token or not str(new_token).strip():
        return
    clean_tok = str(new_token).strip()
    scoped = _current_valstorm_auth.get()
    if scoped:
        _, existing_url = scoped
        _current_valstorm_auth.set((clean_tok, existing_url))
    ctx = _current_tenant_context.get()
    if ctx is not None:
        ctx.token = clean_tok

ENV_URL_MAP = {
    "local": "http://localhost:8010/v1",
    "dev": "https://api-dev.valstorm.com/v1",
    "prod": "https://api.valstorm.com/v1",
    "blue": "http://localhost:8011/v1",
    "green": "http://localhost:8021/v1",
}

AUTH_LOG_FILE = Path(__file__).parent.parent / "auth_debug.log"


def log_auth_debug(message: str):
    """Appends timestamped authentication debug logs to auth_debug.log."""
    try:
        now_str = datetime.now(timezone.utc).isoformat()
        with open(AUTH_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{now_str}] {message}\n")
    except Exception:
        pass


def decode_jwt_payload(token: str) -> Dict[str, Any]:
    """Decodes JWT payload without cryptographic verification."""
    import base64
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return {}
        payload_b64 = parts[1]
        padding = len(payload_b64) % 4
        if padding:
            payload_b64 += "=" * (4 - padding)
        payload_bytes = base64.urlsafe_b64decode(payload_b64)
        return json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return {}


def is_jwt_expired(token: str, margin_seconds: int = 60) -> bool:
    """Checks whether token is an expired or nearly-expired JWT."""
    import time
    payload = decode_jwt_payload(token)
    if not payload or "exp" not in payload:
        return False
    try:
        exp = float(payload["exp"])
        return time.time() >= (exp - margin_seconds)
    except (ValueError, TypeError):
        return False


def get_refresh_endpoint(base_url: str) -> str:
    """Computes correct OAuth2 refresh endpoint URL from base_url."""
    clean = (base_url or "http://localhost:8010/v1").rstrip("/")
    # Strip AI gateway suffix (e.g. https://api.valstorm.com/v1/ai -> https://api.valstorm.com/v1)
    if clean.endswith("/v1/ai"):
        clean = clean[:-3]
    elif clean.endswith("/ai"):
        clean = clean[:-3]
    if clean.endswith("/v1"):
        return f"{clean}/oauth2/refresh"
    return f"{clean}/v1/oauth2/refresh"


def save_tokens_to_auth_file(
    auth_file_path: Path,
    access_token: str,
    refresh_token: Optional[str] = None,
) -> bool:
    """Atomically persists refreshed tokens into ~/.valstorm auth profile JSON file or desktop tokens.json."""
    try:
        auth_file_path = Path(auth_file_path)
        creds: Dict[str, Any] = {}
        if auth_file_path.is_file():
            try:
                with open(auth_file_path, "r", encoding="utf-8") as f:
                    content = json.load(f)
                    if isinstance(content, dict):
                        creds = content
            except Exception:
                creds = {}
        
        is_desktop_file = "com.valstorm.app" in str(auth_file_path)
        if is_desktop_file:
            # Tauri's AuthTokens struct uses canonical snake_case with serde alias on camelCase;
            # remove camelCase duplicates to avoid serde duplicate-field errors.
            creds["access_token"] = access_token
            creds.pop("accessToken", None)
            if refresh_token:
                creds["refresh_token"] = refresh_token
                creds.pop("refreshToken", None)
        else:
            creds["access_token"] = access_token
            if refresh_token:
                creds["refresh_token"] = refresh_token

        auth_file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = auth_file_path.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(creds, f, indent=2)
        temp_file.replace(auth_file_path)
        log_auth_debug(f"Saved refreshed tokens back to {auth_file_path}")

        # Also sync to default ~/.valstorm CLI profile if desktop tokens were updated
        try:
            valstorm_cli_default = Path.home() / ".valstorm" / "auth_prod_default.json"
            if is_desktop_file and valstorm_cli_default.exists():
                c_data = {}
                try:
                    c_data = json.loads(valstorm_cli_default.read_text())
                except Exception:
                    pass
                c_data["access_token"] = access_token
                if refresh_token:
                    c_data["refresh_token"] = refresh_token
                valstorm_cli_default.write_text(json.dumps(c_data, indent=2))
        except Exception:
            pass

        return True
    except Exception as e:
        log_auth_debug(f"Failed saving tokens to {auth_file_path}: {e}")
        return False


def refresh_valstorm_tokens_sync(
    base_url: str,
    refresh_token: str,
    auth_file_path: Optional[Path] = None,
    timeout: float = 10.0,
) -> Optional[Tuple[str, str]]:
    """Synchronously refreshes an access token using POST /oauth2/refresh."""
    if not refresh_token:
        return None
    endpoint = get_refresh_endpoint(base_url)
    log_auth_debug(f"Executing sync token refresh via {endpoint}...")
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(endpoint, json={"refresh_token": refresh_token})
            if resp.status_code == 200:
                data = resp.json()
                new_access = data.get("access_token")
                new_refresh = data.get("refresh_token") or refresh_token
                if new_access:
                    if auth_file_path:
                        save_tokens_to_auth_file(auth_file_path, new_access, new_refresh)
                    log_auth_debug(f"Sync token refresh succeeded! New token prefix: {new_access[:10]}...")
                    return new_access, new_refresh
            else:
                log_auth_debug(f"Refresh failed (sync) {resp.status_code}: {resp.text}")
    except Exception as e:
        log_auth_debug(f"Network error during sync token refresh: {e}")
    return None


async def refresh_valstorm_tokens_async(
    base_url: str,
    refresh_token: str,
    auth_file_path: Optional[Path] = None,
    timeout: float = 10.0,
) -> Optional[Tuple[str, str]]:
    """Asynchronously refreshes an access token using POST /oauth2/refresh."""
    if not refresh_token:
        return None
    endpoint = get_refresh_endpoint(base_url)
    log_auth_debug(f"Executing async token refresh via {endpoint}...")
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(endpoint, json={"refresh_token": refresh_token})
            if resp.status_code == 200:
                data = resp.json()
                new_access = data.get("access_token")
                new_refresh = data.get("refresh_token") or refresh_token
                if new_access:
                    if auth_file_path:
                        save_tokens_to_auth_file(auth_file_path, new_access, new_refresh)
                    log_auth_debug(f"Async token refresh succeeded! New token prefix: {new_access[:10]}...")
                    return new_access, new_refresh
            else:
                log_auth_debug(f"Refresh failed (async) {resp.status_code}: {resp.text}")
    except Exception as e:
        log_auth_debug(f"Network error during async token refresh: {e}")
    return None


def _find_workspace_valstorm_config() -> dict:
    """Helper to locate and read valstorm.json by searching parent directories."""
    curr = Path.cwd().resolve()
    for directory in [curr, *curr.parents]:
        config_file = directory / "valstorm.json"
        if config_file.is_file():
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
            except Exception as e:
                log_auth_debug(f"Error reading valstorm.json at {config_file}: {e}")
    return {}


def resolve_valstorm_auth_context(
    override_token: Optional[str] = None,
    env: Optional[str] = None,
    override_base_url: Optional[str] = None,
    profile: Optional[str] = None,
) -> Tuple[str, str, Optional[str], Optional[Path]]:
    """Resolves Valstorm API token, Base URL, Refresh Token, and active Auth File."""
    # Check ContextVar for active async run/turn scoped credentials
    scoped_auth = get_current_valstorm_auth()
    if scoped_auth and not override_token and not override_base_url:
        s_token, s_base_url = scoped_auth
        if s_token:
            clean_url = (s_base_url or "http://localhost:8010/v1").rstrip("/")
            if not clean_url.endswith("/v1"):
                clean_url = f"{clean_url}/v1"
            return s_token, clean_url, None, None

    ws_config = _find_workspace_valstorm_config()
    detected_env = (
        (env.strip() if env and env.strip() else None)
        or os.environ.get("VALSTORM_ENV")
        or ws_config.get("env")
        or "prod"
    ).lower().strip()
    detected_profile = (
        (profile.strip() if profile and profile.strip() else None)
        or os.environ.get("VALSTORM_PROFILE")
        or ws_config.get("profile")
        or "default"
    ).lower().strip()

    # 1. Base URL Resolution
    if override_base_url:
        base_url = override_base_url.rstrip("/")
        if not base_url.endswith("/v1") and "/v1" not in base_url:
            base_url = f"{base_url}/v1"
    elif os.environ.get("VALSTORM_BASE_URL") or os.environ.get("VALSTORM_API_URL"):
        env_base = (os.environ.get("VALSTORM_BASE_URL") or os.environ.get("VALSTORM_API_URL", "")).rstrip("/")
        if not env_base.endswith("/v1") and "/v1" not in env_base:
            env_base = f"{env_base}/v1"
        base_url = env_base
    else:
        base_url = ENV_URL_MAP.get(
            detected_env,
            f"http://localhost:8010/v1" if detected_env == "local" else f"https://api-{detected_env}.valstorm.com/v1",
        )

    log_auth_debug(
        f"--- Resolving Valstorm Credentials (env={detected_env}, profile={detected_profile}, base_url={base_url}) ---"
    )

    token = None
    refresh_token = None
    auth_file_path: Optional[Path] = None
    token_source = None

    # Step 1: Explicit Override Token
    if override_token and override_token.strip():
        token = override_token.strip()
        token_source = "explicit_override_argument"
        log_auth_debug(f"Found token from explicit override argument (length={len(token)})")

    # Step 1b: In Cloud multi-tenant mode, NEVER fall back to pod-level ~/.valstorm/auth*.json,
    # Desktop tokens.json, or environment/KeyStore VALSTORM_TOKEN. Only use explicit override
    # or the active task-scoped ContextVar token.
    active_ctx = get_current_tenant_context()
    cloud_isolation_active = bool(active_ctx and active_ctx.is_cloud_mode) or is_cloud_runtime_mode()
    if not token and cloud_isolation_active:
        scoped_auth = get_current_valstorm_auth()
        if scoped_auth and scoped_auth[0]:
            token = scoped_auth[0].strip()
            if not override_base_url and scoped_auth[1]:
                base_url = scoped_auth[1].rstrip("/")
                if not base_url.endswith("/v1") and "/v1" not in base_url:
                    base_url = f"{base_url}/v1"
            token_source = "scoped_cloud_context"
            log_auth_debug(f"Found token from scoped cloud ContextVar (length={len(token)})")
        else:
            log_auth_debug(
                "Cloud multi-tenant mode active with no request token; refusing pod-level/filesystem fallback."
            )
            return "", base_url, None, None

    # Step 2: Valstorm CLI Auth Profiles (~/.valstorm/auth_{env}_{profile}.json)
    if not token:
        valstorm_dir = Path.home() / ".valstorm"
        candidate_cli_files = [
            valstorm_dir / f"auth_{detected_env}_{detected_profile}.json",
            valstorm_dir / f"auth_{detected_env}_default.json",
            valstorm_dir / f"auth_{detected_env}.json",
            valstorm_dir / "auth_prod_default.json",
            valstorm_dir / "auth_prod.json",
            valstorm_dir / "auth.json",
        ]
        if valstorm_dir.exists():
            for extra_path in sorted(valstorm_dir.glob("auth_*.json")):
                if extra_path not in candidate_cli_files:
                    candidate_cli_files.append(extra_path)

        # Fallback to local desktop app storage (macOS, Linux, Windows)
        desktop_token_candidates = [
            Path.home() / "Library/Application Support/com.valstorm.app/tokens.json",
            Path.home() / "Library/Application Support/com.valstorm.app/tokens_dev.json",
            Path.home() / ".config/com.valstorm.app/tokens.json",
            Path.home() / ".config/com.valstorm.app/tokens_dev.json",
        ]
        app_data_env = os.environ.get("APPDATA")
        if app_data_env:
            desktop_token_candidates.extend([
                Path(app_data_env) / "com.valstorm.app/tokens.json",
                Path(app_data_env) / "com.valstorm.app/tokens_dev.json",
            ])
        for dt_path in desktop_token_candidates:
            if dt_path not in candidate_cli_files:
                candidate_cli_files.append(dt_path)

        for cli_path in candidate_cli_files:
            log_auth_debug(f"Checking CLI auth file: {cli_path} (exists={cli_path.is_file()})")
            if cli_path.is_file():
                try:
                    with open(cli_path, "r", encoding="utf-8") as f:
                        creds = json.load(f)
                        if isinstance(creds, dict):
                            t = (
                                creds.get("access_token")
                                or creds.get("accessToken")
                                or creds.get("token")
                                or creds.get("jwt")
                                or creds.get("pat")
                            )
                            if t and str(t).strip():
                                candidate_tok = str(t).strip()
                                candidate_ref = creds.get("refresh_token") or creds.get("refreshToken")

                                # If token is expired and has no refresh token to heal it, skip to next candidate file
                                if is_jwt_expired(candidate_tok) and not candidate_ref:
                                    log_auth_debug(
                                        f"Token in {cli_path} is expired and has no refresh_token. Skipping..."
                                    )
                                    continue

                                token = candidate_tok
                                refresh_token = candidate_ref
                                auth_file_path = cli_path
                                token_source = str(cli_path)
                                # If env was not explicitly passed, infer base_url from auth file name
                                if not env and not override_base_url:
                                    parts = cli_path.stem.split("_")
                                    if len(parts) >= 2 and parts[1] in ENV_URL_MAP:
                                        base_url = ENV_URL_MAP[parts[1]]

                                # Proactively refresh expired or near-expiry JWT if refresh_token is present
                                if refresh_token and is_jwt_expired(token):
                                    log_auth_debug(
                                        f"Token in {cli_path} is expired (or near expiry). Proactively refreshing via {base_url}..."
                                    )
                                    refreshed = refresh_valstorm_tokens_sync(
                                        base_url=base_url,
                                        refresh_token=refresh_token,
                                        auth_file_path=cli_path,
                                    )
                                    if refreshed:
                                        token, refresh_token = refreshed
                                        log_auth_debug(
                                            f"Proactive refresh succeeded! New access token prefix={token[:10]}..."
                                        )
                                    else:
                                        log_auth_debug(
                                            "Proactive refresh failed; proceeding with existing token."
                                        )

                                log_auth_debug(
                                    f"Successfully loaded token from {cli_path} (length={len(token)}, has_refresh={bool(refresh_token)})"
                                )
                                break
                except Exception as err:
                    log_auth_debug(f"Failed parsing {cli_path}: {err}")

    # Step 3: Direct Environment Variables & .env Files via KeyStore
    if not token:
        log_auth_debug("Checking KeyStore (environment variables, .env, .env.ai.keys)...")
        token = KeyStore.resolve_key("valstorm")
        if token:
            token_source = "KeyStore (.env / environment variable)"
            log_auth_debug(f"Found token via KeyStore (length={len(token)})")

    if not token:
        log_auth_debug("WARNING: No Valstorm authentication token could be resolved from any source.")
    else:
        log_auth_debug(
            f"FINAL AUTH RESOLUTION: Source={token_source}, Base URL={base_url}, Token Prefix={token[:10]}..."
        )

    return token or "", base_url, refresh_token, auth_file_path


def _extract_jwt_user_org(token: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Extracts (user_id, org_id) claims from a JWT if decodable."""
    if not token:
        return None, None
    claims = decode_jwt_payload(token)
    if not isinstance(claims, dict) or not claims:
        return None, None
    uid = claims.get("user_id") or claims.get("id") or claims.get("sub") or claims.get("user")
    oid = claims.get("organization_id") or claims.get("org_id") or claims.get("org")
    return (
        str(uid).strip() if uid else None,
        str(oid).strip() if oid else None,
    )


def _iter_local_auth_candidate_files(
    detected_env: str,
    detected_profile: str,
    prefer_desktop: bool = False,
) -> List[Path]:
    """Builds the ordered list of local CLI and Desktop token files."""
    valstorm_dir = Path.home() / ".valstorm"
    cli_files = [
        valstorm_dir / f"auth_{detected_env}_{detected_profile}.json",
        valstorm_dir / f"auth_{detected_env}_default.json",
        valstorm_dir / f"auth_{detected_env}.json",
        valstorm_dir / "auth_prod_default.json",
        valstorm_dir / "auth_prod.json",
        valstorm_dir / "auth.json",
    ]
    if valstorm_dir.exists():
        for extra_path in sorted(valstorm_dir.glob("auth_*.json")):
            if extra_path not in cli_files:
                cli_files.append(extra_path)

    desktop_files = [
        Path.home() / "Library/Application Support/com.valstorm.app/tokens.json",
        Path.home() / "Library/Application Support/com.valstorm.app/tokens_dev.json",
        Path.home() / ".config/com.valstorm.app/tokens.json",
        Path.home() / ".config/com.valstorm.app/tokens_dev.json",
    ]
    app_data_env = os.environ.get("APPDATA")
    if app_data_env:
        desktop_files.extend([
            Path(app_data_env) / "com.valstorm.app/tokens.json",
            Path(app_data_env) / "com.valstorm.app/tokens_dev.json",
        ])

    ordered = (desktop_files + cli_files) if prefer_desktop else (cli_files + desktop_files)
    deduped: List[Path] = []
    for p in ordered:
        if p not in deduped:
            deduped.append(p)
    return deduped


async def recover_local_valstorm_auth_async(
    failed_token: Optional[str] = None,
    base_url: Optional[str] = None,
    env: Optional[str] = None,
    profile: Optional[str] = None,
) -> Optional[Tuple[str, Optional[str], Optional[Path]]]:
    """Recovers a fresh Valstorm access token in local/host mode when a request-scoped token is expired/401.

    Strictly refuses filesystem access in multi-tenant cloud runtime mode.
    First checks if desktop/CLI storage already holds a newer non-expired JWT for the same user/org
    (e.g. already refreshed by the desktop UI); otherwise exchanges the stored refresh_token via
    POST /v1/oauth2/refresh and updates the active ContextVar token.
    """
    active_ctx = get_current_tenant_context()
    if (active_ctx and active_ctx.is_cloud_mode) or is_cloud_runtime_mode():
        log_auth_debug("recover_local_valstorm_auth_async skipped: cloud multi-tenant isolation active.")
        return None

    ws_config = _find_workspace_valstorm_config()
    detected_env = (
        (env.strip() if env and env.strip() else None)
        or os.environ.get("VALSTORM_ENV")
        or ws_config.get("env")
        or "prod"
    ).lower().strip()
    detected_profile = (
        (profile.strip() if profile and profile.strip() else None)
        or os.environ.get("VALSTORM_PROFILE")
        or ws_config.get("profile")
        or "default"
    ).lower().strip()

    scoped_auth = get_current_valstorm_auth()
    effective_base_url = (
        base_url
        or (scoped_auth[1] if scoped_auth and scoped_auth[1] else None)
        or os.environ.get("VALSTORM_BASE_URL")
        or os.environ.get("VALSTORM_API_URL")
        or ENV_URL_MAP.get(detected_env, "https://api.valstorm.com/v1")
    )

    exp_uid, exp_oid = _extract_jwt_user_org(failed_token)
    if active_ctx:
        exp_uid = exp_uid or active_ctx.user_id
        exp_oid = exp_oid or active_ctx.org_id

    candidates = _iter_local_auth_candidate_files(detected_env, detected_profile, prefer_desktop=True)
    refresh_candidates: List[Tuple[str, str, Path]] = []

    for cand_path in candidates:
        if not cand_path.is_file():
            continue
        try:
            with open(cand_path, "r", encoding="utf-8") as f:
                creds = json.load(f)
            if not isinstance(creds, dict):
                continue
        except Exception:
            continue

        cand_tok = (
            creds.get("access_token")
            or creds.get("accessToken")
            or creds.get("token")
            or creds.get("jwt")
            or creds.get("pat")
        )
        cand_tok = str(cand_tok).strip() if cand_tok and str(cand_tok).strip() else None
        cand_ref = creds.get("refresh_token") or creds.get("refreshToken")
        cand_ref = str(cand_ref).strip() if cand_ref and str(cand_ref).strip() else None

        # Prevent cross-account token bleed locally if both JWTs carry user/org claims
        if cand_tok and (exp_uid or exp_oid):
            c_uid, c_oid = _extract_jwt_user_org(cand_tok)
            if exp_uid and c_uid and c_uid != exp_uid:
                continue
            if exp_oid and c_oid and c_oid != exp_oid:
                continue

        # Pass 1: Disk already has a fresh, non-expired token distinct from the failed one
        if cand_tok and cand_tok != (failed_token or "").strip() and not is_jwt_expired(cand_tok, margin_seconds=60):
            log_auth_debug(f"Recovered already-fresh Valstorm token from {cand_path} (prefix={cand_tok[:10]}...)")
            update_current_valstorm_token(cand_tok)
            return cand_tok, cand_ref, cand_path

        if cand_ref:
            file_base_url = effective_base_url
            if not base_url and not (scoped_auth and scoped_auth[1]):
                parts = cand_path.stem.split("_")
                if len(parts) >= 2 and parts[1] in ENV_URL_MAP:
                    file_base_url = ENV_URL_MAP[parts[1]]
            refresh_candidates.append((file_base_url, cand_ref, cand_path))

    # Pass 2: Exchange stored refresh_token via POST /v1/oauth2/refresh
    for ref_base_url, cand_ref, cand_path in refresh_candidates:
        refreshed = await refresh_valstorm_tokens_async(
            base_url=ref_base_url,
            refresh_token=cand_ref,
            auth_file_path=cand_path,
        )
        if refreshed:
            new_access, new_refresh = refreshed
            update_current_valstorm_token(new_access)
            log_auth_debug(f"Recovered Valstorm token via refresh from {cand_path} (prefix={new_access[:10]}...)")
            return new_access, new_refresh, cand_path

    return None


def resolve_valstorm_credentials(
    override_token: Optional[str] = None,
    env: Optional[str] = None,
    override_base_url: Optional[str] = None,
    profile: Optional[str] = None,
) -> Tuple[str, str]:
    """Convenience 2-tuple resolver returning (access_token, base_url)."""
    token, base_url, _, _ = resolve_valstorm_auth_context(
        override_token=override_token,
        env=env,
        override_base_url=override_base_url,
        profile=profile,
    )
    return token, base_url


class ValstormApiClient:
    """High-performance async HTTP client for Valstorm platform REST API with auto-refresh."""

    def __init__(
        self,
        token: Optional[str] = None,
        base_url: Optional[str] = None,
        env: Optional[str] = None,
        timeout: float = 20.0,
        client: Optional[httpx.AsyncClient] = None,
        refresh_token: Optional[str] = None,
        auth_file_path: Optional[Union[str, Path]] = None,
    ):
        resolved_token, resolved_base_url, refresh_tok, auth_file = resolve_valstorm_auth_context(
            override_token=token,
            env=env,
            override_base_url=base_url,
        )
        self.token = resolved_token
        self.base_url = resolved_base_url.rstrip("/") + "/"
        self.refresh_token = refresh_token or refresh_tok
        self.auth_file_path = auth_file_path or auth_file
        self.timeout = timeout

        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock: Optional[asyncio.Lock] = None
        # Short-TTL per-client schema cache to avoid redundant GET /v1/schema roundtrips
        self._schema_cache: Dict[str, Tuple[float, Any]] = {}
        self._schema_cache_ttl: float = 60.0

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._owns_client = True
            self._client = self._build_http_client()
            try:
                self._client_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._client_loop = None

    def _build_headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "ValstormAgentRuntime/1.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _build_http_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._build_headers(),
            timeout=self.timeout,
        )

    def _get_active_client(self) -> httpx.AsyncClient:
        """Returns the injected client or a loop-bound httpx.AsyncClient.

        Automatically recreates the owned client whenever the running asyncio event loop
        changes (e.g. consecutive sync-bridged calls from execute_code via asyncio.run)
        or the previous client/loop was closed, preventing RuntimeError: Event loop is closed.
        """
        if not self._owns_client:
            return self._client

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        loop_changed = (
            current_loop is not None
            and (
                self._client_loop is not current_loop
                or (self._client_loop is not None and self._client_loop.is_closed())
            )
        )
        if self._client is None or self._client.is_closed or loop_changed:
            self._client = self._build_http_client()
            self._client_loop = current_loop
        return self._client

    def _get_lock(self) -> asyncio.Lock:
        """Returns an asyncio.Lock bound to the currently running event loop."""
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if (
            self._lock is None
            or self._lock_loop is not current_loop
            or (self._lock_loop is not None and self._lock_loop.is_closed())
        ):
            self._lock = asyncio.Lock()
            self._lock_loop = current_loop
        return self._lock

    async def _try_refresh_token(self) -> bool:
        """Attempts to refresh an expired access token using refresh_token or local desktop/CLI auth recovery."""
        if self.refresh_token:
            log_auth_debug("Attempting auto-refresh of access token via POST /oauth2/refresh...")
            tokens = await refresh_valstorm_tokens_async(
                base_url=self.base_url,
                refresh_token=self.refresh_token,
                auth_file_path=self.auth_file_path,
            )
            if tokens:
                self.token, self.refresh_token = tokens
                self._get_active_client().headers["Authorization"] = f"Bearer {self.token}"
                update_current_valstorm_token(self.token)
                log_auth_debug(f"Auto-refresh succeeded! New access token prefix={self.token[:10]}...")
                return True

        recovered = await recover_local_valstorm_auth_async(
            failed_token=self.token,
            base_url=self.base_url,
        )
        if recovered:
            new_tok, new_ref, new_path = recovered
            self.token = new_tok
            if new_ref:
                self.refresh_token = new_ref
            if new_path:
                self.auth_file_path = new_path
            self._get_active_client().headers["Authorization"] = f"Bearer {self.token}"
            log_auth_debug(f"Local auth recovery succeeded! New access token prefix={self.token[:10]}...")
            return True

        log_auth_debug("Cannot auto-refresh token: No refresh_token available and local recovery failed.")
        return False

    async def _attempt_refresh(self, context: str):
        """Internal helper to execute the token refresh logic."""
        log_auth_debug(f"Executing {context} token refresh inside lock.")
        refreshed = await refresh_valstorm_tokens_async(
            base_url=self.base_url,
            refresh_token=self.refresh_token,
            auth_file_path=self.auth_file_path,
        )
        if refreshed:
            self.token = refreshed[0]
            self.refresh_token = refreshed[1]
            self._get_active_client().headers["Authorization"] = f"Bearer {self.token}"
        else:
            self.token = "" # Invalidate the access token to ensure no further attempts
            self.refresh_token = "" # Invalidate the refresh token
            log_auth_debug(f"Failed to refresh Valstorm token during {context}. Refresh token invalid. Cleared tokens.")
            return False

    async def _request_with_retry(self, method: str, endpoint: str, **kwargs) -> httpx.Response:
        """Sends HTTP request and automatically retries with refreshed token on 401."""
        self._ensure_authenticated()
        clean_endpoint = endpoint.lstrip("/")
        if self.base_url.rstrip("/").endswith("/v1") and clean_endpoint.startswith("v1/"):
            clean_endpoint = clean_endpoint[3:]

        # 1. Proactive Token Refresh Check (before sending the request)
        if self.refresh_token and is_jwt_expired(self.token, margin_seconds=60):
            log_auth_debug("Proactive refresh triggered. Token expires in <60s.")
            async with self._get_lock():
                # Re-check inside lock in case another request already refreshed it
                # If still expired/near-expired, refresh it.
                if is_jwt_expired(self.token, margin_seconds=60):
                    await self._try_refresh_token()

        # 2. Execute Request
        client = self._get_active_client()
        resp = await client.request(method, clean_endpoint, **kwargs)

        if resp.status_code == 401:
            log_auth_debug(f"Received 401 on {method} {clean_endpoint}. Triggering auto-refresh flow...")
            refreshed = await self._try_refresh_token()
            if refreshed:
                if "headers" in kwargs:
                    kwargs["headers"]["Authorization"] = f"Bearer {self.token}"
                client = self._get_active_client()
                resp = await client.request(method, clean_endpoint, **kwargs)

        if resp.is_error:
            detail_msg = self._extract_http_error_detail(resp)
            url_str = str(resp.request.url) if resp.request is not None else clean_endpoint
            reason = resp.reason_phrase or "Error"
            msg = f"HTTP {resp.status_code} {reason} on {method.upper()} {url_str}"
            if detail_msg:
                msg = f"{msg}: {detail_msg}"
            if resp.status_code == 403 and "security violation" not in (detail_msg or "").lower():
                msg = (
                    f"{msg} [PERMISSION DENIED: Do NOT retry this endpoint or delegate subagents to retry it; "
                    f"report the missing role/scope directly to the user.]"
                )
            raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)
        return resp

    @staticmethod
    def _extract_http_error_detail(resp: httpx.Response) -> str:
        """Extracts actionable JSON `detail` / `message` / `error` or body snippet from an error response."""
        try:
            body = resp.json()
            if isinstance(body, dict):
                for key in ("detail", "message", "error", "errors"):
                    val = body.get(key)
                    if val:
                        if isinstance(val, str):
                            return val.strip()[:2400]
                        return json.dumps(val, default=str)[:2400]
                return json.dumps(body, default=str)[:2400]
            if isinstance(body, list) and body:
                return json.dumps(body, default=str)[:2400]
        except Exception:
            pass
        try:
            text = (resp.text or "").strip()
            if text:
                return text[:1200]
        except Exception:
            pass
        return ""

    async def close(self):
        """Closes the underlying HTTP client session."""
        if self._owns_client and self._client is not None and not self._client.is_closed:
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None
            if self._client_loop is None or self._client_loop is current_loop:
                await self._client.aclose()
        if self._owns_client:
            self._client_loop = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    def _ensure_authenticated(self):
        if not self.token:
            err_msg = (
                "No Valstorm authentication token found. "
                "Log in via `valstorm login` or set VALSTORM_API_TOKEN in .env."
            )
            log_auth_debug(f"API Call Blocked: {err_msg}")
            raise PermissionError(err_msg)

    # ==========================================
    # 1. SQL Query Engine (/query)
    # ==========================================

    async def sql_query(self, query: str, bypass_cache: bool = False) -> Dict[str, Any]:
        """Executes a SQL query against the Valstorm query engine."""
        payload = {"query": query, "bypass_cache": bypass_cache}
        log_auth_debug(f"Sending POST /query: {query}")
        resp = await self._request_with_retry("POST", "/query", json=payload)
        data = resp.json()
        return {
            "records": data if isinstance(data, list) else data.get("records", []),
            "headers": dict(resp.headers),
        }

    # ==========================================
    # 2. Virtual File Service (/vfs & /v1/search)
    # ==========================================

    async def vfs_get_file(self, file_id: str) -> Dict[str, Any]:
        """Loads file metadata and inline text content or presigned URL in a single roundtrip."""
        endpoint = f"/vfs/file/{file_id}"
        resp = await self._request_with_retry("GET", endpoint)
        return resp.json()

    async def vfs_get_snapshot(self) -> Dict[str, Any]:
        """Fetches full organization VFS hierarchy snapshot (vaults and files)."""
        endpoint = "/vfs/snapshot"
        resp = await self._request_with_retry("GET", endpoint)
        return resp.json()

    async def vfs_delete_item(self, item_id: str) -> Dict[str, Any]:
        """Deletes a file or vault from VFS."""
        endpoint = f"/vfs/{item_id}"
        resp = await self._request_with_retry("DELETE", endpoint)
        return resp.json()

    async def vfs_search(
        self,
        query: str,
        limit: int = 10,
        enable_rag: Optional[bool] = None,
        vault_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Executes hybrid vector + metadata search across workspace files."""
        payload: Dict[str, Any] = {"query": query, "limit": limit}
        if enable_rag is not None:
            payload["enable_rag"] = enable_rag
        if vault_ids:
            payload["vault_ids"] = vault_ids

        endpoint = "/search" if self.base_url.rstrip("/").endswith("/v1") else "/v1/search"
        log_auth_debug(f"Sending POST {endpoint}: {payload}")
        resp = await self._request_with_retry("POST", endpoint, json=payload)
        return resp.json()

    async def vfs_browse_vault(self, vault_id: str = "root", bypass_cache: bool = False) -> Dict[str, Any]:
        """Fetches contents (child vaults and files) of a specific Vault folder."""
        endpoint = f"/vfs/vault/{vault_id}"
        resp = await self._request_with_retry("GET", endpoint, params={"bypass_cache": bypass_cache})
        return resp.json()

    async def vfs_browse_path(self, string_path: str) -> Dict[str, Any]:
        """Resolves a human path (e.g. 'Finance/2026') to vault contents."""
        clean_path = string_path.strip("/")
        endpoint = f"/vfs/path/{clean_path}"
        resp = await self._request_with_retry("GET", endpoint)
        return resp.json()

    async def vfs_get_tree(self, bypass_cache: bool = False) -> Dict[str, Any]:
        """Fetches full vault directory tree accessible to the user."""
        endpoint = "/vfs/tree"
        resp = await self._request_with_retry("GET", endpoint, params={"bypass_cache": bypass_cache})
        return resp.json()

    async def vfs_move_item(
        self,
        item_id: str,
        from_vault_id: Optional[str] = None,
        to_vault_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Moves a file or vault folder to another vault."""
        payload = {
            "item_id": item_id,
            "from_vault_id": from_vault_id,
            "to_vault_id": to_vault_id,
        }
        endpoint = "/vfs/move"
        resp = await self._request_with_retry("POST", endpoint, json=payload)
        return resp.json()

    async def vfs_write_file(
        self,
        name: str,
        content: str,
        vault_id: Optional[str] = None,
        file_id: Optional[str] = None,
        is_public: bool = False,
    ) -> Dict[str, Any]:
        """Creates or updates a document in VFS directly with its text/markdown content."""
        if file_id:
            clean_id = file_id.replace("cloud://", "")
            endpoint = f"/files/{clean_id}/content"
            resp = await self._request_with_retry("POST", endpoint, json={"content": content})
            return resp.json()
        else:
            clean_vault_id = vault_id.replace("cloud://", "") if vault_id else None
            record_payload = {
                "name": name,
                "content": content,
                "is_public": is_public,
            }
            if clean_vault_id:
                record_payload["vaults"] = [clean_vault_id]
            res = await self.records_create("file", [record_payload])
            return res

    # ==========================================
    # 3. Batch Record Mutations (/object/{api_name})
    # ==========================================

    async def records_create(self, api_name: str, records: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Any:
        """Creates one or multiple records in a collection."""
        payload = records if isinstance(records, list) else [records]
        endpoint = f"/object/{api_name}"
        resp = await self._request_with_retry("POST", endpoint, json=payload)
        return resp.json()

    async def records_update(self, api_name: str, records: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Any:
        """Updates one or multiple records in a collection (must include 'id')."""
        payload = records if isinstance(records, list) else [records]
        endpoint = f"/object/{api_name}"
        resp = await self._request_with_retry("PATCH", endpoint, json=payload)
        return resp.json()

    async def records_delete(self, api_name: str, ids: List[str]) -> Dict[str, Any]:
        """Deletes records by ID from a collection."""
        clean_ids = [str(i).strip() for i in (ids or []) if str(i).strip()]
        if not clean_ids:
            return {"status": "success", "deleted_count": 0}
        endpoint = f"/object/{api_name}"
        # Comma-separated ids avoids FastAPI scalar Query truncation when multiple IDs are passed
        resp = await self._request_with_retry("DELETE", endpoint, params={"ids": ",".join(clean_ids)})
        if resp.content:
            try:
                body = resp.json()
                if isinstance(body, dict) and "deleted_count" in body:
                    return body
            except Exception:
                pass
        return {"status": "success", "deleted_count": len(clean_ids), "deleted_ids": clean_ids}

    async def records_hydrate_batch(self, ids: List[str]) -> Dict[str, Any]:
        """Resolves a batch of prefixed IDs (e.g. ['cont_123', 'task_456']) into names and schemas."""
        payload = {"ids": ids}
        resp = await self._request_with_retry("POST", "/object/hydrate-batch", json=payload)
        return resp.json()

    async def get_object_access(self, object_api_name: str) -> Dict[str, Any]:
        """Returns authoritative CRUD object permissions and org-admin status for the authenticated user."""
        clean_name = str(object_api_name or "").strip()
        resp = await self._request_with_retry("GET", f"/permissions/object-access/{clean_name}")
        return resp.json()

    async def preview_email_template(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Renders an email template (live or staged draft) with Mustache merge-field hydration."""
        resp = await self._request_with_retry("POST", "/email-services/preview-template", json=payload)
        return resp.json()

    async def stage_email_template_draft(
        self, template_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Stages a draft inside `email_template.code['draft']` without altering live fields."""
        clean_id = str(template_id or "").strip()
        resp = await self._request_with_retry(
            "POST", f"/email-services/templates/{clean_id}/draft", json=payload
        )
        return resp.json()

    async def commit_email_template_draft(self, template_id: str) -> Dict[str, Any]:
        """Commits a staged email template draft onto live fields and increments `code['version']`."""
        clean_id = str(template_id or "").strip()
        resp = await self._request_with_retry(
            "POST", f"/email-services/templates/{clean_id}/commit-draft"
        )
        return resp.json()

    async def discard_email_template_draft(self, template_id: str) -> Dict[str, Any]:
        """Discards a staged email template draft while preserving live fields and version."""
        clean_id = str(template_id or "").strip()
        resp = await self._request_with_retry(
            "POST", f"/email-services/templates/{clean_id}/discard-draft"
        )
        return resp.json()

    async def preview_sms_template(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Renders an SMS template (live or staged draft) with Mustache hydration and segment metrics."""
        resp = await self._request_with_retry("POST", "/sms-services/preview-template", json=payload)
        return resp.json()

    async def stage_sms_template_draft(
        self, template_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Stages a draft inside `sms_template.code['draft']` without altering live `body`."""
        clean_id = str(template_id or "").strip()
        resp = await self._request_with_retry(
            "POST", f"/sms-services/templates/{clean_id}/draft", json=payload
        )
        return resp.json()

    async def commit_sms_template_draft(self, template_id: str) -> Dict[str, Any]:
        """Commits a staged SMS template draft onto live `body` and increments `code['version']`."""
        clean_id = str(template_id or "").strip()
        resp = await self._request_with_retry(
            "POST", f"/sms-services/templates/{clean_id}/commit-draft"
        )
        return resp.json()

    async def discard_sms_template_draft(self, template_id: str) -> Dict[str, Any]:
        """Discards a staged SMS template draft while preserving live `body` and version."""
        clean_id = str(template_id or "").strip()
        resp = await self._request_with_retry(
            "POST", f"/sms-services/templates/{clean_id}/discard-draft"
        )
        return resp.json()

    async def records_merge(
        self,
        master_id: str,
        duplicate_ids: Union[str, List[str]],
        schema_api_name: Optional[str] = None,
        field_overrides: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Merges one or more duplicate records into master record and re-links related lookup references."""
        selected = [duplicate_ids] if isinstance(duplicate_ids, str) else list(duplicate_ids)
        payload = {
            "master_record": master_id,
            "master_id": master_id,
            "selected_records": selected,
            "duplicate_ids": selected,
            "schema_api_name": schema_api_name or "",
            "field_overrides": field_overrides or {},
        }
        resp = await self._request_with_retry("POST", "/merge", json=payload)
        return resp.json()

    # ==========================================
    # 4. Schema Discovery & Metadata (/schema)
    # ==========================================

    def _schema_cache_key(self, api_name: Optional[str] = None) -> str:
        tctx = get_current_tenant_context()
        scope = (tctx.org_id if tctx else None) or (self.token[:16] if self.token else "anon")
        return f"{scope}:{(api_name or '__all__').strip().lower()}"

    def invalidate_schema_cache(self, api_name: Optional[str] = None) -> None:
        """Clears cached schema entries (specific object or full cache)."""
        if not api_name:
            self._schema_cache.clear()
            return
        target = api_name.strip().lower()
        for k in list(self._schema_cache.keys()):
            if k.endswith(f":{target}") or k.endswith(":__all__"):
                self._schema_cache.pop(k, None)

    def get_cached_schemas(self) -> Optional[Dict[str, Any]]:
        """Returns cached schema map without making a network call if warm and fresh."""
        now = time.monotonic()
        all_key = self._schema_cache_key(None)
        entry = self._schema_cache.get(all_key)
        if entry and (now - entry[0]) < self._schema_cache_ttl:
            data = entry[1]
            if isinstance(data, dict):
                return data
            if isinstance(data, list):
                return {
                    str(s.get("api_name") or "").lower(): s
                    for s in data
                    if isinstance(s, dict) and s.get("api_name")
                }
        # Assemble from individually cached object schemas if any are warm
        prefix = self._schema_cache_key("__sentinel__").rsplit(":", 1)[0] + ":"
        merged: Dict[str, Any] = {}
        for k, (ts, val) in list(self._schema_cache.items()):
            if k.startswith(prefix) and not k.endswith(":__all__") and (now - ts) < self._schema_cache_ttl:
                if isinstance(val, dict):
                    obj_name = str(val.get("api_name") or k.split(":", 1)[1]).lower()
                    merged[obj_name] = val
        return merged or None

    async def schema_get(self, api_name: Optional[str] = None, bypass_cache: bool = False) -> Any:
        """Fetches all schemas or a specific object schema (with 60s TTL cache)."""
        cache_key = self._schema_cache_key(api_name)
        now = time.monotonic()
        if not bypass_cache:
            cached = self._schema_cache.get(cache_key)
            if cached and (now - cached[0]) < self._schema_cache_ttl:
                return cached[1]
            # If asking for a specific object and full schema map is already warm, serve from it
            if api_name:
                all_cached = self._schema_cache.get(self._schema_cache_key(None))
                if all_cached and (now - all_cached[0]) < self._schema_cache_ttl:
                    all_data = all_cached[1]
                    if isinstance(all_data, dict):
                        hit = all_data.get(api_name) or all_data.get(api_name.lower())
                        if isinstance(hit, dict):
                            return hit

        if api_name:
            endpoint = f"/schema/{api_name}"
        else:
            endpoint = "/schema"
        resp = await self._request_with_retry("GET", endpoint)
        data = resp.json()
        self._schema_cache[cache_key] = (now, data)
        return data

    async def schema_create(self, data: Dict[str, Any]) -> Any:
        """Creates a new custom object schema."""
        resp = await self._request_with_retry("POST", "/schema", json=data)
        self.invalidate_schema_cache()
        return resp.json()

    async def schema_update(self, data: Dict[str, Any]) -> Any:
        """Updates an existing object schema."""
        resp = await self._request_with_retry("PATCH", "/schema", json=data)
        self.invalidate_schema_cache()
        return resp.json()

    async def schema_create_field(self, data: Dict[str, Any]) -> Any:
        """Creates a field in an object schema."""
        resp = await self._request_with_retry("POST", "/schema/field", json=data)
        self.invalidate_schema_cache()
        return resp.json()

    async def schema_delete(self, schema_id: str) -> Any:
        """Deletes a custom object schema."""
        resp = await self._request_with_retry("DELETE", f"/schema/{schema_id}")
        self.invalidate_schema_cache()
        return resp.json()

    # ==========================================
    # 4.5 Automation, Dynamic Functions & Logs
    # ==========================================

    async def function_list(self) -> List[Dict[str, Any]]:
        """Queries callable custom functions stored in the organization."""
        res = await self.sql_query("SELECT id, name, file_name, description FROM function")
        return res.get("records", [])

    async def function_call(
        self,
        function_name: Optional[str] = None,
        function_id: Optional[str] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Executes a custom or system function on the backend platform."""
        payload: Dict[str, Any] = {"inputs": inputs or {}}
        if function_name:
            payload["function_name"] = function_name
        if function_id:
            payload["function_id"] = function_id
        resp = await self._request_with_retry("POST", "/automation/function", json=payload)
        return resp.json()

    async def function_validate(
        self,
        code: str,
        function_name: Optional[str] = "test_function",
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Dry-runs and validates custom Python function code through AST security checks."""
        payload = {
            "code": code,
            "function_name": function_name or "test_function",
            "inputs": inputs or {},
        }
        resp = await self._request_with_retry("POST", "/automation/function/validate", json=payload)
        return resp.json()

    async def get_execution_logs(
        self,
        target_id: Optional[str] = None,
        status: Optional[str] = None,
        log_type: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Queries recent execution log entries."""
        clauses = []
        if target_id:
            clauses.append(f"target_id = '{target_id}'")
        if status:
            clauses.append(f"status = '{status}'")
        if log_type:
            clauses.append(f"type = '{log_type}'")

        where_clause = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT id, name, type, target_id, target_name, status, duration_ms, error_message, created_date FROM log{where_clause} ORDER BY created_date DESC LIMIT {limit}"
        res = await self.sql_query(query=query)
        return res.get("records", [])

    async def get_log_detail(self, log_id: str) -> Dict[str, Any]:
        """Fetches decompressed inputs, outputs, and stack traces for a log record."""
        clean_id = log_id.strip()
        resp = await self._request_with_retry("GET", f"/records/log/{clean_id}/details")
        return resp.json()

    # ==========================================
    # 4. Analytics, Reports & List Filters
    # ==========================================

    async def analytics_compute(
        self,
        query: str,
        chart_type: str = "Bar",
        field: Optional[List[Dict[str, Any]]] = None,
        x: Optional[List[Dict[str, Any]]] = None,
        y: Optional[List[Dict[str, Any]]] = None,
        aggregate: str = "count",
        group_by_date_time: Optional[str] = None,
        bypass_cache: bool = False,
        object_api_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes server-side PostgreSQL analytical aggregation via POST /v2/analytics/query."""
        def _first_field_name(entries: Optional[List[Dict[str, Any]]]) -> Optional[str]:
            if not entries:
                return None
            first = entries[0]
            if isinstance(first, str):
                return first.strip() or None
            if isinstance(first, dict):
                return (first.get("key") or first.get("api_name") or first.get("field") or "").strip() or None
            return None

        x_field = _first_field_name(x)
        field_name = _first_field_name(field)
        y_field = _first_field_name(y)
        if not x_field and field_name and chart_type.strip().lower() in ("pie", "donut", "funnel"):
            x_field = field_name
        elif not y_field and field_name:
            y_field = field_name

        resolved_source = (object_api_name or "").strip()
        if not resolved_source and query:
            m = re.search(r"\bFROM\s+([a-zA-Z0-9_]+)", query, re.IGNORECASE)
            if m:
                resolved_source = m.group(1)

        v2_query, _ = self._build_v2_report_specs(
            title=f"{aggregate.title()} Analysis",
            object_api_name=resolved_source,
            sql_query=query,
            chart_type=chart_type,
            x_field=x_field,
            y_field=y_field,
            aggregation=aggregate,
            group_by_time=group_by_date_time,
        )
        if not v2_query.get("source") and query:
            v2_query["base_sql"] = query.strip()
        if bypass_cache:
            v2_query["bypass_cache"] = True

        return await self.analytics_query_v2(v2_query)

    async def create_list_filter(
        self,
        name: str,
        object_api_name: str,
        sql_query: str,
        display_fields: Optional[List[str]] = None,
        is_pinned: bool = False,
        is_default: bool = False,
        app_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates and persists a list_filter record for DataGrid and Kanban views."""
        schema_info = await self.schema_get(object_api_name)
        schema_id = schema_info.get("id") or object_api_name
        
        # Auto-resolve display fields if none provided
        resolved_display_fields = display_fields
        if not resolved_display_fields:
            props = schema_info.get("properties", {})
            resolved_display_fields = [
                k for k in ["name", "status", "stage", "amount", "loan_amount", "email", "phone", "owner", "created_date"]
                if k in props
            ]
            if not resolved_display_fields:
                resolved_display_fields = list(props.keys())[:6]

        # Align payload to actual Open Valstorm `list_filter` schema columns
        # (list_fields, table_columns, settings — NOT legacy display_fields/pinned/is_default/app)
        settings: Dict[str, Any] = {
            "pinned": bool(is_pinned),
            "is_default": bool(is_default),
        }
        if app_id:
            settings["app_id"] = app_id

        record_payload = {
            "name": name,
            "object": schema_id,
            "query": sql_query,
            "list_fields": resolved_display_fields,
            "table_columns": [{"field": f} for f in resolved_display_fields],
            "settings": settings,
        }

        return await self.records_create("list_filter", [record_payload])

    @staticmethod
    def _build_chart_settings(
        title: str,
        chart_type: str = "Bar",
        x_field: Optional[str] = None,
        y_field: Optional[str] = None,
        aggregation: str = "Count",
        group_by_time: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Builds a complete chart_settings dictionary matching @monorepo/charts baseSettings."""
        color_wheel = [
            "#FFB6C1", "#f68877", "#f6a577", "#f6b177", "#f6c377",
            "#f6dc77", "#f6f477", "#dff677", "#c6f677", "#a2f677",
            "#86f677", "#77f689", "#77f6ab", "#77f6c6", "#77f6df",
            "#77f1f6", "#77e5f6", "#77caf6", "#77b1f6", "#7799f6",
            "#7780f6", "#9377f6", "#ba77f6", "#d677f6", "#ee77f6",
            "#f677df", "#f677ab",
        ]
        x_key = (x_field or "created_date").strip()
        y_key = (y_field or x_field or "name").strip()
        field_key = (x_field or y_field or "name").strip()
        agg_norm = (aggregation or "Count").strip().title()
        dt_group = group_by_time or "Month"

        x_entry: Dict[str, Any] = {
            "key": x_key,
            "label": x_key.replace("_", " ").title(),
        }
        if group_by_time:
            x_entry["groupByDateTime"] = group_by_time

        y_entry: Dict[str, Any] = {
            "key": y_key,
            "label": y_key.replace("_", " ").title(),
            "aggregate": agg_norm,
        }
        if agg_norm.lower() == "cumulative":
            y_entry["cumulative"] = True

        field_entry: Dict[str, Any] = {
            "key": field_key,
            "label": field_key.replace("_", " ").title(),
            "aggregate": "Count" if agg_norm == "Value" else agg_norm,
        }
        if group_by_time:
            field_entry["groupByDateTime"] = group_by_time

        return {
            "chartType": chart_type,
            "title": title,
            "xLabel": x_key.replace("_", " ").title() if x_field else "",
            "yLabel": y_key.replace("_", " ").title() if y_field else "",
            "x": [x_entry],
            "y": [y_entry],
            "field": [field_entry],
            "plots": [],
            "xAxisType": "auto",
            "yAxisType": "auto",
            "mainToggle": True,
            "barValues": True,
            "barColors": False,
            "labels": True,
            "xAxisInvert": False,
            "yAxisInvert": False,
            "linesH": True,
            "linesV": True,
            "averageLine": False,
            "colorWheel": color_wheel,
            "aggregate": agg_norm,
            "summarizeBy": agg_norm.lower(),
            "groupByDateTime": dt_group,
            "guageLowSeg": {"value": 20, "color": "#FF0000"},
            "guageMidSeg": {"value": 40, "color": "#FFFF00"},
            "guageHighSeg": {"value": 60, "color": "#00FF00"},
        }

    @staticmethod
    def _build_report_query_config(sql_query: str, object_api_name: str) -> Dict[str, Any]:
        """Builds a report query dictionary compatible with both Dashboard.tsx and ReportPageSQL.tsx."""
        clean_sql = sql_query.strip()
        return {
            "sql_query": clean_sql,
            "query": clean_sql,
            "query_mode": "Custom SQL",
            "ui_configuration": {
                "select": ["*"],
                "from": object_api_name,
                "where": {"logical_operator": "AND", "rules": []},
                "order_by": [],
                "limit": 10000,
                "offset": 0,
            },
        }

    @staticmethod
    def _build_v2_report_specs(
        *,
        title: str,
        object_api_name: str,
        sql_query: str,
        chart_type: str = "Bar",
        x_field: Optional[str] = None,
        y_field: Optional[str] = None,
        aggregation: str = "Count",
        group_by_time: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Builds native Analytics V2 (`v2_query`, `v2_spec`) payloads matching POST /v2/analytics/query."""
        type_map = {
            "bar": "bar",
            "stacked_bar": "stacked_bar",
            "percent_bar": "percent_bar",
            "horizontalbar": "horizontal_bar",
            "horizontal_bar": "horizontal_bar",
            "line": "line",
            "area": "area",
            "combo": "combo",
            "pie": "pie",
            "donut": "donut",
            "funnel": "funnel",
            "metric": "kpi",
            "kpi": "kpi",
            "guage": "gauge",
            "gauge": "gauge",
            "scatter": "scatter",
            "table": "table",
        }
        agg_map = {
            "count": "count",
            "count distinct": "count_distinct",
            "count_distinct": "count_distinct",
            "sum": "sum",
            "average": "avg",
            "avg": "avg",
            "min": "min",
            "max": "max",
            "median": "median",
            "p95": "p95",
        }
        grain_map = {
            "hour": "hour",
            "day": "day",
            "week": "week",
            "month": "month",
            "quarter": "quarter",
            "year": "year",
        }

        v2_type = type_map.get(chart_type.strip().lower(), "bar")
        agg_norm = aggregation.strip().lower()
        is_cumulative = agg_norm == "cumulative"
        is_value_split = agg_norm == "value"
        if is_cumulative:
            v2_agg = "sum" if (y_field and y_field.lower() not in ("id", "name")) else "count"
        elif is_value_split:
            v2_agg = "count"
        else:
            v2_agg = agg_map.get(agg_norm, "count")
        v2_grain = grain_map.get((group_by_time or "").strip().lower())

        dimensions: List[Dict[str, Any]] = []
        if v2_type not in ("kpi", "gauge") and x_field:
            dim_entry: Dict[str, Any] = {"field": x_field}
            if v2_grain:
                dim_entry["time_grain"] = v2_grain
                dim_entry["fill_gaps"] = True
            dimensions.append(dim_entry)
            if is_value_split and y_field and y_field != x_field:
                dimensions.append({"field": y_field})

        measure_entry: Dict[str, Any] = {
            "agg": v2_agg,
            "alias": f"{v2_agg}_{y_field}" if (y_field and not is_value_split) else v2_agg,
            "label": title if v2_type in ("kpi", "gauge") else ("Count" if is_value_split else (y_field or "Count")),
        }
        if y_field and v2_agg != "count":
            measure_entry["field"] = y_field
        if is_cumulative:
            measure_entry["window"] = "cumulative"

        clean_sql = (sql_query or "").strip()
        has_custom_clauses = bool(re.search(r"\b(WHERE|JOIN)\b", clean_sql, re.IGNORECASE))
        v2_query: Dict[str, Any] = {
            "source": object_api_name,
            "dimensions": dimensions,
            "measures": [measure_entry],
            "limit": 500,
        }
        if has_custom_clauses and clean_sql:
            v2_query["base_sql"] = clean_sql

        v2_spec: Dict[str, Any] = {
            "version": 2,
            "type": v2_type,
            "title": title,
            "paletteName": "valstorm",
            "showGrid": True,
        }
        return v2_query, v2_spec

    async def analytics_query_v2(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Executes a single-pass analytical query against POST /v2/analytics/query."""
        root_url = self.base_url.rstrip("/")
        if root_url.endswith("/v1"):
            root_url = root_url[:-3]
        v2_endpoint = f"{root_url}/v2/analytics/query"
        resp = await self._request_with_retry("POST", v2_endpoint, json=payload)
        return resp.json()

    async def generate_report(
        self,
        name: str,
        object_api_name: str,
        sql_query: str,
        chart_type: str = "Bar",
        x_field: Optional[str] = None,
        y_field: Optional[str] = None,
        aggregation: str = "Count",
        group_by_time: Optional[str] = None,
        app_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates and persists a report record with native V2 (`v2_query`, `v2_spec`) and V1 compatibility."""
        schema_info = await self.schema_get(object_api_name)
        schema_id = (schema_info.get("id") if isinstance(schema_info, dict) else None) or object_api_name

        chart_settings = self._build_chart_settings(
            title=name,
            chart_type=chart_type,
            x_field=x_field,
            y_field=y_field,
            aggregation=aggregation,
            group_by_time=group_by_time,
        )
        query_config = self._build_report_query_config(sql_query=sql_query, object_api_name=object_api_name)
        v2_query, v2_spec = self._build_v2_report_specs(
            title=name,
            object_api_name=object_api_name,
            sql_query=sql_query,
            chart_type=chart_type,
            x_field=x_field,
            y_field=y_field,
            aggregation=aggregation,
            group_by_time=group_by_time,
        )
        query_config["version"] = 2
        query_config["v2_query"] = v2_query
        chart_settings["version"] = 2
        chart_settings["v2_spec"] = v2_spec

        report_payload = {
            "name": name,
            "object": schema_id,
            "query": query_config,
            "chart_settings": chart_settings,
            "standard": False,
        }

        return await self.records_create("report", [report_payload])

    async def generate_dashboard(
        self,
        name: str,
        widgets: List[Dict[str, Any]],
        app_id: Optional[str] = None,
        dashboard_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates (or updates) a native Valstorm dashboard record and its underlying report widgets.

        Automatically packs widgets onto the 12-column responsive grid (react-grid-layout)
        and links each tile to a persisted report record or VFS file.
        """
        schema_cache: Dict[str, str] = {}
        layout: List[Dict[str, Any]] = []
        layout_items: List[Dict[str, Any]] = []
        v2_widgets: List[Dict[str, Any]] = []
        created_reports: List[Dict[str, Any]] = []

        cur_x = 0
        cur_y = 0
        row_max_h = 0

        for idx, w_cfg in enumerate(widgets or []):
            if not isinstance(w_cfg, dict):
                continue

            chart_type = str(w_cfg.get("chart_type") or w_cfg.get("chartType") or "Bar").strip()
            size_preset = str(w_cfg.get("size") or "").strip().lower()

            if size_preset in ("kpi", "metric", "small", "quarter") or (
                not size_preset and chart_type.lower() in ("metric", "guage", "gauge")
            ):
                default_w, default_h = 3, 3
            elif size_preset in ("third", "medium"):
                default_w, default_h = 4, 5
            elif size_preset in ("full", "wide", "banner"):
                default_w, default_h = 12, 6
            else:
                default_w, default_h = 6, 6

            w = max(1, min(12, int(w_cfg.get("w") or default_w)))
            h = max(1, int(w_cfg.get("h") or default_h))

            if w_cfg.get("x") is not None and w_cfg.get("y") is not None:
                x = max(0, min(11, int(w_cfg["x"])))
                y = max(0, int(w_cfg["y"]))
                cur_x = 0 if (x + w) >= 12 else (x + w)
                cur_y = y + (h if (x + w) >= 12 else 0)
                row_max_h = max(row_max_h, h)
            else:
                if cur_x + w > 12:
                    cur_x = 0
                    cur_y += row_max_h
                    row_max_h = 0
                x = cur_x
                y = cur_y
                cur_x += w
                row_max_h = max(row_max_h, h)

            item_key = str(w_cfg.get("i") or f"c-{idx}")
            layout.append({
                "i": item_key,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "moved": False,
                "static": False,
            })

            # Case 1: VFS File Widget (e.g. SVG / custom card)
            if w_cfg.get("file_id") or str(w_cfg.get("object") or "").lower() == "file":
                file_id = str(w_cfg.get("file_id") or w_cfg.get("id") or "").replace("cloud://", "").strip()
                component = {
                    "id": file_id,
                    "object": "File",
                    "dashboardId": f"dash_file_{uuid.uuid4().hex[:12]}",
                }
                layout_items.append({"i": item_key, "component": component})
                continue

            # Case 2: Existing or Inline Report Widget
            report_id = str(w_cfg.get("report_id") or w_cfg.get("id") or "").strip()
            widget_title = str(w_cfg.get("title") or w_cfg.get("name") or f"Widget {idx + 1}").strip()
            sql_query = str(
                w_cfg.get("sql_query")
                or (w_cfg.get("query", {}).get("sql_query") if isinstance(w_cfg.get("query"), dict) else w_cfg.get("query"))
                or ""
            ).strip()
            object_api_name = str(w_cfg.get("object_api_name") or w_cfg.get("object") or "").strip()

            existing_report: Optional[Dict[str, Any]] = None
            if report_id and not sql_query:
                try:
                    q_res = await self.sql_query(f"SELECT * FROM report WHERE id = '{report_id}' LIMIT 1")
                    recs = q_res.get("records", []) if isinstance(q_res, dict) else q_res
                    if isinstance(recs, list) and recs:
                        existing_report = recs[0]
                except Exception:
                    existing_report = None

            if existing_report:
                rep_obj = existing_report.get("object")
                schema_id = rep_obj.get("id") if isinstance(rep_obj, dict) else str(rep_obj or "")
                rep_query = existing_report.get("query") or {}
                if isinstance(rep_query, dict):
                    sql_str = rep_query.get("sql_query") or rep_query.get("query") or ""
                    query_config = {
                        **rep_query,
                        "sql_query": sql_str,
                        "query": sql_str,
                    }
                else:
                    query_config = self._build_report_query_config(str(rep_query), object_api_name or "lead")
                chart_settings = dict(existing_report.get("chart_settings") or {})
                if w_cfg.get("title") or w_cfg.get("name"):
                    chart_settings["title"] = widget_title
                    chart_settings["labels"] = True
            else:
                if not object_api_name and sql_query:
                    m = re.search(r"FROM\s+(\w+)", sql_query, re.IGNORECASE)
                    if m:
                        object_api_name = m.group(1)
                if not object_api_name:
                    object_api_name = "lead"
                if not sql_query:
                    sql_query = f"SELECT * FROM {object_api_name} LIMIT 10000"

                if object_api_name.startswith("obj_"):
                    schema_id = object_api_name
                elif object_api_name in schema_cache:
                    schema_id = schema_cache[object_api_name]
                else:
                    schema_info = await self.schema_get(object_api_name)
                    schema_id = (
                        (schema_info.get("id") if isinstance(schema_info, dict) else None)
                        or object_api_name
                    )
                    schema_cache[object_api_name] = schema_id

                x_field = w_cfg.get("x_field") or w_cfg.get("x")
                if isinstance(x_field, list) and x_field and isinstance(x_field[0], dict):
                    x_field = x_field[0].get("key")
                y_field = w_cfg.get("y_field") or w_cfg.get("y")
                if isinstance(y_field, list) and y_field and isinstance(y_field[0], dict):
                    y_field = y_field[0].get("key")
                aggregation = str(w_cfg.get("aggregation") or w_cfg.get("aggregate") or "Count").strip()
                group_by_time = w_cfg.get("group_by_time") or w_cfg.get("groupByDateTime")

                chart_settings = self._build_chart_settings(
                    title=widget_title,
                    chart_type=chart_type,
                    x_field=str(x_field).strip() if x_field else None,
                    y_field=str(y_field).strip() if y_field else None,
                    aggregation=aggregation,
                    group_by_time=str(group_by_time).strip() if group_by_time else None,
                )
                query_config = self._build_report_query_config(
                    sql_query=sql_query,
                    object_api_name=object_api_name,
                )
                v2_query, v2_spec = self._build_v2_report_specs(
                    title=widget_title,
                    object_api_name=object_api_name,
                    sql_query=sql_query,
                    chart_type=chart_type,
                    x_field=str(x_field).strip() if x_field else None,
                    y_field=str(y_field).strip() if y_field else None,
                    aggregation=aggregation,
                    group_by_time=str(group_by_time).strip() if group_by_time else None,
                )
                query_config["version"] = 2
                query_config["v2_query"] = v2_query
                chart_settings["version"] = 2
                chart_settings["v2_spec"] = v2_spec

                if not report_id:
                    report_payload: Dict[str, Any] = {
                        "name": widget_title,
                        "object": schema_id,
                        "query": query_config,
                        "chart_settings": chart_settings,
                        "standard": False,
                    }
                    rep_res = await self.records_create("report", [report_payload])
                    if isinstance(rep_res, list) and rep_res and isinstance(rep_res[0], dict):
                        report_id = str(rep_res[0].get("id") or "")
                    elif isinstance(rep_res, dict):
                        report_id = str(rep_res.get("id") or "")
                    if report_id:
                        created_reports.append({"id": report_id, "name": widget_title})

            component = {
                "id": report_id,
                "dashboardId": str(w_cfg.get("dashboardId") or f"dash_widget_{uuid.uuid4().hex[:12]}"),
                "object": schema_id,
                "schema": schema_id,
                "settings": chart_settings,
                "query": query_config,
                "v2_linked_report_id": report_id or None,
            }
            layout_items.append({"i": item_key, "component": component})
            v2_widgets.append(
                {
                    "id": item_key,
                    "title": widget_title,
                    "kind": "linked_report" if report_id else "inline_chart",
                    **(
                        {"reportId": report_id}
                        if report_id
                        else {
                            "query": query_config.get("v2_query"),
                            "spec": chart_settings.get("v2_spec"),
                        }
                    ),
                    "enableCrossFilter": True,
                    "filterBindings": {"gf_date": "created_date"},
                    "layout": {"x": x, "y": y, "w": w, "h": max(2, min(h, 6))},
                }
            )

        v2_dashboard_config: Dict[str, Any] = {
            "version": 2,
            "name": name,
            "globalFilters": [{"id": "gf_date", "label": "Date Range", "type": "date_range"}],
            "widgets": v2_widgets,
        }
        dashboard_payload: Dict[str, Any] = {
            "name": name,
            "layout": layout,
            "layout_items": [{"i": "__v2_config__", "v2_config": v2_dashboard_config}, *layout_items],
        }

        if dashboard_id:
            dashboard_payload["id"] = dashboard_id.strip()
            dash_res = await self.records_update("dashboard", [dashboard_payload])
        else:
            dash_res = await self.records_create("dashboard", [dashboard_payload])

        dash_record = dash_res[0] if isinstance(dash_res, list) and dash_res else dash_res
        resolved_dash_id = (
            dash_record.get("id") if isinstance(dash_record, dict) else dashboard_id
        )
        return {
            "id": resolved_dash_id,
            "name": name,
            "url": f"/view/dashboard/record/{resolved_dash_id}/standard" if resolved_dash_id else None,
            "widgets_count": len(layout_items),
            "reports_created": created_reports,
            "dashboard": dash_record,
        }

    # ==========================================
    # 5. Scheduling, Cron Loops & Drip Cadences
    # ==========================================

    async def create_scheduled_task(
        self,
        name: str,
        target_type: str,
        target_id: str,
        run_at_utc: Optional[str] = None,
        cron_expression: Optional[str] = None,
        payload_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Creates either a one-off scheduled_item or a recurring schedule_trigger_setting."""
        if cron_expression:
            # Recurring cron loop
            record_payload = {
                "name": name,
                "cron_schedule": cron_expression.strip(),
                "active": True,
                "data": payload_data or {},
            }
            if target_type.lower() == "function":
                record_payload["function"] = target_id
            else:
                record_payload["automation"] = target_id
            return await self.records_create("schedule_trigger_setting", [record_payload])
        else:
            # One-off future task
            record_payload = {
                "name": name,
                "run_date_time": run_at_utc or datetime.now(timezone.utc).isoformat(),
                "status": "Queued",
                "data": payload_data or {},
            }
            if target_type.lower() == "function":
                record_payload["function"] = target_id
            else:
                record_payload["automation"] = target_id
            return await self.records_create("scheduled_item", [record_payload])

    async def create_drip_cadence(
        self,
        name: str,
        target_schema: str,
        steps: List[Dict[str, Any]],
        exit_conditions: Optional[Dict[str, Any]] = None,
        target_type: str = "automation",
        target_id: Optional[str] = None,
        app_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates and persists a drip_definition blueprint."""
        schema_info = await self.schema_get(target_schema)
        schema_id = schema_info.get("id") or target_schema

        record_payload: Dict[str, Any] = {
            "name": name,
            "target_schema": schema_id,
            "step_configuration": steps,
            "exit_condition": exit_conditions or {},
            "active": True,
        }
        if target_id:
            if target_type.lower() == "function":
                record_payload["function"] = target_id
            else:
                record_payload["automation"] = target_id
        if app_id:
            record_payload["app"] = app_id

        return await self.records_create("drip_definition", [record_payload])

    async def enroll_in_drip(
        self,
        drip_definition_id: str,
        target_record_id: str,
        target_schema: str,
        start_date_time_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Enrolls a record into an active drip campaign."""
        record_payload = {
            "name": f"Drip Enrollment: {target_record_id}",
            "drip_definition": drip_definition_id,
            "target_record": {
                "id": target_record_id,
                "schema": target_schema,
            },
            "status": "Active",
            "current_step": 1,
            "start_date_time": start_date_time_utc or datetime.now(timezone.utc).isoformat(),
        }
        return await self.records_create("drip_enrollment", [record_payload])

    # ==========================================
    # 5b. Telephony & SMS Communications (/twilio/*)
    # ==========================================

    async def send_sms(
        self,
        message: str,
        to_phone: Optional[str] = None,
        contact_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        from_number: Optional[str] = None,
        file_id: Optional[str] = None,
        is_group: bool = False,
    ) -> Dict[str, Any]:
        """Sends an SMS or MMS message via the unified TwilioContext with self-healing conversations."""
        payload = {
            "message": message,
            "to_phone": to_phone,
            "contact_id": contact_id,
            "conversation_id": conversation_id,
            "from_number": from_number,
            "file_id": file_id,
            "is_group": is_group,
        }
        resp = await self._request_with_retry("POST", "/twilio/sms/send", json=payload)
        return resp.json()

    # ==========================================
    # 6. Slack Integration (/slack/*)
    # ==========================================

    async def slack_post_message(
        self,
        channel: str,
        text: Optional[str] = None,
        blocks: Optional[List[Dict[str, Any]]] = None,
        thread_ts: Optional[str] = None,
        as_user: bool = False,
        mrkdwn: bool = True,
    ) -> Dict[str, Any]:
        """Posts a message or Block Kit payload to a Slack channel or thread via chat.postMessage."""
        payload: Dict[str, Any] = {
            "channel": channel,
            "as_user": as_user,
            "mrkdwn": mrkdwn,
        }
        if text:
            payload["text"] = text
        if blocks:
            payload["blocks"] = blocks
        if thread_ts:
            payload["thread_ts"] = thread_ts
        resp = await self._request_with_retry("POST", "/slack/chat/post", json=payload)
        return resp.json()

    async def slack_update_message(
        self,
        channel: str,
        ts: str,
        text: Optional[str] = None,
        blocks: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Updates an existing Slack message via chat.update."""
        payload: Dict[str, Any] = {"channel": channel, "ts": ts}
        if text:
            payload["text"] = text
        if blocks:
            payload["blocks"] = blocks
        resp = await self._request_with_retry("POST", "/slack/chat/update", json=payload)
        return resp.json()

    async def slack_delete_message(self, channel: str, ts: str, as_user: bool = False) -> Dict[str, Any]:
        """Deletes a Slack message via chat.delete."""
        payload = {"channel": channel, "ts": ts, "as_user": as_user}
        resp = await self._request_with_retry("POST", "/slack/chat/delete", json=payload)
        return resp.json()

    async def slack_list_channels(
        self,
        types: str = "public_channel,private_channel",
        cursor: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """Lists channels in the connected Slack workspace via conversations.list."""
        params: Dict[str, Any] = {"types": types, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        resp = await self._request_with_retry("GET", "/slack/channels", params=params)
        return resp.json()

    async def slack_get_channel_history(
        self,
        channel: str,
        limit: int = 50,
        latest: Optional[str] = None,
        oldest: Optional[str] = None,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetches recent conversation history (or a thread) from a channel via conversations.history."""
        params: Dict[str, Any] = {"channel": channel, "limit": limit}
        if latest:
            params["latest"] = latest
        if oldest:
            params["oldest"] = oldest
        if cursor:
            params["cursor"] = cursor
        resp = await self._request_with_retry("GET", "/slack/chat/history", params=params)
        return resp.json()

    async def slack_list_users(self, cursor: Optional[str] = None, limit: int = 100) -> Dict[str, Any]:
        """Lists members of the connected Slack workspace via users.list."""
        params: Dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        resp = await self._request_with_retry("GET", "/slack/users", params=params)
        return resp.json()

    async def slack_get_user_profile(self, user_id: str) -> Dict[str, Any]:
        """Retrieves a specific Slack user's profile via users.profile.get."""
        resp = await self._request_with_retry("GET", f"/slack/users/{user_id}/profile")
        return resp.json()

    async def slack_add_reaction(self, channel: str, timestamp: str, name: str) -> Dict[str, Any]:
        """Adds an emoji reaction to a Slack message via reactions.add."""
        payload = {"channel": channel, "timestamp": timestamp, "name": name}
        resp = await self._request_with_retry("POST", "/slack/reactions/add", json=payload)
        return resp.json()

    async def slack_get_auth_status(self) -> Dict[str, Any]:
        """Returns current Slack integration connection status and workspace metadata."""
        resp = await self._request_with_retry("GET", "/slack/auth/status")
        return resp.json()

    async def list_platform_methods(
        self,
        query: Optional[str] = None,
        namespace: Optional[str] = None,
        limit: Optional[int] = 25,
    ) -> Dict[str, Any]:
        """Lists or searches server-side PlatformContext & plugin RPC methods via GET /platform/methods."""
        params: Dict[str, Any] = {}
        if query is not None and str(query).strip():
            params["q"] = str(query).strip()
        if namespace is not None and str(namespace).strip():
            params["namespace"] = str(namespace).strip()
        if limit is not None:
            params["limit"] = max(1, min(int(limit), 200))
        resp = await self._request_with_retry("GET", "/platform/methods", params=params or None)
        data = resp.json()
        if isinstance(data, dict):
            return data
        if isinstance(data, list):
            return {"methods": data, "count": len(data)}
        return {"methods": [], "count": 0}

    async def invoke_platform_method(self, target: str, *args: Any, **kwargs: Any) -> Any:
        """Invokes a server-side PlatformContext method via POST /platform/invoke/{target}."""
        clean_target = target.strip().strip("/").replace(".", "/")
        payload = {"args": list(args), "kwargs": kwargs}
        resp = await self._request_with_retry("POST", f"/platform/invoke/{clean_target}", json=payload)
        data = resp.json()
        if isinstance(data, dict) and data.get("status") == "success" and "result" in data:
            return data["result"]
        return data

    async def list_marketplace_apps(self) -> List[Dict[str, Any]]:
        """Lists all public applications available in the Valstorm Marketplace."""
        resp = await self._request_with_retry("GET", "/public/apps")
        data = resp.json()
        return data if isinstance(data, list) else []

    async def list_installed_apps(self) -> List[Dict[str, Any]]:
        """Lists applications currently installed in the tenant workspace."""
        resp = await self._request_with_retry("GET", "/apps")
        data = resp.json()
        return data if isinstance(data, list) else []

    async def install_marketplace_app(self, app_id_or_name: str) -> Dict[str, Any]:
        """Installs an application from the Valstorm Marketplace into the tenant workspace."""
        resp = await self._request_with_retry("POST", f"/apps/install/{app_id_or_name}")
        return resp.json()

    # ==========================================
    # 9. AI Media Generation (/ai/media)
    # ==========================================

    async def ai_generate_image(
        self,
        prompt: str,
        model: str = "gemini-3-pro-image",
        aspect_ratio: str = "16:9",
        resolution: str = "1k",
        reference_images: Optional[List[Any]] = None,
        save_to_vfs: bool = False,
        vault_id: Optional[str] = None,
        filename: Optional[str] = None,
        is_public: bool = False,
    ) -> Dict[str, Any]:
        """Generates an image via POST /ai/media/generate-image."""
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "model": model,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "save_to_vfs": save_to_vfs,
            "is_public": is_public,
        }
        if reference_images is not None:
            payload["reference_images"] = reference_images
        if vault_id is not None:
            payload["vault_id"] = vault_id
        if filename is not None:
            payload["filename"] = filename

        resp = await self._request_with_retry("POST", "/ai/media/generate-image", json=payload)
        return resp.json()

    async def ai_generate_video(
        self,
        prompt: str,
        model: str = "veo-3.1-generate-001",
        aspect_ratio: str = "16:9",
        resolution: str = "1080p",
        duration_seconds: int = 8,
        first_frame: Optional[Any] = None,
        last_frame: Optional[Any] = None,
        negative_prompt: Optional[str] = None,
        save_to_vfs: bool = False,
        vault_id: Optional[str] = None,
        filename: Optional[str] = None,
        is_public: bool = False,
        wait: bool = False,
    ) -> Dict[str, Any]:
        """Initiates a Veo 3.1 video generation LRO via POST /ai/media/generate-video."""
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "model": model,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration_seconds": int(duration_seconds),
            "save_to_vfs": save_to_vfs,
            "is_public": is_public,
            "wait": wait,
        }
        if first_frame is not None:
            payload["first_frame"] = first_frame
        if last_frame is not None:
            payload["last_frame"] = last_frame
        if negative_prompt is not None:
            payload["negative_prompt"] = negative_prompt
        if vault_id is not None:
            payload["vault_id"] = vault_id
        if filename is not None:
            payload["filename"] = filename

        resp = await self._request_with_retry("POST", "/ai/media/generate-video", json=payload)
        return resp.json()

    async def ai_get_media_operation(self, operation_id: str) -> Dict[str, Any]:
        """Polls a Veo 3.1 LRO operation via GET /ai/media/operations/{operation_id}."""
        resp = await self._request_with_retry("GET", f"/ai/media/operations/{operation_id}")
        return resp.json()

    async def ai_generate_music(
        self,
        prompt: str,
        model: str = "lyria-4",
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        bpm: Optional[int] = None,
        key: Optional[str] = None,
        instrumental: bool = True,
        reference_audio_base64: Optional[str] = None,
        reference_audio_mime_type: Optional[str] = None,
        thought_signature: Optional[str] = None,
        save_to_vfs: bool = False,
        vault_id: Optional[str] = None,
        filename: Optional[str] = None,
        is_public: bool = False,
    ) -> Dict[str, Any]:
        """Generates or edits music via Google Lyria (`lyria-4` / `lyria-3.5` / `lyria-3-clip-preview`)."""
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "model": model,
            "instrumental": instrumental,
            "save_to_vfs": save_to_vfs,
            "is_public": is_public,
        }
        if negative_prompt is not None:
            payload["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["seed"] = int(seed)
        if bpm is not None:
            payload["bpm"] = int(bpm)
        if key is not None:
            payload["key"] = key
        if reference_audio_base64 is not None:
            payload["reference_audio_base64"] = reference_audio_base64
        if reference_audio_mime_type is not None:
            payload["reference_audio_mime_type"] = reference_audio_mime_type
        if thought_signature is not None:
            payload["thought_signature"] = thought_signature
        if vault_id is not None:
            payload["vault_id"] = vault_id
        if filename is not None:
            payload["filename"] = filename

        resp = await self._request_with_retry("POST", "/ai/media/generate-music", json=payload)
        return resp.json()


