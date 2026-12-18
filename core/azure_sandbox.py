"""Azure Container Apps Dynamic Sessions Sandbox Adapter for Valstorm Agent Runtime.

Provides:
- AzureDynamicSessionsTokenProvider: Zero-SDK (`httpx`) Entra ID bearer token
  provider with cached AKS Workload Identity OIDC exchange, Service Principal
  fallback, and Azure IMDS/Managed Identity fallback targeting
  `https://dynamicsessions.io/.default`.
- AzureDynamicSessionsSandbox(BaseSandbox): Hyper-V microVM execution adapter
  with a two-pool HIPAA security split:
    1. `code` pool (`EgressDisabled`): untrusted code execution, shell, and
       file operations with zero internet egress and zero private VNet access.
    2. `web` pool (`EgressEnabled`): Playwright/Chromium web scraping and
       research, still isolated from Valstorm's private VNet.
- Sandbox backend factory helpers (`resolve_sandbox_backend`, `create_cloud_sandbox`).
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import os
from pathlib import Path
import posixpath
import re
import secrets
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from core.sandbox import BaseSandbox, _truncate_output
from core.security_guard import SecurityGuard, SecurityQuarantineError

logger = logging.getLogger("valstorm.azure_sandbox")

DYNAMIC_SESSIONS_SCOPE = "https://dynamicsessions.io/.default"
DYNAMIC_SESSIONS_RESOURCE = "https://dynamicsessions.io"
DEFAULT_STOP_SESSION_API_VERSION = "2025-02-02-preview"

# Azure Dynamic Sessions allows 4..128 chars from [A-Za-z0-9|-&^%$#(){}[];<>]
_VALID_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9|\-&^%$#(){}\[\];<>]{4,128}$")


def _validate_session_id(session_id: str) -> str:
    cleaned = (session_id or "").strip()
    if not _VALID_SESSION_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid Azure Dynamic Sessions identifier '{session_id}'. "
            "Must be 4-128 characters matching Azure session identifier rules."
        )
    return cleaned


def _generate_session_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(16)}"


def _normalize_endpoint(url: Optional[str]) -> str:
    return (url or "").strip().rstrip("/")


class AzureDynamicSessionsTokenProvider:
    """Zero-SDK Entra ID bearer token provider for Azure Container Apps Dynamic Sessions.

    Follows the same zero-SDK `httpx` pattern used in `apps/open-api/app/services/storage_service.py`:
    1. Explicit static token override (`static_token` or `AZURE_DYNAMIC_SESSIONS_TOKEN`)
    2. AKS Workload Identity (projected OIDC token at `AZURE_FEDERATED_TOKEN_FILE`)
    3. Service Principal `client_credentials` (`AZURE_CLIENT_SECRET`)
    4. Azure IMDS / Container Apps Managed Identity fallback
    """

    SCOPE = DYNAMIC_SESSIONS_SCOPE
    RESOURCE = DYNAMIC_SESSIONS_RESOURCE
    REFRESH_BUFFER_SECONDS = 300.0

    def __init__(
        self,
        *,
        static_token: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._static_token = (static_token or "").strip() or None
        self._http_client = http_client
        self._token_lock = asyncio.Lock()
        self._bearer_token: Optional[str] = None
        self._token_expires_at: float = 0.0

    def invalidate(self) -> None:
        """Clears cached token so the next request acquires a fresh Entra ID token."""
        self._bearer_token = None
        self._token_expires_at = 0.0

    async def get_token(self, force_refresh: bool = False) -> str:
        """Returns a cached or freshly acquired Entra ID Bearer token."""
        if self._static_token:
            return self._static_token

        env_static = os.environ.get("AZURE_DYNAMIC_SESSIONS_TOKEN", "").strip()
        if env_static:
            return env_static

        now_mono = time.monotonic()
        if (
            not force_refresh
            and self._bearer_token
            and now_mono < (self._token_expires_at - self.REFRESH_BUFFER_SECONDS)
        ):
            return self._bearer_token

        async with self._token_lock:
            now_mono = time.monotonic()
            if (
                not force_refresh
                and self._bearer_token
                and now_mono < (self._token_expires_at - self.REFRESH_BUFFER_SECONDS)
            ):
                return self._bearer_token

            authority = (
                os.environ.get("AZURE_AUTHORITY_HOST") or "https://login.microsoftonline.com"
            ).strip().rstrip("/")
            tenant_id = os.environ.get("AZURE_TENANT_ID", "").strip()
            client_id = os.environ.get("AZURE_CLIENT_ID", "").strip()
            federated_token_file = os.environ.get("AZURE_FEDERATED_TOKEN_FILE", "").strip()
            client_secret = os.environ.get("AZURE_CLIENT_SECRET", "").strip()

            token_data: Optional[Dict[str, Any]] = None

            # 1. AKS Workload Identity (OIDC federated service account token projection)
            if federated_token_file and tenant_id and client_id:
                assertion = Path(federated_token_file).read_text(encoding="utf-8").strip()
                token_url = f"{authority}/{tenant_id}/oauth2/v2.0/token"
                form = {
                    "client_id": client_id,
                    "scope": self.SCOPE,
                    "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                    "client_assertion": assertion,
                    "grant_type": "client_credentials",
                }
                resp = await self._post_form(token_url, form)
                resp.raise_for_status()
                token_data = resp.json()

            # 2. Service Principal client_credentials fallback
            elif tenant_id and client_id and client_secret:
                token_url = f"{authority}/{tenant_id}/oauth2/v2.0/token"
                form = {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "scope": self.SCOPE,
                    "grant_type": "client_credentials",
                }
                resp = await self._post_form(token_url, form)
                resp.raise_for_status()
                token_data = resp.json()

            # 3. Azure IMDS / Managed Identity fallback
            else:
                msi_endpoint = (
                    os.environ.get("IDENTITY_ENDPOINT")
                    or "http://169.254.169.254/metadata/identity/oauth2/token"
                )
                msi_headers: Dict[str, str] = {"Metadata": "true"}
                if os.environ.get("IDENTITY_HEADER"):
                    msi_headers["X-IDENTITY-HEADER"] = os.environ["IDENTITY_HEADER"]
                params: Dict[str, str] = {
                    "api-version": "2019-08-01",
                    "resource": self.RESOURCE,
                }
                if client_id:
                    params["client_id"] = client_id
                resp = await self._get_with_params(msi_endpoint, params=params, headers=msi_headers)
                resp.raise_for_status()
                token_data = resp.json()

            access_token = str((token_data or {}).get("access_token") or "")
            if not access_token:
                raise RuntimeError("Failed to obtain Azure Dynamic Sessions Entra ID access token.")

            expires_in = int((token_data or {}).get("expires_in") or 3600)
            self._bearer_token = access_token
            self._token_expires_at = time.monotonic() + max(60, expires_in)
            return access_token

    async def _post_form(self, url: str, data: Dict[str, str]) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.post(url, data=data)
        async with httpx.AsyncClient(timeout=15.0) as client:
            return await client.post(url, data=data)

    async def _get_with_params(
        self,
        url: str,
        *,
        params: Dict[str, str],
        headers: Dict[str, str],
    ) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.get(url, params=params, headers=headers)
        async with httpx.AsyncClient(timeout=15.0) as client:
            return await client.get(url, params=params, headers=headers)


_shared_token_provider: Optional[AzureDynamicSessionsTokenProvider] = None


def get_shared_token_provider() -> AzureDynamicSessionsTokenProvider:
    """Returns process-wide cached Workload Identity token provider."""
    global _shared_token_provider
    if _shared_token_provider is None:
        _shared_token_provider = AzureDynamicSessionsTokenProvider()
    return _shared_token_provider


def reset_shared_token_provider() -> None:
    """Resets the process-wide cached token provider (primarily for tests)."""
    global _shared_token_provider
    _shared_token_provider = None


class AzureDynamicSessionsSandbox(BaseSandbox):
    """Azure Container Apps Dynamic Sessions Hyper-V MicroVM Sandbox Adapter.

    Routes untrusted code/file tasks to the `EgressDisabled` code pool and
    web-scraping/research tasks to the `EgressEnabled` web pool, using distinct
    session identifiers so PHI/CRM state in the code session never leaks into
    egress-enabled web sessions.
    """

    def __init__(
        self,
        code_pool_endpoint: Optional[str] = None,
        web_pool_endpoint: Optional[str] = None,
        session_id: Optional[str] = None,
        web_session_id: Optional[str] = None,
        timeout_sec: int = 120,
        warm_on_start: bool = False,
        token_provider: Optional[AzureDynamicSessionsTokenProvider] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        stop_session_api_version: str = DEFAULT_STOP_SESSION_API_VERSION,
    ) -> None:
        self.code_pool_endpoint = _normalize_endpoint(
            code_pool_endpoint
            or os.environ.get("AZURE_SANDBOX_CODE_POOL_ENDPOINT")
            or os.environ.get("AZURE_DYNAMIC_SESSIONS_CODE_ENDPOINT")
            or os.environ.get("AZURE_DYNAMIC_SESSIONS_POOL_ENDPOINT")
        )
        self.web_pool_endpoint = _normalize_endpoint(
            web_pool_endpoint
            or os.environ.get("AZURE_SANDBOX_WEB_POOL_ENDPOINT")
            or os.environ.get("AZURE_DYNAMIC_SESSIONS_WEB_ENDPOINT")
        )
        self.code_session_id = _validate_session_id(
            session_id or _generate_session_id("vs-code")
        )
        self.web_session_id = _validate_session_id(
            web_session_id or _generate_session_id("vs-web")
        )
        self.sandbox_id: str = self.code_session_id
        self.timeout_sec = timeout_sec
        self.warm_on_start = warm_on_start
        self.stop_session_api_version = stop_session_api_version
        self._token_provider = token_provider or get_shared_token_provider()
        self._external_http_client = http_client
        self._owned_http_client: Optional[httpx.AsyncClient] = None

        self.base_dir = Path("/workspace")
        self.cwd: Optional[str] = None
        self._is_active = False
        self._allocated_pools: Set[str] = set()

    @property
    def has_web_pool(self) -> bool:
        """Returns True when an EgressEnabled web scrape pool endpoint is configured."""
        return bool(self.web_pool_endpoint)

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_http_client is not None:
            return self._external_http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(max(float(self.timeout_sec) + 30.0, 60.0), connect=15.0)
            )
        return self._owned_http_client

    def _resolve_pool(self, pool: str) -> Tuple[str, str]:
        normalized = (pool or "code").strip().lower()
        if normalized == "code":
            if not self.code_pool_endpoint:
                raise ValueError(
                    "Azure Dynamic Sessions code pool endpoint not configured. "
                    "Set AZURE_SANDBOX_CODE_POOL_ENDPOINT."
                )
            return self.code_pool_endpoint, self.code_session_id
        if normalized == "web":
            if not self.web_pool_endpoint:
                raise ValueError(
                    "Azure Dynamic Sessions web pool endpoint not configured. "
                    "Set AZURE_SANDBOX_WEB_POOL_ENDPOINT."
                )
            return self.web_pool_endpoint, self.web_session_id
        raise ValueError(f"Unknown sandbox pool '{pool}'. Expected 'code' or 'web'.")

    async def _request(
        self,
        pool: str,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        extra_params: Optional[Dict[str, str]] = None,
        timeout_sec: Optional[int] = None,
        track_allocation: bool = True,
    ) -> httpx.Response:
        endpoint, sid = self._resolve_pool(pool)
        url = f"{endpoint}/{path.lstrip('/')}"
        params: Dict[str, str] = {"identifier": sid}
        if extra_params:
            params.update(extra_params)

        client = self._get_client()
        req_timeout = max(float(timeout_sec or self.timeout_sec) + 30.0, 60.0)

        for attempt in range(2):
            token = await self._token_provider.get_token(force_refresh=(attempt == 1))
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            }
            if track_allocation:
                self._allocated_pools.add(pool)
            resp = await client.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                headers=headers,
                timeout=req_timeout,
            )
            if resp.status_code == 401 and attempt == 0:
                self._token_provider.invalidate()
                continue
            return resp

        raise RuntimeError("Unexpected retry exit in AzureDynamicSessionsSandbox._request")

    async def start(self) -> None:
        """Validates pool configuration and Entra ID authentication."""
        if not self.code_pool_endpoint:
            raise ValueError(
                "Azure Dynamic Sessions code pool endpoint not configured. "
                "Set AZURE_SANDBOX_CODE_POOL_ENDPOINT."
            )

        try:
            await self._token_provider.get_token()
        except Exception as e:
            self._is_active = False
            raise RuntimeError(
                f"Failed to acquire Entra ID token for Azure Dynamic Sessions: {e}"
            ) from e

        if self.warm_on_start:
            try:
                resp = await self._request("code", "GET", "/health", timeout_sec=30)
                resp.raise_for_status()
            except Exception as e:
                self._is_active = False
                raise RuntimeError(
                    f"Azure Dynamic Sessions health probe failed for {self.code_pool_endpoint}: {e}"
                ) from e

        self._is_active = True

    async def close(self) -> None:
        """Stops any allocated dynamic sessions and closes owned HTTP resources."""
        pools_to_stop = list(self._allocated_pools)
        self._allocated_pools.clear()

        for pool_name in pools_to_stop:
            try:
                resp = await self._request(
                    pool_name,
                    "POST",
                    "/.management/stopSession",
                    extra_params={"api-version": self.stop_session_api_version},
                    timeout_sec=15,
                    track_allocation=False,
                )
                if resp.status_code >= 400 and resp.status_code != 404:
                    logger.warning(
                        f"stopSession returned HTTP {resp.status_code} for {pool_name} pool: {resp.text[:200]}"
                    )
            except Exception as e:
                logger.warning(f"Error stopping Azure Dynamic Session ({pool_name} pool): {e}")

        if self._owned_http_client is not None:
            try:
                await self._owned_http_client.aclose()
            except Exception:
                pass
            self._owned_http_client = None

        self._is_active = False

    def _format_http_error(self, action: str, resp: httpx.Response) -> str:
        detail = ""
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    detail = f"{err.get('code', '')}: {err.get('message', '')}".strip(": ")
                elif body.get("detail"):
                    detail = str(body["detail"])
        except Exception:
            detail = (resp.text or "").strip()[:300]
        return f"Error {action} in Azure Dynamic Session (HTTP {resp.status_code}): {detail or resp.reason_phrase}"

    async def exec_command(
        self,
        command: str,
        timeout_sec: int = 120,
        workdir: Optional[str] = None,
        pool: str = "code",
    ) -> str:
        """Executes a shell command inside the isolated Hyper-V microVM session."""
        if not self._is_active:
            return "Error: Azure Dynamic Sessions sandbox is not running."

        effective_cwd = workdir if workdir is not None else (self.cwd if pool == "code" else None)
        try:
            resp = await self._request(
                pool,
                "POST",
                "/exec",
                json_body={
                    "command": command,
                    "timeout_sec": timeout_sec,
                    "workdir": effective_cwd,
                },
                timeout_sec=timeout_sec,
            )
            if resp.status_code >= 400:
                return self._format_http_error("executing command", resp)

            data = resp.json()
            if data.get("timed_out"):
                return f"Error: Command timed out after {timeout_sec} seconds: {command}"

            exit_code = int(data.get("exit_code", 0) or 0)
            stdout_str = str(data.get("stdout") or "")
            stderr_str = str(data.get("stderr") or "")
            returned_cwd = data.get("cwd")

            cwd_note = ""
            if pool == "code" and isinstance(returned_cwd, str) and returned_cwd:
                if returned_cwd != self.cwd:
                    self.cwd = returned_cwd
                    cwd_note = (
                        f"\n[Working directory is now {self.cwd} — later terminal_exec "
                        "and file tool calls with relative paths resolve from here]"
                    )

            parts: List[str] = []
            if stdout_str:
                parts.append(stdout_str)
            if stderr_str:
                parts.append(f"--- STDERR ---\n{stderr_str}")

            combined = "\n".join(parts).strip()
            truncated = _truncate_output(combined)

            if exit_code == 0:
                body = truncated if truncated else "(Command finished with exit code 0 and no output)"
                return body + cwd_note
            return f"Command exited with code {exit_code}\n\n{truncated}{cwd_note}"
        except httpx.TimeoutException:
            return f"Error: Command timed out after {timeout_sec} seconds: {command}"
        except Exception as e:
            return f"Error executing command in Azure Dynamic Session: {type(e).__name__}: {e}"

    async def exec_python(
        self,
        code: str,
        timeout_sec: int = 60,
        pool: str = "code",
    ) -> str:
        """Executes a Python 3 script inside the isolated Hyper-V microVM session."""
        if not self._is_active:
            return "Error: Azure Dynamic Sessions sandbox is not running."

        try:
            resp = await self._request(
                pool,
                "POST",
                "/python",
                json_body={
                    "code": code,
                    "timeout_sec": timeout_sec,
                    "workdir": self.cwd if pool == "code" else None,
                },
                timeout_sec=timeout_sec,
            )
            if resp.status_code >= 400:
                return self._format_http_error("executing Python", resp)

            data = resp.json()
            if data.get("timed_out"):
                return f"Error: Python execution timed out after {timeout_sec} seconds."

            exit_code = int(data.get("exit_code", 0) or 0)
            stdout_str = str(data.get("stdout") or "")
            stderr_str = str(data.get("stderr") or "")

            parts: List[str] = []
            if stdout_str:
                parts.append(stdout_str)
            if stderr_str:
                parts.append(f"--- STDERR ---\n{stderr_str}")

            combined = "\n".join(parts).strip()
            truncated = _truncate_output(combined)

            if exit_code == 0:
                return truncated if truncated else "(Python script executed successfully with no output)"
            return f"Python exited with code {exit_code}\n\n{truncated}"
        except httpx.TimeoutException:
            return f"Error: Python execution timed out after {timeout_sec} seconds."
        except Exception as e:
            return f"Error executing Python in Azure Dynamic Session: {type(e).__name__}: {e}"

    def _resolve_remote_path(self, path: str, pool: str = "code") -> str:
        """Resolves a relative path against the active remote sandbox cwd if set."""
        raw = (path or "").strip()
        if not raw or raw.startswith("/"):
            return raw
        if pool == "code" and self.cwd:
            return posixpath.normpath(posixpath.join(self.cwd, raw))
        return raw

    async def _read_raw_file(self, path: str, pool: str = "code") -> Tuple[Optional[str], Optional[str]]:
        """Reads raw text content from the sandbox filesystem. Returns (content, error)."""
        remote_path = self._resolve_remote_path(path, pool=pool)
        resp = await self._request(
            pool,
            "POST",
            "/files/read",
            json_body={"path": remote_path},
            timeout_sec=30,
        )
        if resp.status_code >= 400:
            return None, self._format_http_error(f"reading file {path}", resp)

        data = resp.json()
        if not data.get("exists") or data.get("error"):
            return None, str(data.get("error") or f"File not found: {path}")
        return str(data.get("content") or ""), None

    async def read_file(
        self,
        path: str,
        offset: int = 1,
        limit: int = 2000,
        pool: str = "code",
    ) -> str:
        """Reads a file from the sandbox filesystem with line numbering and pagination."""
        if not self._is_active:
            return "Error: Azure Dynamic Sessions sandbox is not running."

        try:
            content, err = await self._read_raw_file(path, pool=pool)
        except Exception as e:
            return f"Error reading file {path} from Azure Dynamic Session: {type(e).__name__}: {e}"

        if err is not None or content is None:
            return f"Error: {err}"

        lines = content.splitlines()
        total_lines = len(lines)
        file_name = Path(path).name or path

        start_idx = max(1, offset) - 1
        end_idx = min(total_lines, start_idx + limit)

        selected_lines = lines[start_idx:end_idx]
        numbered_lines = [
            f"{idx + 1:5d}| {line}" for idx, line in enumerate(selected_lines, start=start_idx)
        ]

        header = f"[{file_name} (Lines {start_idx + 1}-{end_idx} of {total_lines})]"
        output = header + "\n" + "\n".join(numbered_lines)

        if end_idx < total_lines:
            output += f"\n\n--- [File truncated: Use offset={end_idx + 1} to continue reading] ---"

        return output

    async def write_file(
        self,
        path: str,
        content: str,
        pool: str = "code",
    ) -> str:
        """Writes or overwrites a file in the sandbox filesystem."""
        if not self._is_active:
            return "Error: Azure Dynamic Sessions sandbox is not running."

        try:
            SecurityGuard.assert_safe_file(path, content, enforce_whitelist=False)
        except SecurityQuarantineError as q_err:
            return f"Security Quarantine Block: {q_err}"

        try:
            remote_path = self._resolve_remote_path(path, pool=pool)
            resp = await self._request(
                pool,
                "POST",
                "/files/write",
                json_body={"path": remote_path, "content": content},
                timeout_sec=30,
            )
            if resp.status_code >= 400:
                return self._format_http_error(f"writing file {path}", resp)

            data = resp.json()
            if not data.get("ok", True) or data.get("error"):
                return f"Error writing to file {path} in Azure Dynamic Session: {data.get('error')}"

            lines = int(data.get("lines", len(content.splitlines())))
            bytes_count = int(data.get("bytes_written", len(content.encode("utf-8"))))
            return f"Successfully wrote {bytes_count} bytes ({lines} lines) to {path}"
        except Exception as e:
            return f"Error writing to file {path} in Azure Dynamic Session: {type(e).__name__}: {e}"

    async def patch_file(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
        pool: str = "code",
    ) -> str:
        """Patches text in a file inside the sandbox microVM and returns a unified diff."""
        if not self._is_active:
            return "Error: Azure Dynamic Sessions sandbox is not running."

        try:
            content, err = await self._read_raw_file(path, pool=pool)
        except Exception as e:
            return f"Error reading file {path} from Azure Dynamic Session: {type(e).__name__}: {e}"

        if err is not None or content is None:
            return f"Error: {err}"

        if old_string not in content:
            return (
                f"Error: `old_string` was not found in {path}.\n"
                "Please verify exact whitespace, line breaks, and indentation."
            )

        count = content.count(old_string)
        if count > 1 and not replace_all:
            return (
                f"Error: `old_string` matches {count} occurrences in {path}. "
                "Provide more surrounding context to make it unique, or set `replace_all=True`."
            )

        if replace_all:
            new_content = content.replace(old_string, new_string)
        else:
            new_content = content.replace(old_string, new_string, 1)

        try:
            remote_path = self._resolve_remote_path(path, pool=pool)
            resp = await self._request(
                pool,
                "POST",
                "/files/write",
                json_body={"path": remote_path, "content": new_content},
                timeout_sec=30,
            )
            if resp.status_code >= 400:
                return self._format_http_error(f"saving patch to {path}", resp)
            data = resp.json()
            if not data.get("ok", True) or data.get("error"):
                return f"Error saving patch to {path} in Azure Dynamic Session: {data.get('error')}"
        except Exception as e:
            return f"Error saving patch to {path} in Azure Dynamic Session: {type(e).__name__}: {e}"

        diff_lines = list(
            difflib.unified_diff(
                content.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{Path(path).name}",
                tofile=f"b/{Path(path).name}",
                n=3,
            )
        )
        diff_text = "".join(diff_lines)
        replaced_count = count if replace_all else 1
        return (
            f"Successfully patched {Path(path).name} ({replaced_count} "
            f"occurrence{'s' if replaced_count != 1 else ''} replaced):\n\n```diff\n{diff_text}```"
        )

    async def scrape_url(
        self,
        url: str,
        *,
        include_html: bool = False,
        timeout_sec: int = 45,
        use_playwright: bool = False,
    ) -> Dict[str, Any]:
        """Scrapes a public URL strictly inside the EgressEnabled `web` session pool."""
        if not self._is_active:
            raise RuntimeError("Azure Dynamic Sessions sandbox is not running.")
        if not self.web_pool_endpoint:
            raise ValueError(
                "Azure Dynamic Sessions web pool endpoint not configured. "
                "Set AZURE_SANDBOX_WEB_POOL_ENDPOINT."
            )

        resp = await self._request(
            "web",
            "POST",
            "/scrape",
            json_body={
                "url": url,
                "include_html": include_html,
                "timeout_sec": timeout_sec,
                "use_playwright": use_playwright,
            },
            timeout_sec=timeout_sec,
        )
        if resp.status_code >= 400:
            raise RuntimeError(self._format_http_error(f"scraping {url}", resp))
        return resp.json()


# ---------------------------------------------------------------------------
# Sandbox Backend Factory Helpers
# ---------------------------------------------------------------------------


def resolve_sandbox_backend(backend_override: Optional[str] = None) -> str:
    """Normalizes the configured cloud sandbox backend (`SANDBOX_BACKEND` or `AGENT_SANDBOX_BACKEND`).

    Returns:
      - 'azure_sessions' when configured for Azure Container Apps Dynamic Sessions
      - 'e2b' when explicitly set to E2B
      - 'docker' when explicitly set to Docker
      - 'host' when explicitly set to Host
      - '' when unset (defaults to E2B `CloudMicroVMSandbox` for DO Prod compatibility)
    """
    raw = (
        backend_override
        if backend_override is not None
        else (
            os.environ.get("SANDBOX_BACKEND")
            or os.environ.get("AGENT_SANDBOX_BACKEND")
            or ""
        )
    ).strip().lower()

    if raw in ("azure_sessions", "azure-sessions", "azure_dynamic_sessions", "dynamic_sessions", "azure"):
        return "azure_sessions"
    if raw in ("e2b", "cloud", "serverless"):
        return "e2b"
    if raw in ("docker", "container"):
        return "docker"
    if raw in ("host", "local", "device"):
        return "host"
    return raw


def create_cloud_sandbox(
    backend_override: Optional[str] = None,
    **kwargs: Any,
) -> BaseSandbox:
    """Instantiates the configured cloud sandbox backend (`azure_sessions`, `docker`, or `e2b`)."""
    backend = resolve_sandbox_backend(backend_override)
    if backend == "azure_sessions":
        return AzureDynamicSessionsSandbox(**kwargs)
    if backend == "docker":
        from core.docker_sandbox import DockerSandbox
        return DockerSandbox(**kwargs)
    from core.cloud_sandbox import CloudMicroVMSandbox
    return CloudMicroVMSandbox(**kwargs)
