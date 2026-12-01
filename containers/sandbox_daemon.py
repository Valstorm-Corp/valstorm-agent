"""Lightweight HTTP Daemon for Azure Container Apps Dynamic Sessions Custom Container.

Runs inside the Hyper-V isolated sandbox microVM on port 8080 as non-root user
`valstorm`. Exposes structured JSON endpoints invoked by
`AzureDynamicSessionsSandbox` via the session pool management API:

  - GET  /health       : Liveness/startup health probe
  - POST /exec         : Bash command execution with timeout & cwd tracking
  - POST /python       : Isolated Python 3 script execution with timeout
  - POST /files/read   : Workspace file reading
  - POST /files/write  : Atomic workspace file writing
  - POST /scrape       : Web scraping (httpx -> Playwright Chromium fallback)
"""

import asyncio
from html.parser import HTMLParser
import ipaddress
import os
from pathlib import Path
import re
import signal
import socket
import sys
import tempfile
from typing import Any, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

WORKSPACE_ROOT = Path(os.environ.get("SANDBOX_WORKSPACE_DIR", "/workspace")).resolve()
_CWD_MARKER = "__VSAGENT_SANDBOX_CWD__"

app = FastAPI(
    title="Valstorm Dynamic Sessions Sandbox Daemon",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class ExecRequest(BaseModel):
    command: str
    timeout_sec: int = Field(default=120, ge=1, le=600)
    workdir: Optional[str] = None


class ExecResponse(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False
    cwd: str


class PythonRequest(BaseModel):
    code: str
    timeout_sec: int = Field(default=60, ge=1, le=600)
    workdir: Optional[str] = None


class PythonResponse(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False


class FileReadRequest(BaseModel):
    path: str


class FileReadResponse(BaseModel):
    path: str
    exists: bool
    content: Optional[str] = None
    size_bytes: int = 0
    total_lines: int = 0
    error: Optional[str] = None


class FileWriteRequest(BaseModel):
    path: str
    content: str


class FileWriteResponse(BaseModel):
    path: str
    ok: bool
    bytes_written: int = 0
    lines: int = 0
    error: Optional[str] = None


class ScrapeRequest(BaseModel):
    url: str
    include_html: bool = False
    timeout_sec: int = Field(default=30, ge=1, le=120)
    use_playwright: bool = False


class ScrapeResponse(BaseModel):
    url: str
    canonical_url: str
    status_code: int
    title: str
    markdown: str
    html: Optional[str] = None
    tier_used: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_sandbox_path(raw_path: str, base_dir: Optional[Path] = None) -> Path:
    """Resolves a path relative to the sandbox workspace directory."""
    if not raw_path or "\x00" in raw_path:
        raise ValueError("Invalid file path.")
    base = (base_dir or WORKSPACE_ROOT).resolve()
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (base / p).resolve()


def _resolve_workdir(workdir: Optional[str]) -> Path:
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    if not workdir:
        return WORKSPACE_ROOT
    resolved = _resolve_sandbox_path(workdir)
    if resolved.is_dir():
        return resolved
    return WORKSPACE_ROOT


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    """Terminates a subprocess and its entire process group cleanly."""
    if proc.returncode is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:
        pass


def _is_blocked_ip(ip_str: str) -> bool:
    """Defense-in-depth SSRF check blocking private/loopback/link-local/IMDS IPs."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_scrape_url(url: str) -> str:
    """Validates scheme and rejects private/link-local targets."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL must include a hostname.")
    if host in ("localhost", "metadata.google.internal") or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError(f"Blocked internal hostname: {host}")

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        if _is_blocked_ip(host):
            raise ValueError(f"Blocked non-public IP address: {host}")
    except ValueError as e:
        if "Blocked" in str(e):
            raise
        # Resolve DNS hostname and validate resolved IPs
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                if _is_blocked_ip(addr):
                    raise ValueError(f"Hostname '{host}' resolved to blocked non-public IP {addr}")
        except socket.gaierror:
            # Let downstream HTTP client surface DNS failure cleanly
            pass
    return cleaned


class _SimpleHTMLTextExtractor(HTMLParser):
    """Fallback HTML text/title extractor when bs4/html2text are unavailable."""

    def __init__(self) -> None:
        super().__init__()
        self._in_ignored = False
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._in_ignored = True
        elif t == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._in_ignored = False
        elif t == "title":
            self._in_title = False
        elif t in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_ignored:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)


def _html_to_title_and_markdown(html: str) -> tuple[str, str]:
    """Converts raw HTML into (title, clean_markdown)."""
    title = ""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        cleaned_html = str(soup)

        try:
            import html2text

            converter = html2text.HTML2Text()
            converter.ignore_links = False
            converter.ignore_images = True
            converter.body_width = 0
            md = converter.handle(cleaned_html)
        except ImportError:
            md = soup.get_text(separator="\n")

        md = re.sub(r"\n{3,}", "\n\n", md).strip()
        return title or "Untitled", md
    except ImportError:
        parser = _SimpleHTMLTextExtractor()
        parser.feed(html)
        title = "".join(parser.title_parts).strip() or "Untitled"
        text = re.sub(r"\n{3,}", "\n\n", "".join(parser.text_parts)).strip()
        return title, text


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, Any]:
    """Startup and liveness probe endpoint."""
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    return {
        "status": "ok",
        "workspace": str(WORKSPACE_ROOT),
        "pool_role": os.environ.get("SANDBOX_POOL_ROLE", "code"),
    }


@app.post("/exec", response_model=ExecResponse)
async def exec_command(req: ExecRequest) -> ExecResponse:
    """Executes a bash command inside the sandbox microVM."""
    workdir = _resolve_workdir(req.workdir)
    wrapped = (
        f"{req.command}\n"
        f"__vs_ec=$?\n"
        f"printf '\\n{_CWD_MARKER}%s\\n' \"$PWD\"\n"
        f"exit $__vs_ec"
    )
    shell_exe = "/bin/bash" if Path("/bin/bash").exists() else "/bin/sh"

    proc = await asyncio.create_subprocess_exec(
        shell_exe,
        "-c",
        wrapped,
        cwd=str(workdir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=float(req.timeout_sec),
        )
    except asyncio.TimeoutError:
        await _terminate_process_group(proc)
        return ExecResponse(
            stdout="",
            stderr=f"Command timed out after {req.timeout_sec} seconds.",
            exit_code=-1,
            timed_out=True,
            cwd=str(workdir),
        )

    stdout_str = stdout_bytes.decode("utf-8", errors="replace")
    stderr_str = stderr_bytes.decode("utf-8", errors="replace")
    final_cwd = str(workdir)

    marker_idx = stdout_str.rfind(_CWD_MARKER)
    if marker_idx != -1:
        after = stdout_str[marker_idx + len(_CWD_MARKER) :]
        new_cwd_line = after.splitlines()[0].strip() if after else ""
        stdout_str = stdout_str[:marker_idx].rstrip("\n")
        if new_cwd_line and Path(new_cwd_line).is_dir():
            final_cwd = new_cwd_line

    return ExecResponse(
        stdout=stdout_str,
        stderr=stderr_str,
        exit_code=proc.returncode if proc.returncode is not None else 0,
        timed_out=False,
        cwd=final_cwd,
    )


@app.post("/python", response_model=PythonResponse)
async def exec_python(req: PythonRequest) -> PythonResponse:
    """Executes a Python script inside an isolated child Python interpreter."""
    workdir = _resolve_workdir(req.workdir)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix="vs_py_",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(req.code)
            tmp_path = Path(tf.name)

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(tmp_path),
            cwd=str(workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=float(req.timeout_sec),
            )
        except asyncio.TimeoutError:
            await _terminate_process_group(proc)
            return PythonResponse(
                stdout="",
                stderr=f"Python execution timed out after {req.timeout_sec} seconds.",
                exit_code=-1,
                timed_out=True,
            )

        return PythonResponse(
            stdout=stdout_bytes.decode("utf-8", errors="replace"),
            stderr=stderr_bytes.decode("utf-8", errors="replace"),
            exit_code=proc.returncode if proc.returncode is not None else 0,
            timed_out=False,
        )
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


@app.post("/files/read", response_model=FileReadResponse)
async def read_file(req: FileReadRequest) -> FileReadResponse:
    """Reads a UTF-8 text file from the sandbox filesystem."""
    try:
        target = _resolve_sandbox_path(req.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not target.exists():
        return FileReadResponse(
            path=str(target),
            exists=False,
            error=f"File not found: {target}",
        )
    if not target.is_file():
        return FileReadResponse(
            path=str(target),
            exists=False,
            error=f"Path is not a file: {target}",
        )

    try:
        raw_bytes = target.read_bytes()
        content = raw_bytes.decode("utf-8", errors="replace")
        return FileReadResponse(
            path=str(target),
            exists=True,
            content=content,
            size_bytes=len(raw_bytes),
            total_lines=len(content.splitlines()),
        )
    except Exception as e:
        return FileReadResponse(
            path=str(target),
            exists=True,
            error=f"Error reading file {target}: {e}",
        )


@app.post("/files/write", response_model=FileWriteResponse)
async def write_file(req: FileWriteRequest) -> FileWriteResponse:
    """Atomically writes UTF-8 text content to a file in the sandbox filesystem."""
    try:
        target = _resolve_sandbox_path(req.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    tmp_path: Optional[Path] = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=str(target.parent),
            prefix=".vs_write_",
            encoding="utf-8",
            delete=False,
        ) as tf:
            tf.write(req.content)
            tmp_path = Path(tf.name)
        os.replace(tmp_path, target)
        tmp_path = None
        encoded = req.content.encode("utf-8")
        return FileWriteResponse(
            path=str(target),
            ok=True,
            bytes_written=len(encoded),
            lines=len(req.content.splitlines()),
        )
    except Exception as e:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        return FileWriteResponse(
            path=str(target),
            ok=False,
            error=f"Error writing file {target}: {type(e).__name__}: {e}",
        )


async def _scrape_with_httpx(url: str, timeout_sec: int) -> tuple[int, str, str]:
    """Tier-1 fast HTTP scrape using httpx."""
    import httpx

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(
        timeout=float(timeout_sec),
        follow_redirects=True,
        headers=headers,
    ) as client:
        resp = await client.get(url)
        final_url = str(resp.url)
        _validate_scrape_url(final_url)
        return resp.status_code, final_url, resp.text


async def _scrape_with_playwright(url: str, timeout_sec: int) -> tuple[int, str, str]:
    """Tier-2 headless Chromium scrape using Playwright."""
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        try:
            page = await browser.new_page()
            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=timeout_sec * 1000,
            )
            try:
                await page.wait_for_load_state("networkidle", timeout=min(5000, timeout_sec * 1000))
            except Exception:
                pass
            final_url = page.url
            _validate_scrape_url(final_url)
            html = await page.content()
            status = response.status if response else 200
            return status, final_url, html
        finally:
            await browser.close()


@app.post("/scrape", response_model=ScrapeResponse)
async def scrape_url(req: ScrapeRequest) -> ScrapeResponse:
    """Fetches a public URL and returns clean Markdown (intended for EgressEnabled web pool)."""
    try:
        validated_url = _validate_scrape_url(req.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    tier_used = "fast_http"
    status_code = 0
    canonical_url = validated_url
    html = ""

    if not req.use_playwright:
        try:
            status_code, canonical_url, html = await _scrape_with_httpx(validated_url, req.timeout_sec)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as exc:
            # Try Playwright fallback if fast HTTP fails (unless network is disabled)
            try:
                tier_used = "playwright_chromium"
                status_code, canonical_url, html = await _scrape_with_playwright(validated_url, req.timeout_sec)
            except Exception:
                raise HTTPException(status_code=502, detail=f"Failed to scrape {validated_url}: {exc}")

    need_playwright = req.use_playwright or (
        tier_used == "fast_http" and (status_code in (403, 429) or len(html.strip()) < 200)
    )
    if need_playwright:
        try:
            pw_status, pw_url, pw_html = await _scrape_with_playwright(validated_url, req.timeout_sec)
            if pw_html.strip():
                tier_used = "playwright_chromium"
                status_code, canonical_url, html = pw_status, pw_url, pw_html
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as exc:
            if req.use_playwright or not html:
                raise HTTPException(status_code=502, detail=f"Playwright scrape failed for {validated_url}: {exc}")

    title, markdown = _html_to_title_and_markdown(html)
    return ScrapeResponse(
        url=validated_url,
        canonical_url=canonical_url,
        status_code=status_code,
        title=title,
        markdown=markdown,
        html=html if req.include_html else None,
        tier_used=tier_used,
    )
