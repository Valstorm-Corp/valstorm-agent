"""Lightweight Multimodal Vision & Image Analysis Tool for Valstorm Agent Runtime.

Provides:
- analyze_image: Analyzes local screenshots, UI mockups, and images using cloud multimodal
  models (Gemini, OpenAI, Anthropic) or macOS Apple Vision OCR without heavy local ML dependencies.
- vision_analyze: Alias for analyze_image.
"""

import asyncio
import base64
import contextvars
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from core.keystore import KeyStore
from core.models import Message
from core.tools import ToolRegistry, tool
import tempfile
from providers.base import IMAGE_EXT_MIME_MAP, resolve_image_source

logger = logging.getLogger("vsagent.tools.vision")

_VISION_PROVIDER_OVERRIDE: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "_VISION_PROVIDER_OVERRIDE", default=None
)
_ACTIVE_VISION_PROVIDER: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "_ACTIVE_VISION_PROVIDER", default=None
)


def set_vision_provider_override(provider: Optional[Any]) -> None:
    """Sets a context-scoped provider override for testing vision execution."""
    _VISION_PROVIDER_OVERRIDE.set(provider)


def set_active_vision_provider(provider: Optional[Any]) -> contextvars.Token:
    """Binds the active ReActEngine provider for nested vision tool execution."""
    return _ACTIVE_VISION_PROVIDER.set(provider)


def reset_active_vision_provider(token: contextvars.Token) -> None:
    """Resets the active ReActEngine provider contextvar after tool execution."""
    _ACTIVE_VISION_PROVIDER.reset(token)


def _get_scoped_valstorm_auth() -> Optional[Tuple[str, str]]:
    """Returns request-scoped (token, base_url) for the Valstorm AI gateway if active."""
    try:
        from tools.valstorm_client import get_current_valstorm_auth
        return get_current_valstorm_auth()
    except Exception:
        return None


def _is_hipaa_mode_active() -> bool:
    """Checks whether HIPAA mode is active in the current execution context."""
    try:
        from core.hipaa_policy import is_active_hipaa_context
        return bool(is_active_hipaa_context())
    except Exception:
        return False


def _get_vision_providers(
    preferred_provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[Tuple[Any, str, str]]:
    """Returns an ordered list of (provider_instance, provider_name, model_name) candidates.

    Resolution order:
      1. Explicit `_VISION_PROVIDER_OVERRIDE` (tests/benchmarks).
      2. Active runtime provider (`_ACTIVE_VISION_PROVIDER`, propagated from ReActEngine).
      3. Request-scoped Valstorm Managed AI Gateway (`backend="valstorm"`).
      4. Direct GCP Vertex AI / GEAP (`backend="vertex"` on `location="us"` by default)
         whenever enterprise credentials are configured (no AI Studio key required).
      5. KeyStore BYOK providers (`gemini` via AI Studio, `openai`, `anthropic`) — skipped
         when `hipaa_mode` is active to remain fail-closed inside BAA boundaries.
    """
    vision_model = (os.getenv("VALSTORM_VISION_MODEL") or "gemini-flash-latest").strip()

    override = _VISION_PROVIDER_OVERRIDE.get()
    if override is not None:
        return [(override, "custom", getattr(override, "default_model", None) or vision_model)]

    candidates: List[Tuple[Any, str, str]] = []
    hipaa_active = _is_hipaa_mode_active()
    from providers.policy import is_provider_allowed

    # 1. Active ReActEngine provider (already configured for the session/org)
    active = _ACTIVE_VISION_PROVIDER.get()
    if active is not None and (hasattr(active, "generate") or hasattr(active, "generate_response")):
        active_name = getattr(active, "provider_name", None) or "active"
        active_model = getattr(active, "default_model", None) or vision_model
        candidates.append((active, str(active_name), str(active_model)))

    # 2. Request-scoped Valstorm Managed AI Gateway
    scoped_auth = _get_scoped_valstorm_auth()
    if scoped_auth and scoped_auth[0] and scoped_auth[1] and is_provider_allowed("valstorm")[0]:
        from providers.gemini import GeminiProvider
        token, base_url = scoped_auth
        ai_base = base_url.rstrip("/")
        if not ai_base.endswith("/v1") and "/v1/" not in ai_base:
            ai_base = f"{ai_base}/v1"
        if not ai_base.endswith("/ai/gemini"):
            if ai_base.endswith("/ai"):
                ai_base = f"{ai_base}/gemini"
            else:
                ai_base = f"{ai_base}/ai/gemini"
        candidates.append((
            GeminiProvider(api_key=token, backend="valstorm", valstorm_base_url=ai_base),
            "valstorm",
            vision_model,
        ))

    # 3. Direct Vertex AI / GEAP (works without GEMINI_API_KEY and is HIPAA BAA-covered on `us`)
    from providers.gemini import GeminiProvider
    if GeminiProvider.is_enterprise_mode() and is_provider_allowed("gemini", backend="vertex")[0]:
        candidates.append((GeminiProvider(backend="vertex"), "gemini", vision_model))

    # 4. Azure AI Foundry (HIPAA BAA-covered when endpoint + key are configured and allowed)
    if is_provider_allowed("azure")[0]:
        az_endpoint = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT") or os.getenv("AZURE_OPENAI_ENDPOINT")
        az_key = KeyStore().get_api_key("azure")
        if az_endpoint and az_key:
            from providers.openai import OpenAIProvider
            az_model = (
                os.getenv("AZURE_AI_FOUNDRY_MODEL")
                or os.getenv("AZURE_OPENAI_DEPLOYMENT")
                or "gpt-4o"
            )
            candidates.append((
                OpenAIProvider(api_key=az_key, default_model=az_model, base_url=az_endpoint, provider_name="azure"),
                "azure",
                az_model,
            ))

    # 5. KeyStore fallback (strictly skipped under hipaa_mode or when blocked by VALSTORM_ALLOWED_AI_PROVIDERS)
    if not hipaa_active:
        keystore = KeyStore()
        order = []
        if preferred_provider:
            order.append(preferred_provider.lower())
        for p in ["gemini", "openai", "anthropic"]:
            if p not in order:
                order.append(p)

        for prov in order:
            resolved_key = keystore.get_api_key(prov, override_key=api_key if prov == preferred_provider else None)
            if resolved_key:
                if prov in ("gemini", "google"):
                    if is_provider_allowed("gemini", backend="aistudio")[0]:
                        candidates.append((GeminiProvider(api_key=resolved_key, backend="aistudio"), "gemini", vision_model))
                elif prov in ("openai", "chatgpt"):
                    if is_provider_allowed("openai")[0]:
                        from providers.openai import OpenAIProvider
                        candidates.append((OpenAIProvider(api_key=resolved_key), "openai", "gpt-4o"))
                elif prov in ("anthropic", "claude"):
                    if is_provider_allowed("anthropic")[0]:
                        from providers.anthropic import AnthropicProvider
                        candidates.append((AnthropicProvider(api_key=resolved_key), "anthropic", "claude-sonnet-4-5"))

    return candidates


def _get_vision_provider(
    preferred_provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[Optional[Any], str, str]:
    """Resolves primary provider instance, provider name, and default vision model name."""
    candidates = _get_vision_providers(preferred_provider=preferred_provider, api_key=api_key)
    if candidates:
        return candidates[0]
    return None, "", ""


def _extract_image_metadata(file_path: Path) -> Dict[str, Any]:
    """Extracts lightweight image metadata (dimensions, format, size) without heavy ML dependencies."""
    meta: Dict[str, Any] = {
        "filename": file_path.name,
        "extension": file_path.suffix.lower(),
        "size_bytes": file_path.stat().st_size,
    }
    size_kb = meta["size_bytes"] / 1024
    if size_kb < 1024:
        meta["size_str"] = f"{size_kb:.1f} KB"
    else:
        meta["size_str"] = f"{size_kb / 1024:.2f} MB"

    try:
        from PIL import Image as PILImage
        with PILImage.open(file_path) as img:
            meta["width"], meta["height"] = img.size
            meta["format"] = img.format
            meta["mode"] = img.mode
    except Exception:
        pass

    return meta


def _macos_native_ocr(image_path: Path) -> Optional[str]:
    """Uses macOS Apple Vision framework via swift CLI for zero-overhead local OCR."""
    if sys.platform != "darwin" or not shutil.which("swift"):
        return None

    resolved_escaped = str(image_path.resolve()).replace('"', '\\"')
    swift_script = f"""
import Foundation
import Vision
import AppKit

let url = URL(fileURLWithPath: "{resolved_escaped}")
guard let image = NSImage(contentsOf: url),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {{
    exit(1)
}}

let request = VNRecognizeTextRequest {{ req, err in
    guard let results = req.results as? [VNRecognizedTextObservation] else {{ return }}
    for obs in results {{
        guard let candidate = obs.topCandidates(1).first else {{ continue }}
        print(candidate.string)
    }}
}}
request.recognitionLevel = .accurate
let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
try? handler.perform([request])
"""
    try:
        proc = subprocess.run(
            ["swift", "-e", swift_script],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception as e:
        logger.debug(f"macOS Swift Vision OCR failed: {e}")
    return None


@tool
async def analyze_image(
    path: str,
    prompt: Optional[str] = None,
    detail: Optional[str] = "high",
) -> str:
    """Inspects and visually analyzes an image file (business card, screenshot, diagram, UI mockup, photo, document) using multimodal vision.

    Supports:
      - Cloud VFS files: 'cloud://file_123' or 'file_123'
      - Local disk paths: '/path/to/image.png' or 'image.jpg'
      - Direct HTTP/HTTPS URLs: 'https://example.com/card.png'
      - Base64 data URIs: 'data:image/png;base64,...'

    Use this tool whenever you need to inspect an image from cloud VFS or disk, read text from a business card,
    diagnose visual UI bugs, read text/layout from a screenshot, or analyze charts and diagrams.

    Args:
        path: Path or URI to the image file (e.g. 'cloud://file_dxXdv2qwweaj6QFx', 'file_123', 'screenshot.png', 'ui_mockup.jpg').
        prompt: Specific question or instruction for analyzing the image (e.g. 'Extract all business card details: Name, Title, Company, Phone, Email, Address, Website').
        detail: Detail level ('high', 'low', or 'auto'). Defaults to 'high'.

    Returns:
        A rich visual analysis and complete OCR extraction of the image content.
    """
    clean_path = (path or "").strip()
    if not clean_path:
        return "Error: An image file path must be provided for analyze_image."

    target_path = Path(os.path.expanduser(clean_path)).resolve()
    temp_file_created = False
    temp_file_path = None

    if not target_path.is_file():
        # Attempt to resolve from cloud://, VFS file_id, HTTP(S) URL, or Base64
        resolved_img = resolve_image_source(clean_path)
        if not resolved_img:
            return f"Error: Image file not found at '{clean_path}' (resolved to '{target_path}')."

        raw_bytes, mime_type = resolved_img
        # Infer extension from mime
        ext = ".jpg"
        for e, m in IMAGE_EXT_MIME_MAP.items():
            if m == mime_type:
                ext = e
                break

        try:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="vs_vision_", suffix=ext)
            with os.fdopen(tmp_fd, "wb") as f:
                f.write(raw_bytes)
            target_path = Path(tmp_name).resolve()
            temp_file_created = True
            temp_file_path = tmp_name
        except Exception as e:
            return f"Error: Could not write remote image buffer to temporary file: {e}"

    ext = target_path.suffix.lower()
    if ext not in IMAGE_EXT_MIME_MAP:
        if temp_file_created and temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass
        supported = ", ".join(IMAGE_EXT_MIME_MAP.keys())
        return f"Error: Unsupported image extension '{ext}'. Supported formats: {supported}."

    try:
        meta = await asyncio.to_thread(_extract_image_metadata, target_path)
        dim_str = f" | {meta['width']}x{meta['height']} px" if "width" in meta and "height" in meta else ""
        header_meta = f"{meta['filename']} ({meta.get('format', ext.lstrip('.').upper())}{dim_str} | {meta['size_str']})"

        instruction = (prompt or "").strip()
        if not instruction:
            instruction = (
                "Analyze this image and describe what you see in detail, including visual layout, "
                "UI components, text content, colors, and any visual defects or errors."
            )

        # Multimodal LLM Vision Call (iterates ordered candidates on failure)
        candidates = _get_vision_providers()

        if candidates:
            errors: List[str] = []
            msg = Message(
                role="user",
                content=instruction,
                images=[str(target_path)],
            )
            for provider_inst, prov_name, default_model in candidates:
                try:
                    if hasattr(provider_inst, "generate"):
                        res = await provider_inst.generate([msg], model=default_model)
                        response_msg = res[0] if isinstance(res, tuple) else res
                    elif hasattr(provider_inst, "generate_response"):
                        res = await provider_inst.generate_response([msg], model=default_model)
                        response_msg = res[0] if isinstance(res, tuple) else res
                    else:
                        raise AttributeError(f"Provider {prov_name} has no generate method")
                    body = getattr(response_msg, "content", None) or str(response_msg)

                    return f"🖼️ [Visual Analysis - {prov_name.capitalize()} Vision]\nFile: {header_meta}\n\n{body}"
                except Exception as e:
                    logger.warning("Vision provider %s (%s) failed: %s", prov_name, default_model, e)
                    errors.append(f"{prov_name}: {e}")
            logger_err = " | ".join(errors) if errors else "All vision providers failed."
        else:
            logger_err = "No cloud multimodal provider configured (Vertex/GEAP, Valstorm Gateway, GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."

        # Fallback to macOS Apple Vision OCR
        ocr_text = await asyncio.to_thread(_macos_native_ocr, target_path)
        if ocr_text:
            return (
                f"🖼️ [Visual Inspection - macOS Apple Vision Native OCR]\n"
                f"File: {header_meta}\n"
                f"Note: Cloud multimodal inference unavailable ({logger_err}). Extracted on-device OCR text:\n\n"
                f"--- Extracted Text ---\n"
                f"{ocr_text}"
            )

        return (
            f"🖼️ [Image Metadata]\n"
            f"File: {header_meta}\n"
            f"Path: {target_path}\n\n"
            f"Note: Could not run visual inference: {logger_err}"
        )
    finally:
        if temp_file_created and temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass


@tool
async def vision_analyze(
    path: str,
    prompt: Optional[str] = None,
    detail: Optional[str] = "high",
) -> str:
    """Inspects and visually analyzes an image file (screenshot, business card, diagram, UI mockup). Alias for analyze_image.

    Supports:
      - Cloud VFS files: 'cloud://file_123' or 'file_123'
      - Local disk paths: '/path/to/image.png' or 'image.jpg'
      - Direct HTTP/HTTPS URLs: 'https://example.com/card.png'
      - Base64 data URIs: 'data:image/png;base64,...'

    Args:
        path: Path or URI to the image file (e.g. 'cloud://file_dxXdv2qwweaj6QFx', 'file_123', 'screenshot.png').
        prompt: Specific question or instruction for analyzing the image.
        detail: Detail level ('high', 'low', or 'auto'). Defaults to 'high'.

    Returns:
        A rich visual analysis and OCR extraction of the image.
    """
    return await analyze_image(path=path, prompt=prompt, detail=detail)


def create_vision_tools() -> List[Any]:
    """Returns the list of vision analysis tools."""
    return [analyze_image, vision_analyze]


def register_vision_tools(registry: ToolRegistry) -> ToolRegistry:
    """Registers vision analysis tools into the provided ToolRegistry."""
    for tool_fn in create_vision_tools():
        registry.register(tool_fn)
    return registry
