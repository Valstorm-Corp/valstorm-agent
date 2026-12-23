"""Gemini provider adapter implementing BaseProvider."""

from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union
import re
import uuid

from core.models import Message, StreamEvent, StreamEventType, ToolCall, UsageMetadata, collapse_repeating_text
from core.retry import execute_stream_with_retry, execute_with_retry, is_retryable_error
from providers.base import BaseProvider, extract_and_resolve_images

# Eagerly import google.genai and websockets client modules at module load time so a long-running
# daemon process never hits a split-brain ImportError (e.g. StatusLineTooLong) if `uv tool upgrade`
# mutates site-packages on disk before the first chat turn executes.
try:
    from google import genai as _preload_genai  # noqa: F401
    from google.genai import types as _preload_genai_types  # noqa: F401
    import websockets.exceptions as _preload_ws_exc  # noqa: F401
    import websockets.client as _preload_ws_client  # noqa: F401
except Exception:
    pass


def _normalize_gemini_finish(raw: Any) -> Optional[str]:
    """Maps Gemini FinishReason enums/strings to the runtime's normalized vocabulary."""
    if raw is None:
        return None
    name = getattr(raw, "name", None)
    if not isinstance(name, str):
        name = raw if isinstance(raw, str) else None
    if not name:
        return None
    name = name.upper().split(".")[-1]
    if name in ("STOP", "FINISH_REASON_UNSPECIFIED"):
        return "stop"
    if name == "MAX_TOKENS":
        return "length"
    if "MALFORMED" in name or name in ("UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS"):
        return "malformed_tool_call"
    if name in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"):
        return "safety"
    return name.lower()


_GEMINI_RE = re.compile(r"^(google/)?gemini-[a-z0-9.\-]+$", re.IGNORECASE)

VERTEX_MODEL_MAP: Dict[str, str] = {
    "gemini-flash-latest": "gemini-4-hydrogen",
    "gemini-flash-lite-latest": "gemini-3.5-flash-lite",
    "gemini-pro-latest": "gemini-4-neon",
}

def is_gemini_model(model_name: Optional[str]) -> bool:
    """True if the model name belongs to the Gemini family."""
    if not model_name:
        return False
    return bool(_GEMINI_RE.match(model_name.lower()))

def _as_str(val: Any) -> Optional[str]:
    return val if isinstance(val, str) and val else None


def _as_int(val: Any) -> Optional[int]:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _error_status(exc: BaseException) -> Optional[int]:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    val = getattr(resp, "status_code", None)
    return val if isinstance(val, int) else None


class GeminiProvider(BaseProvider):
    """Provider adapter for Google Gemini models via google-genai SDK.

    Backends (``backend`` arg, or VALSTORM_GEMINI_BACKEND env):
      - "aistudio": Gemini Developer API with an API key.
      - "vertex":   Vertex AI / Gemini Enterprise with Google credentials.
      - "valstorm": Valstorm API Gemini pass-through (/v1/ai/gemini/...). The request is
                    forwarded to Google in Gemini's native format, so thought signatures,
                    text + tool-call parts, ids and streaming survive unchanged. Falls back to
                    the OpenAI-compatible gateway automatically if the pass-through route is
                    not deployed yet.
      - None/"auto": legacy auto-detection (Vertex when Google credentials are present).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "gemini-flash-latest",
        client: Optional[Any] = None,
        backend: Optional[str] = None,
        valstorm_base_url: Optional[str] = None,
        compat_provider: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(api_key=api_key, default_model=default_model, **kwargs)
        self._client = client
        self._injected_client = client is not None
        self.backend = (backend or "").strip().lower() or None
        self.valstorm_base_url = valstorm_base_url.rstrip("/") if valstorm_base_url else None
        self._compat_provider = compat_provider
        self._passthrough_unavailable = False
        self._thinking_disabled = False
        self._compiled_tools_cache: Dict[str, List[Any]] = {}
        self._prefix_cache_handles: Dict[str, Dict[str, Any]] = {}
        self._explicit_cache_unsupported_models: set[str] = set()

    @property
    def provider_name(self) -> str:
        return "valstorm" if self.backend == "valstorm" else "gemini"

    @staticmethod
    def is_enterprise_mode() -> bool:
        """Determines whether Gemini Enterprise / Vertex AI mode is active.

        VALSTORM_GEMINI_BACKEND=aistudio|vertex overrides auto-detection explicitly. Without it,
        the presence of Google credentials (including ~/.valstorm/gcp/valstorm-gemini-enterprise-sa.json)
        selects Vertex, which silently ignores any AI Studio key.
        """
        import os
        explicit = os.getenv("VALSTORM_GEMINI_BACKEND", "").strip().lower()
        if explicit in ("aistudio", "ai-studio", "developer", "api-key", "apikey"):
            return False
        if explicit in ("vertex", "enterprise", "geap"):
            return True
        use_ent = os.getenv("GOOGLE_GENAI_USE_ENTERPRISE", "").strip().lower()
        use_vtx = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
        if use_ent in ("true", "1", "yes") or use_vtx in ("true", "1", "yes"):
            return True
        if use_ent in ("false", "0", "no") or use_vtx in ("false", "0", "no"):
            return False
        if os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON"):
            return True
        gac = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        if gac and os.path.isfile(gac):
            return True
        default_sa = os.path.expanduser("~/.valstorm/gcp/valstorm-gemini-enterprise-sa.json")
        if os.path.isfile(default_sa):
            return True
        return False

    def backend_label(self) -> str:
        """Human-readable backend actually used for requests."""
        if self.backend == "valstorm":
            return "valstorm-compat" if self._passthrough_unavailable else "valstorm-passthrough"
        if self.backend == "vertex":
            return "vertex"
        if self.backend == "aistudio":
            return "aistudio"
        return "vertex" if self.is_enterprise_mode() else "aistudio"

    # ------------------------------------------------------------------ thinking
    def _thinking_config(
        self,
        model_name: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Optional[Any]:
        """Explicit thinking level (reasoning_effort or VALSTORM_THINKING_LEVEL, default "high"; "off" to omit).

        Backends apply different defaults when none is sent, which is one reason agent effort
        changed between AI Studio and Vertex. Falls back to HIGH if the SDK lacks MEDIUM, and the
        caller disables it entirely if the model rejects the setting.
        """
        import os
        from google.genai import types

        if self._thinking_disabled:
            return None
        m_lower = str(model_name or "").lower()
        if "lite" in m_lower:
            return None
        ctx_effort = (getattr(self, "_request_context", None) or {}).get("reasoning_effort")
        raw_effort = reasoning_effort if reasoning_effort is not None else (ctx_effort or os.getenv("VALSTORM_THINKING_LEVEL") or "high")
        level = str(raw_effort).strip().upper()
        if level in ("", "OFF", "DISABLED", "0", "FALSE", "DEFAULT", "AUTO"):
            return None
        if level == "MED":
            level = "MEDIUM"
        if level in ("NONE", "MINIMAL"):
            level = "LOW"
        for candidate in (level, "HIGH"):
            try:
                return types.ThinkingConfig(thinking_level=candidate)
            except Exception:
                continue
        return None

    @staticmethod
    def _is_thinking_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return ("thinking" in msg or "thinking_level" in msg or "thinkinglevel" in msg) and (
            _error_status(exc) in (400, None) or "invalid" in msg
        )

    @staticmethod
    def _compute_prefix_cache_key(
        model_name: str,
        system_instruction: Optional[str],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Tuple[str, str, int]:
        """Returns (prefix_cache_key, tools_hash, total_prefix_chars) deterministically."""
        import hashlib
        import json

        tools_canonical = json.dumps(tools or [], sort_keys=True, ensure_ascii=False)
        tools_hash = hashlib.sha256(tools_canonical.encode("utf-8")).hexdigest()[:24]
        sys_str = system_instruction or ""
        raw_prefix = f"{model_name}||{sys_str}||{tools_hash}"
        prefix_key = hashlib.sha256(raw_prefix.encode("utf-8")).hexdigest()[:32]
        return prefix_key, tools_hash, len(sys_str) + len(tools_canonical)

    async def _resolve_or_create_cached_content(
        self,
        client: Any,
        model_name: str,
        system_instruction: Optional[str],
        tools: Optional[List[Dict[str, Any]]],
        gemini_tools: Optional[List[Any]],
        kwargs: Dict[str, Any],
    ) -> Optional[str]:
        """Resolves an active Gemini CachedContent handle or creates one when prefix exceeds threshold."""
        import os
        import time
        from google.genai import types

        explicit_flag = kwargs.get("enable_explicit_cache")
        if explicit_flag is None:
            env_flag = os.environ.get("VALSTORM_GEMINI_EXPLICIT_CACHE", "").strip().lower()
            explicit_flag = env_flag in ("1", "true", "yes", "on")
        if (
            not explicit_flag
            or model_name in self._explicit_cache_unsupported_models
            or model_name.lower().startswith("gemini-4")
        ):
            return None

        prefix_key, _, prefix_chars = self._compute_prefix_cache_key(model_name, system_instruction, tools)
        min_chars = int(kwargs.get("min_cache_chars", 12_000))
        if prefix_chars < min_chars:
            return None

        now = time.time()
        existing = self._prefix_cache_handles.get(prefix_key)
        if existing and existing.get("expires_at", 0) > now + 30:
            existing["hits"] = int(existing.get("hits", 0)) + 1
            return str(existing["name"])

        ttl_sec = int(kwargs.get("cache_ttl_sec") or os.environ.get("VALSTORM_GEMINI_CACHE_TTL_SEC", "1800"))
        try:
            caches_api = getattr(getattr(client, "aio", None), "caches", None)
            if caches_api is None or not hasattr(caches_api, "create"):
                return None
            cache_cfg_kwargs: Dict[str, Any] = {"ttl": f"{ttl_sec}s"}
            if system_instruction:
                cache_cfg_kwargs["system_instruction"] = system_instruction
            if gemini_tools:
                cache_cfg_kwargs["tools"] = gemini_tools
            created = await caches_api.create(
                model=model_name,
                config=types.CreateCachedContentConfig(**cache_cfg_kwargs),
            )
            cache_name = getattr(created, "name", None)
            if cache_name:
                self._prefix_cache_handles[prefix_key] = {
                    "name": str(cache_name),
                    "model": model_name,
                    "prefix_chars": prefix_chars,
                    "created_at": now,
                    "expires_at": now + ttl_sec,
                    "hits": 0,
                }
                return str(cache_name)
        except Exception:
            self._explicit_cache_unsupported_models.add(model_name)
        return None

    def _build_config(self, system_instruction: Optional[str], gemini_tools: Optional[List[Any]], kwargs: Dict[str, Any]) -> Any:
        from google.genai import types

        config_args: Dict[str, Any] = {}
        cached_content_handle = kwargs.get("cached_content")
        if cached_content_handle:
            # When using an explicit CachedContent handle, Gemini forbids re-sending system_instruction or tools
            config_args["cached_content"] = cached_content_handle
        else:
            if system_instruction:
                config_args["system_instruction"] = system_instruction
            if gemini_tools:
                effective_tools = list(gemini_tools)
                # Disable GEAP / Vertex AI Google Search Grounding in hipaa_mode
                explicit_hipaa = kwargs.get("hipaa_mode")
                if explicit_hipaa is None:
                    try:
                        from core.hipaa_policy import get_active_hipaa_context

                        hipaa_active, _ = get_active_hipaa_context()
                    except Exception:
                        hipaa_active = False
                else:
                    hipaa_active = bool(explicit_hipaa)

                if hipaa_active:
                    filtered_tools = []
                    for t_obj in effective_tools:
                        if isinstance(t_obj, dict):
                            cleaned = {
                                k: v
                                for k, v in t_obj.items()
                                if k not in ("googleSearch", "google_search", "googleSearchRetrieval", "google_search_retrieval")
                            }
                            if cleaned:
                                filtered_tools.append(cleaned)
                        else:
                            has_gs = getattr(t_obj, "google_search", None) is not None
                            has_gsr = getattr(t_obj, "google_search_retrieval", None) is not None
                            if has_gs or has_gsr:
                                fds = getattr(t_obj, "function_declarations", None)
                                if fds:
                                    filtered_tools.append(types.Tool(function_declarations=fds))
                            else:
                                filtered_tools.append(t_obj)
                    effective_tools = filtered_tools
                if effective_tools:
                    config_args["tools"] = effective_tools
        for k in ("temperature", "top_p", "top_k", "max_output_tokens"):
            if k in kwargs:
                config_args[k] = kwargs[k]
        thinking = self._thinking_config(
            model_name=kwargs.get("model"),
            reasoning_effort=kwargs.get("reasoning_effort"),
        )
        if thinking is not None:
            config_args["thinking_config"] = thinking
        if self.backend == "valstorm":
            ctx = getattr(self, "_request_context", None) or {}
            chat_id = ctx.get("chat_id")
            effort = kwargs.get("reasoning_effort") or ctx.get("reasoning_effort")
            if chat_id or effort:
                token = self.api_key or ""
                auth_header = token if token.startswith("Bearer ") else f"Bearer {token}"
                hdrs: Dict[str, str] = {"Authorization": auth_header}
                if chat_id:
                    hdrs["X-Valstorm-Chat-Id"] = str(chat_id)
                if effort:
                    norm_eff = "medium" if str(effort).strip().lower() == "med" else str(effort).strip().lower()
                    hdrs["X-Valstorm-Thinking-Level"] = norm_eff
                config_args["http_options"] = types.HttpOptions(headers=hdrs)
        return types.GenerateContentConfig(**config_args) if config_args else None

    # ------------------------------------------------------------------ valstorm helpers
    def _get_compat_provider(self) -> Any:
        if self._compat_provider is None:
            from providers.openai import OpenAIProvider

            env_base = os.environ.get("VALSTORM_BASE_URL") or os.environ.get("VALSTORM_API_URL")
            default_gemini_base = f"{env_base.rstrip('/')}/ai/gemini" if env_base else "https://api.valstorm.com/v1/ai/gemini"
            base = self.valstorm_base_url or default_gemini_base
            compat_base = base[: -len("/gemini")] if base.endswith("/gemini") else base
            self._compat_provider = OpenAIProvider(
                api_key=self.api_key,
                default_model=self.default_model,
                base_url=compat_base,
                provider_name="valstorm",
            )
        ctx = getattr(self, "_request_context", None) or {}
        if ctx and hasattr(self._compat_provider, "set_request_context"):
            self._compat_provider.set_request_context(**ctx)
        return self._compat_provider

    async def _close_client_async(self, client: Optional[Any] = None) -> None:
        """Closes a Google GenAI client and its underlying httpx/aiohttp pools."""
        target = client if client is not None else self._client
        if target is None:
            return
        if target is self._client:
            self._client = None
        if getattr(self, "_injected_client", False):
            return
        try:
            aio = getattr(target, "aio", None)
            if aio is not None and callable(getattr(aio, "aclose", None)):
                await aio.aclose()
        except Exception:
            pass
        try:
            if callable(getattr(target, "close", None)):
                target.close()
        except Exception:
            pass

    async def aclose(self) -> None:
        """Closes owned GenAI and compat HTTP clients to prevent socket leaks."""
        await self._close_client_async()
        compat = getattr(self, "_compat_provider", None)
        if compat is not None and callable(getattr(compat, "aclose", None)):
            try:
                await compat.aclose()
            except Exception:
                pass

    async def _refresh_valstorm_token(self) -> bool:
        try:
            from tools.valstorm_client import resolve_valstorm_auth_context, refresh_valstorm_tokens_async

            _, base_url, refresh_token, auth_file = resolve_valstorm_auth_context()
            if not refresh_token:
                return False
            tokens = await refresh_valstorm_tokens_async(base_url, refresh_token, auth_file_path=auth_file)
            if tokens:
                self.api_key = tokens[0]
                await self._close_client_async()
                if self._compat_provider is not None:
                    self._compat_provider.api_key = tokens[0]
                    if callable(getattr(self._compat_provider, "aclose", None)):
                        await self._compat_provider.aclose()
                    else:
                        self._compat_provider._client = None
                return True
        except Exception:
            pass
        return False

    def _get_client(self) -> Any:
        """Get or initialize the Google GenAI async client."""
        if self._client is not None:
            return self._client
        import os
        from google import genai

        if self.backend == "valstorm":
            from google.genai import types

            env_base = os.environ.get("VALSTORM_BASE_URL") or os.environ.get("VALSTORM_API_URL")
            default_gemini_base = f"{env_base.rstrip('/')}/ai/gemini" if env_base else "https://api.valstorm.com/v1/ai/gemini"
            base = self.valstorm_base_url or default_gemini_base
            token = self.api_key or ""
            auth_header = token if token.startswith("Bearer ") else f"Bearer {token}"
            self._client = genai.Client(
                vertexai=False,
                api_key="valstorm-managed",
                http_options=types.HttpOptions(base_url=base, headers={"Authorization": auth_header}),
            )
            return self._client

        use_vertex = self.backend == "vertex" or (self.backend != "aistudio" and self.is_enterprise_mode())

        if use_vertex:
            creds = None
            sa_project_id = None
            gac_json = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
            if gac_json:
                try:
                    import json
                    from google.oauth2.service_account import Credentials
                    info = json.loads(gac_json)
                    sa_project_id = info.get("project_id")
                    creds = Credentials.from_service_account_info(
                        info,
                        scopes=["https://www.googleapis.com/auth/cloud-platform"]
                    )
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).error("Failed to load GOOGLE_APPLICATION_CREDENTIALS_JSON: %s", e)

            if not creds and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
                default_sa = os.path.expanduser("~/.valstorm/gcp/valstorm-gemini-enterprise-sa.json")
                if os.path.isfile(default_sa):
                    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = default_sa

            if not sa_project_id:
                gac_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
                if gac_path and os.path.isfile(gac_path):
                    try:
                        import json
                        with open(gac_path, "r", encoding="utf-8") as _f:
                            sa_project_id = json.load(_f).get("project_id")
                    except Exception:
                        pass

            project = (
                os.getenv("GOOGLE_CLOUD_PROJECT")
                or os.getenv("VALSTORM_GCP_PROJECT")
                or sa_project_id
                or "valstorm-gemini"
            )
            location = (
                os.getenv("GOOGLE_CLOUD_LOCATION")
                or os.getenv("VALSTORM_GCP_LOCATION")
                or "us"
            )
            client_kwargs = {
                "vertexai": True,
                "project": project,
                "location": location,
            }
            if creds:
                client_kwargs["credentials"] = creds
            self._client = genai.Client(**client_kwargs)
        else:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _format_tools(self, tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Any]]:
        """Convert standard or OpenAI-format tool schemas into Gemini FunctionDeclarations (cached by SHA-256)."""
        if not tools:
            return None

        import hashlib
        import json
        from google.genai import types

        try:
            tools_canonical = json.dumps(tools, sort_keys=True, ensure_ascii=False)
            tools_hash = hashlib.sha256(tools_canonical.encode("utf-8")).hexdigest()[:24]
            cached = self._compiled_tools_cache.get(tools_hash)
            if cached is not None:
                return cached
        except Exception:
            tools_hash = None

        function_declarations: List[types.FunctionDeclaration] = []
        for t in tools:
            # Handle OpenAI wrapper format {"type": "function", "function": {...}}
            if "function" in t and isinstance(t["function"], dict):
                f_data = t["function"]
            else:
                f_data = t

            name = f_data.get("name", "")
            description = f_data.get("description", "")
            parameters = f_data.get("parameters")

            # Clean parameters schema if needed
            decl_kwargs: Dict[str, Any] = {
                "name": name,
                "description": description,
            }
            if parameters:
                decl_kwargs["parameters"] = parameters

            function_declarations.append(types.FunctionDeclaration(**decl_kwargs))

        compiled = [types.Tool(function_declarations=function_declarations)]
        if tools_hash:
            self._compiled_tools_cache[tools_hash] = compiled
        return compiled

    def _format_messages(self, messages: List[Message], model_name: Optional[str] = None) -> Tuple[Optional[str], List[Any]]:
        """Convert unified Message list into system_instruction and Gemini Content objects."""
        import hashlib
        import json
        import os
        from google.genai import types
        from core.sanitizer import sanitize_messages

        messages = sanitize_messages(messages)

        system_parts: List[str] = []
        for msg in messages:
            if msg.role == "system" and msg.content:
                system_parts.append(msg.content.strip())
        system_instruction = "\n\n".join(system_parts) if system_parts else None

        raw_contents: List[types.Content] = []
        unsigned_call_ids: set = set()
        unsigned_tool_names: set = set()

        # Identify which user messages carry multimodal attachments so we only inline binary payloads
        # for the most recent N visual user turns (preventing historical multi-MB screenshot re-bundling
        # across long conversations while preserving text references for on-demand analyze_image calls).
        max_image_turns = int(os.environ.get("VALSTORM_MAX_IMAGE_TURNS", "2"))
        max_images_per_req = int(os.environ.get("VALSTORM_MAX_IMAGES_PER_REQUEST", "6"))
        user_msg_indices_with_images: List[int] = []
        for idx, m in enumerate(messages):
            if m.role == "user":
                m_text = m.content or m.body or ""
                if getattr(m, "images", None) or (
                    m_text
                    and (
                        "cloud://file_" in m_text
                        or "Attached Image:" in m_text
                        or "Screenshot:" in m_text
                        or "![" in m_text
                    )
                ):
                    user_msg_indices_with_images.append(idx)
        allowed_image_msg_indices = (
            set(user_msg_indices_with_images[-max_image_turns:])
            if max_image_turns > 0
            else set(user_msg_indices_with_images)
        )
        # Always allow the final user message in the list to resolve images
        for idx in reversed(range(len(messages))):
            if messages[idx].role == "user":
                allowed_image_msg_indices.add(idx)
                break

        seen_request_image_hashes: set = set()
        total_inlined_images = 0

        for msg_idx, msg in enumerate(messages):
            if msg.role == "system":
                continue

            parts: List[types.Part] = []

            if msg.role == "user":
                if msg.content:
                    cleaned_content = collapse_repeating_text(msg.content)
                    if cleaned_content:
                        parts.append(types.Part(text=cleaned_content))
                # Multimodal image parts (bounded by turn window and deduplicated by content hash)
                if msg_idx in allowed_image_msg_indices and total_inlined_images < max_images_per_req:
                    images = extract_and_resolve_images(msg)
                    for img_bytes, mime_type in images:
                        if total_inlined_images >= max_images_per_req:
                            break
                        if not mime_type or mime_type.lower() == "application/octet-stream":
                            continue
                        if not (mime_type.startswith(("image/", "audio/", "video/")) or mime_type == "application/pdf"):
                            continue
                        img_hash = hashlib.sha256(img_bytes).hexdigest()[:24]
                        if img_hash in seen_request_image_hashes:
                            continue
                        seen_request_image_hashes.add(img_hash)
                        parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
                        total_inlined_images += 1
                if not parts:
                    parts.append(types.Part(text="..."))
                raw_contents.append(types.Content(role="user", parts=parts))

            elif msg.role in ("assistant", "model"):
                if msg.content:
                    cleaned_content = collapse_repeating_text(msg.content)
                    if cleaned_content:
                        parts.append(types.Part(text=cleaned_content))
                if msg.tool_calls:
                    is_foreign_provider = bool(
                        (msg.provider and str(msg.provider).lower() not in ("gemini", "google", "valstorm"))
                        or (msg.model and not str(msg.model).lower().startswith(("gemini", "google/")))
                    )
                    for tc in msg.tool_calls:
                        sig = getattr(tc, "thought_signature", None)
                        if sig is not None:
                            if isinstance(sig, str):
                                import base64
                                try:
                                    sig = base64.b64decode(sig)
                                except Exception:
                                    sig = sig.encode("utf-8")
                            # If this tool name or ID was previously marked unsigned, re-enable signed mode
                            if tc.id in unsigned_call_ids:
                                unsigned_call_ids.remove(tc.id)
                            if tc.name in unsigned_tool_names:
                                unsigned_tool_names.remove(tc.name)
                            parts.append(
                                types.Part(
                                    function_call=types.FunctionCall(
                                        name=tc.name,
                                        args=tc.arguments or {},
                                        id=tc.id,
                                    ),
                                    thought_signature=sig,
                                )
                            )
                        elif is_foreign_provider:
                            # Tool call originates from a non-Gemini model (e.g. DeepSeek, OpenAI, Claude failover).
                            # Gemini 3.x strictly rejects functionCall parts without cryptographic thought_signature.
                            # Format as clean text observation so Gemini understands the historical tool execution without 400 error.
                            args_str = json.dumps(tc.arguments) if isinstance(tc.arguments, dict) else str(tc.arguments or {})
                            parts.append(types.Part(text=f"[Executed tool `{tc.name}` with arguments: {args_str}]"))
                            if tc.id:
                                unsigned_call_ids.add(tc.id)
                            if tc.name:
                                unsigned_tool_names.add(tc.name)
                        else:
                            # Native Gemini tool call or unspecified provider (e.g. unit tests or 2nd+ parallel tool call
                            # in a Gemini turn where only the first functionCall carries the turn's thought_signature).
                            # Clear any stale unsigned markers for this tool name/id from earlier foreign turns.
                            if tc.id in unsigned_call_ids:
                                unsigned_call_ids.remove(tc.id)
                            if tc.name in unsigned_tool_names:
                                unsigned_tool_names.remove(tc.name)
                            parts.append(
                                types.Part(
                                    function_call=types.FunctionCall(
                                        name=tc.name,
                                        args=tc.arguments or {},
                                        id=tc.id,
                                    )
                                )
                            )
                if not parts:
                    parts.append(types.Part(text="..."))
                raw_contents.append(types.Content(role="model", parts=parts))

            elif msg.role == "tool":
                # In Gemini, function response is sent with role="user"
                tool_name = (
                    msg.tool_result.name
                    if msg.tool_result
                    else (getattr(msg, "name", None) or "tool")
                )
                output_val = (
                    msg.tool_result.output
                    if msg.tool_result
                    else (msg.content or "")
                )
                call_id = msg.tool_result.call_id if msg.tool_result else getattr(msg, "tool_call_id", None)

                is_unsigned = (
                    (call_id in unsigned_call_ids)
                    if call_id
                    else bool(tool_name and tool_name in unsigned_tool_names)
                )

                if is_unsigned:
                    output_str = json.dumps(output_val) if isinstance(output_val, (dict, list)) else str(output_val or "")
                    parts.append(types.Part(text=f"[Historical tool result {tool_name}]: {output_str}"))
                    raw_contents.append(types.Content(role="user", parts=parts))
                else:
                    response_dict = (
                        output_val
                        if isinstance(output_val, dict)
                        else {"result": output_val}
                    )
                    parts.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                name=tool_name,
                                response=response_dict,
                                id=call_id,
                            )
                        )
                    )
                    raw_contents.append(types.Content(role="user", parts=parts))

        if not raw_contents:
            return system_instruction, [types.Content(role="user", parts=[types.Part(text="Hello")])]

        # Step 1: Merge consecutive turns of identical roles
        merged: List[types.Content] = []
        for c in raw_contents:
            if merged and merged[-1].role == c.role:
                for p in c.parts:
                    p_text = getattr(p, "text", None)
                    if p_text:
                        # Deduplicate identical text parts within the same model turn
                        existing_texts = [getattr(ep, "text", None) for ep in merged[-1].parts if getattr(ep, "text", None)]
                        if p_text in existing_texts:
                            continue
                    merged[-1].parts.append(p)
            else:
                merged.append(c)

        # Step 2: Ensure first turn is user
        if merged and merged[0].role != "user":
            merged.insert(0, types.Content(role="user", parts=[types.Part(text="[Session resumed]")]))

        # Step 3: Validate bidirectional function call & response pairing
        # Vertex AI strictly requires 1:1 parity between function_call parts in a model turn
        # and function_response parts in the immediately following user turn.
        sanitized: List[types.Content] = []
        for idx, c in enumerate(merged):
            if c.role == "model":
                next_turn = merged[idx + 1] if idx + 1 < len(merged) else None
                avail_responses: List[str] = []
                if next_turn and next_turn.role == "user":
                    for np in next_turn.parts:
                        if getattr(np, "function_response", None):
                            avail_responses.append(np.function_response.name)
                new_model_parts: List[types.Part] = []
                remaining_resp = list(avail_responses)
                for p in c.parts:
                    if getattr(p, "function_call", None):
                        fc = p.function_call
                        if fc.name in remaining_resp:
                            remaining_resp.remove(fc.name)
                            new_model_parts.append(p)
                        else:
                            args_str = json.dumps(fc.args) if isinstance(fc.args, dict) else str(fc.args or {})
                            new_model_parts.append(types.Part(text=f"[Executed tool `{fc.name}` with arguments: {args_str}]"))
                    else:
                        new_model_parts.append(p)
                sanitized.append(types.Content(role="model", parts=new_model_parts))
            elif c.role == "user":
                new_parts: List[types.Part] = []
                prev_turn = sanitized[-1] if sanitized else None
                remaining_calls: List[str] = []
                if prev_turn and prev_turn.role == "model":
                    for p in prev_turn.parts:
                        if getattr(p, "function_call", None):
                            remaining_calls.append(p.function_call.name)

                for p in c.parts:
                    if getattr(p, "function_response", None):
                        fn_name = p.function_response.name
                        if fn_name in remaining_calls:
                            remaining_calls.remove(fn_name)
                            new_parts.append(p)
                        else:
                            resp_data = p.function_response.response
                            resp_str = json.dumps(resp_data) if isinstance(resp_data, (dict, list)) else str(resp_data)
                            new_parts.append(types.Part(text=f"[Historical tool result {fn_name}]: {resp_str}"))
                    else:
                        new_parts.append(p)
                sanitized.append(types.Content(role="user", parts=new_parts))

        # Step 4: Re-merge after conversions, strip whitespace-only empty parts, and ensure starting/ending with user
        def _is_substantive_part(p: Any) -> bool:
            txt = getattr(p, "text", None)
            if txt is not None:
                return bool(str(txt).strip())
            return any(
                getattr(p, attr, None) is not None
                for attr in ("function_call", "function_response", "inline_data", "file_data", "executable_code", "code_execution_result")
            )

        final_contents: List[types.Content] = []
        for c in sanitized:
            clean_parts = [p for p in (c.parts or []) if _is_substantive_part(p)]
            if not clean_parts:
                clean_parts = [types.Part(text="...")]
            c_clean = types.Content(role=c.role, parts=clean_parts)
            if final_contents and final_contents[-1].role == c_clean.role:
                for p in c_clean.parts:
                    p_text = getattr(p, "text", None)
                    if p_text:
                        existing_texts = [getattr(ep, "text", None) for ep in final_contents[-1].parts if getattr(ep, "text", None)]
                        if p_text in existing_texts:
                            continue
                    final_contents[-1].parts.append(p)
            else:
                final_contents.append(c_clean)

        if final_contents and final_contents[0].role != "user":
            final_contents.insert(0, types.Content(role="user", parts=[types.Part(text="[Session resumed]")]))

        # FI-688: Vertex AI / Gemini rejects requests ending on a model turn with:
        # 400 INVALID_ARGUMENT: "Requests ending with a model turn are not supported."
        if final_contents and final_contents[-1].role == "model":
            final_contents.append(types.Content(role="user", parts=[types.Part(text="Continue.")]))

        return system_instruction, final_contents

    def _parse_response(
        self, response: Any, model_name: str
    ) -> Tuple[Message, UsageMetadata]:
        """Extract content, function calls, and usage metadata from Gemini response."""
        # 1. Extract usage metadata
        usage = UsageMetadata()
        raw_usage = getattr(response, "usage_metadata", None)
        if raw_usage is not None:
            usage.prompt_tokens = getattr(raw_usage, "prompt_token_count", 0) or 0
            usage.completion_tokens = (
                getattr(raw_usage, "candidates_token_count", 0) or 0
            )
            usage.total_tokens = getattr(raw_usage, "total_token_count", 0) or (
                usage.prompt_tokens + usage.completion_tokens
            )
            usage.cached_tokens = getattr(raw_usage, "cached_content_token_count", None)

        # 2. Extract text and function calls
        tool_calls: List[ToolCall] = []
        text_parts: List[str] = []

        candidates = getattr(response, "candidates", None)
        if candidates and len(candidates) > 0:
            candidate = candidates[0]
            content_obj = getattr(candidate, "content", None)
            if content_obj and getattr(content_obj, "parts", None):
                for part in content_obj.parts:
                    # Text part
                    p_text = getattr(part, "text", None)
                    if p_text:
                        text_parts.append(p_text)
                    # Function call part
                    p_fc = getattr(part, "function_call", None)
                    if p_fc:
                        fc_id = getattr(p_fc, "id", None) or str(uuid.uuid4())
                        fc_name = getattr(p_fc, "name", "")
                        fc_args = getattr(p_fc, "args", {})
                        p_sig = getattr(part, "thought_signature", None)
                        tool_calls.append(
                            ToolCall(
                                id=fc_id,
                                name=fc_name,
                                arguments=dict(fc_args) if isinstance(fc_args, dict) else {},
                                thought_signature=p_sig,
                            )
                        )
        elif hasattr(response, "text") and response.text:
            text_parts.append(response.text)

        # Fallback if raw function_calls helper populated but no parts
        if not tool_calls and getattr(response, "function_calls", None):
            for fc in response.function_calls:
                fc_id = getattr(fc, "id", None) or str(uuid.uuid4())
                fc_name = getattr(fc, "name", "")
                fc_args = getattr(fc, "args", {})
                tool_calls.append(
                    ToolCall(
                        id=fc_id,
                        name=fc_name,
                        arguments=dict(fc_args) if isinstance(fc_args, dict) else {},
                    )
                )

        content = "".join(text_parts).strip() if text_parts else None
        if content:
            content = collapse_repeating_text(content)

        finish_reason = None
        if candidates and len(candidates) > 0:
            finish_reason = _normalize_gemini_finish(getattr(candidates[0], "finish_reason", None))
        if raw_usage is not None:
            usage.thoughts_tokens = _as_int(getattr(raw_usage, "thoughts_token_count", None))

        msg = Message(
            role="assistant",
            content=content,
            model=model_name,
            provider=self.provider_name,
            tool_calls=tool_calls if tool_calls else None,
            usage=usage,
            finish_reason=finish_reason,
            model_version=_as_str(getattr(response, "model_version", None)),
        )
        return msg, usage

    async def generate_stream(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncIterator[Union[StreamEvent, Tuple[Message, UsageMetadata]]]:
        """Stream response chunks from Gemini, yielding StreamEvents and final (Message, UsageMetadata) with retry."""
        model_name = model or self.default_model or "gemini-flash-latest"
        use_vertex = self.backend == "vertex" or (self.backend != "aistudio" and self.is_enterprise_mode())
        if use_vertex:
            model_name = VERTEX_MODEL_MAP.get(model_name.lower(), model_name)
        wire_model = (
            VERTEX_MODEL_MAP.get(model_name.lower(), model_name)
            if self.backend in ("vertex", "valstorm")
            else model_name
        )

        # Intelligent routing for Valstorm Gateway backend (GEAP/Partner models)
        if self.backend == "valstorm" and not is_gemini_model(model_name):
            async for item in self._get_compat_provider().generate_stream(messages=messages, tools=tools, model=model_name, **kwargs):
                yield item
            return

        if self.backend == "valstorm" and self._passthrough_unavailable:
            async for item in self._get_compat_provider().generate_stream(messages=messages, tools=tools, model=model_name, **kwargs):
                yield item
            return

        system_instruction, contents = self._format_messages(messages, model_name=model_name)
        gemini_tools = self._format_tools(tools)

        max_retries = kwargs.get("max_retries", self.max_retries)
        initial_delay = kwargs.get("initial_delay", self.initial_delay)
        backoff_factor = kwargs.get("backoff_factor", self.backoff_factor)
        max_delay = kwargs.get("max_delay", self.max_delay)
        jitter = kwargs.get("jitter", True)

        async def _open_stream():
            """Opens the stream, handling thinking-config rejection, token refresh and missing pass-through."""
            attempts = 0
            while True:
                attempts += 1
                client = self._get_client()
                cached_handle = await self._resolve_or_create_cached_content(
                    client=client,
                    model_name=model_name,
                    system_instruction=system_instruction,
                    tools=tools,
                    gemini_tools=gemini_tools,
                    kwargs=kwargs,
                )
                cfg_kwargs = {**kwargs, "model": model_name}
                if cached_handle:
                    cfg_kwargs["cached_content"] = cached_handle
                config = self._build_config(system_instruction, gemini_tools, cfg_kwargs)
                try:
                    return await client.aio.models.generate_content_stream(
                        model=wire_model,
                        contents=contents,
                        config=config,
                    )
                except Exception as exc:
                    status = _error_status(exc)
                    if not getattr(self, "_injected_client", False) and is_retryable_error(exc):
                        await self._close_client_async()
                    if attempts > 3:
                        raise
                    if not self._thinking_disabled and self._is_thinking_error(exc):
                        import logging
                        logging.getLogger(__name__).warning("Model rejected thinking_config; retrying without it: %s", exc)
                        self._thinking_disabled = True
                        continue
                    if status == 400 and "ending with a model turn" in str(exc).lower() and attempts == 1:
                        import logging
                        from google.genai import types
                        logging.getLogger(__name__).warning(
                            "Gemini 400 trailing-model-turn detected; appending Continue user turn and retrying once."
                        )
                        contents.append(types.Content(role="user", parts=[types.Part(text="Continue.")]))
                        continue
                    if self.backend == "valstorm" and status == 401 and await self._refresh_valstorm_token():
                        continue
                    if self.backend == "valstorm" and status in (404, 405):
                        # Pass-through route not deployed on this API yet: use the OpenAI-compatible gateway.
                        self._passthrough_unavailable = True
                        return None
                    raise

        async def _stream_call():
            stream = await _open_stream()
            if stream is None:
                async for item in self._get_compat_provider().generate_stream(messages=messages, tools=tools, model=model_name, **kwargs):
                    yield item
                return

            all_text_parts: List[str] = []
            collected_tool_calls: List[ToolCall] = []
            last_usage_metadata = None
            finish_reason: Optional[str] = None
            model_version: Optional[str] = None

            stream_interrupted_exc: Optional[Exception] = None
            try:
                async for chunk in stream:
                    if chunk.usage_metadata:
                        last_usage_metadata = chunk.usage_metadata
                    if _as_str(getattr(chunk, "model_version", None)):
                        model_version = chunk.model_version

                    candidates = getattr(chunk, "candidates", None)
                    if candidates and len(candidates) > 0:
                        fr = getattr(candidates[0], "finish_reason", None)
                        if fr is not None:
                            finish_reason = _normalize_gemini_finish(fr)
                        content_obj = getattr(candidates[0], "content", None)
                        if content_obj and getattr(content_obj, "parts", None):
                            for part in content_obj.parts:
                                if getattr(part, "thought", None):
                                    # Thought summaries (only if include_thoughts is on) are not answer text.
                                    continue
                                p_text = getattr(part, "text", None)
                                if p_text:
                                    all_text_parts.append(p_text)
                                    yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta=p_text)

                                p_fc = getattr(part, "function_call", None)
                                if p_fc:
                                    fc_id = getattr(p_fc, "id", None) or str(uuid.uuid4())
                                    fc_name = getattr(p_fc, "name", "")
                                    fc_args = getattr(p_fc, "args", {})
                                    p_sig = getattr(part, "thought_signature", None)
                                    tc = ToolCall(
                                        id=fc_id,
                                        name=fc_name,
                                        arguments=dict(fc_args) if isinstance(fc_args, dict) else {},
                                        thought_signature=p_sig,
                                    )
                                    collected_tool_calls.append(tc)
                                    yield StreamEvent(event_type=StreamEventType.TOOL_CALL_DETECTED, tool_call=tc)

                    elif hasattr(chunk, "text") and chunk.text:
                        all_text_parts.append(chunk.text)
                        yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta=chunk.text)
            except Exception as stream_exc:
                if not getattr(self, "_injected_client", False) and is_retryable_error(stream_exc):
                    await self._close_client_async()
                if is_retryable_error(stream_exc) and not collected_tool_calls:
                    stream_interrupted_exc = stream_exc
                    import logging
                    logging.getLogger(__name__).warning(
                        "Gemini SSE stream interrupted mid-turn (%s); attempting non-streaming generate_content recovery",
                        stream_exc,
                    )
                else:
                    raise

            # Detect premature SSE stream truncation or mid-stream TLS/socket drop (e.g. SSLV3_ALERT_BAD_RECORD_MAC
            # or proxy keepalive timeout during long functionCall generation).
            if (
                stream_interrupted_exc is not None
                or (
                    finish_reason is None
                    and last_usage_metadata is None
                    and not collected_tool_calls
                    and self.backend == "valstorm"
                )
            ):
                import logging
                if stream_interrupted_exc is None:
                    logging.getLogger(__name__).warning(
                        "Valstorm SSE stream closed without finish_reason or usage_metadata; recovering via non-streaming generateContent"
                    )
                try:
                    client = self._get_client()
                    config = self._build_config(system_instruction, gemini_tools, {**kwargs, "model": model_name})
                    full_resp = await client.aio.models.generate_content(
                        model=wire_model,
                        contents=contents,
                        config=config,
                    )
                    recovered_msg, recovered_usage = self._parse_response(full_resp, model_name)
                    emitted_so_far = "".join(all_text_parts)
                    if recovered_msg.tool_calls:
                        for tc in recovered_msg.tool_calls:
                            yield StreamEvent(event_type=StreamEventType.TOOL_CALL_DETECTED, tool_call=tc)
                    elif recovered_msg.content:
                        if not emitted_so_far:
                            yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta=recovered_msg.content)
                        elif recovered_msg.content.startswith(emitted_so_far):
                            rem = recovered_msg.content[len(emitted_so_far):]
                            if rem:
                                yield StreamEvent(event_type=StreamEventType.TEXT_CHUNK, delta=rem)
                        else:
                            yield StreamEvent(
                                event_type=StreamEventType.TEXT_CHUNK,
                                delta=recovered_msg.content,
                                metadata={"stream_reset": True},
                            )
                    yield (recovered_msg, recovered_usage)
                    return
                except Exception as rec_exc:
                    logging.getLogger(__name__).warning(
                        "Non-streaming recovery after truncated/interrupted SSE failed: %s", rec_exc
                    )
                    if stream_interrupted_exc is not None:
                        if all_text_parts:
                            # Signal consumer to reset partial text before execute_stream_with_retry retries
                            yield StreamEvent(
                                event_type=StreamEventType.TEXT_CHUNK,
                                delta="",
                                metadata={"stream_reset": True},
                            )
                        raise stream_interrupted_exc
                    finish_reason = "length"

            usage = UsageMetadata()
            if last_usage_metadata is not None:
                usage.prompt_tokens = getattr(last_usage_metadata, "prompt_token_count", 0) or 0
                usage.completion_tokens = getattr(last_usage_metadata, "candidates_token_count", 0) or 0
                usage.total_tokens = getattr(last_usage_metadata, "total_token_count", 0) or (
                    usage.prompt_tokens + usage.completion_tokens
                )
                usage.cached_tokens = getattr(last_usage_metadata, "cached_content_token_count", None)
                usage.thoughts_tokens = _as_int(getattr(last_usage_metadata, "thoughts_token_count", None))

            final_content = "".join(all_text_parts).strip() if all_text_parts else None
            if final_content:
                final_content = collapse_repeating_text(final_content)
            msg = Message(
                role="assistant",
                content=final_content,
                model=model_name,
                provider=self.provider_name,
                tool_calls=collected_tool_calls if collected_tool_calls else None,
                usage=usage,
                finish_reason=finish_reason,
                model_version=model_version,
            )

            yield (msg, usage)

        async for item in execute_stream_with_retry(
            _stream_call,
            provider_name=self.provider_name,
            max_retries=max_retries,
            initial_delay=initial_delay,
            backoff_factor=backoff_factor,
            max_delay=max_delay,
            jitter=jitter,
        ):
            yield item

    async def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[Message, UsageMetadata]:
        """Generate response non-streaming from Gemini with exponential backoff retry."""
        model_name = model or self.default_model or "gemini-flash-latest"
        use_vertex = self.backend == "vertex" or (self.backend != "aistudio" and self.is_enterprise_mode())
        if use_vertex:
            model_name = VERTEX_MODEL_MAP.get(model_name.lower(), model_name)
        wire_model = (
            VERTEX_MODEL_MAP.get(model_name.lower(), model_name)
            if self.backend in ("vertex", "valstorm")
            else model_name
        )

        # Intelligent routing for Valstorm Gateway backend (GEAP/Partner models)
        if self.backend == "valstorm" and not is_gemini_model(model_name):
            return await self._get_compat_provider().generate(messages=messages, tools=tools, model=model_name, **kwargs)

        if self.backend == "valstorm" and self._passthrough_unavailable:
            return await self._get_compat_provider().generate(messages=messages, tools=tools, model=model_name, **kwargs)

        system_instruction, contents = self._format_messages(messages, model_name=model_name)
        gemini_tools = self._format_tools(tools)

        max_retries = kwargs.get("max_retries", self.max_retries)
        initial_delay = kwargs.get("initial_delay", self.initial_delay)
        backoff_factor = kwargs.get("backoff_factor", self.backoff_factor)
        max_delay = kwargs.get("max_delay", self.max_delay)
        jitter = kwargs.get("jitter", True)

        async def _call():
            attempts = 0
            while True:
                attempts += 1
                client = self._get_client()
                cached_handle = await self._resolve_or_create_cached_content(
                    client=client,
                    model_name=model_name,
                    system_instruction=system_instruction,
                    tools=tools,
                    gemini_tools=gemini_tools,
                    kwargs=kwargs,
                )
                cfg_kwargs = {**kwargs, "model": model_name}
                if cached_handle:
                    cfg_kwargs["cached_content"] = cached_handle
                config = self._build_config(system_instruction, gemini_tools, cfg_kwargs)
                try:
                    response = await client.aio.models.generate_content(
                        model=wire_model,
                        contents=contents,
                        config=config,
                    )
                    return self._parse_response(response, model_name)
                except Exception as exc:
                    status = _error_status(exc)
                    if not getattr(self, "_injected_client", False) and is_retryable_error(exc):
                        await self._close_client_async()
                    if attempts > 3:
                        raise
                    if not self._thinking_disabled and self._is_thinking_error(exc):
                        self._thinking_disabled = True
                        continue
                    if status == 400 and "ending with a model turn" in str(exc).lower() and attempts == 1:
                        from google.genai import types
                        contents.append(types.Content(role="user", parts=[types.Part(text="Continue.")]))
                        continue
                    if self.backend == "valstorm" and status == 401 and await self._refresh_valstorm_token():
                        continue
                    if self.backend == "valstorm" and status in (404, 405):
                        self._passthrough_unavailable = True
                        return await self._get_compat_provider().generate(messages=messages, tools=tools, model=model_name, **kwargs)
                    raise

        return await execute_with_retry(
            _call,
            provider_name=self.provider_name,
            max_retries=max_retries,
            initial_delay=initial_delay,
            backoff_factor=backoff_factor,
            max_delay=max_delay,
            jitter=jitter,
        )
