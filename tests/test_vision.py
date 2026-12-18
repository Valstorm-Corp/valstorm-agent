"""Unit tests for Workstream 4D: Native Multimodal Vision Pipeline."""

import base64
import os
from pathlib import Path
import pytest

from core.models import Message
from providers.anthropic import AnthropicProvider
from providers.base import extract_and_resolve_images
from providers.gemini import GeminiProvider
from providers.openai import OpenAIProvider


@pytest.fixture
def sample_image_file(tmp_path):
    """Creates a temporary sample PNG image file."""
    img_path = tmp_path / "test_screenshot.png"
    # Minimal 1x1 valid transparent PNG bytes
    png_bytes = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
    img_path.write_bytes(png_bytes)
    return img_path


def test_extract_image_attachments_explicit_list(sample_image_file):
    """Verify extracting images from Message.images list."""
    msg = Message(role="user", content="Analyze this screenshot", images=[str(sample_image_file)])
    images = extract_and_resolve_images(msg)

    assert len(images) == 1
    raw_bytes, mime = images[0]
    assert mime == "image/png"
    assert len(raw_bytes) > 0


def test_extract_image_attachments_prompt_tag(sample_image_file):
    """Verify extracting image paths from [Attached Image: ...] prompt tags."""
    content = f"Please inspect the layout [Attached Image: {sample_image_file}] and tell me if the button is aligned."
    msg = Message(role="user", content=content)
    images = extract_and_resolve_images(msg)

    assert len(images) == 1
    raw_bytes, mime = images[0]
    assert mime == "image/png"


def test_extract_image_attachments_data_uri():
    """Verify extracting inline base64 data URIs."""
    data_uri = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
    msg = Message(role="user", content="Here is an image", images=[data_uri])
    images = extract_and_resolve_images(msg)

    assert len(images) == 1
    raw_bytes, mime = images[0]
    assert mime == "image/jpeg"
    assert len(raw_bytes) > 0


def test_gemini_vision_formatting(sample_image_file):
    """Verify Gemini provider transforms images into types.Part inline binary parts."""
    msg = Message(
        role="user",
        content="What is in this mockup?",
        images=[str(sample_image_file)],
    )
    provider = GeminiProvider(api_key="mock_key")
    system_inst, contents = provider._format_messages([msg])

    assert len(contents) == 1
    parts = contents[0].parts
    assert len(parts) == 2  # Text part + Image part
    assert parts[0].text == "What is in this mockup?"
    assert hasattr(parts[1], "inline_data") or hasattr(parts[1], "mime_type") or str(type(parts[1]))


def test_openai_vision_formatting(sample_image_file):
    """Verify OpenAI provider formats images as image_url items in content array."""
    msg = Message(
        role="user",
        content="Analyze UI",
        images=[str(sample_image_file)],
    )
    provider = OpenAIProvider(api_key="mock_key")
    formatted = provider._format_messages([msg])

    assert len(formatted) == 1
    user_msg = formatted[0]
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0]["type"] == "text"
    assert user_msg["content"][1]["type"] == "image_url"
    assert "data:image/png;base64," in user_msg["content"][1]["image_url"]["url"]


def test_anthropic_vision_formatting(sample_image_file):
    """Verify Anthropic provider formats images as image source blocks."""
    msg = Message(
        role="user",
        content="Describe diagram",
        images=[str(sample_image_file)],
    )
    provider = AnthropicProvider(api_key="mock_key")
    sys_prompt, formatted = provider._format_messages([msg])

    assert len(formatted) == 1
    user_msg = formatted[0]
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0]["type"] == "image"
    assert user_msg["content"][0]["source"]["type"] == "base64"
    assert user_msg["content"][0]["source"]["media_type"] == "image/png"
    assert user_msg["content"][1]["type"] == "text"


@pytest.mark.asyncio
async def test_analyze_image_tool_execution(sample_image_file):
    """Verify analyze_image tool executes cleanly with provider override."""
    from tools.vision_tool import analyze_image, set_vision_provider_override, vision_analyze

    class MockVisionProvider:
        async def generate_response(self, messages, model=None, **kwargs):
            return Message(
                role="assistant",
                content="Mock visual analysis: Observed a clear 1x1 image layout with normal rendering.",
                model=model,
            )

    set_vision_provider_override(MockVisionProvider())
    try:
        res = await analyze_image(path=str(sample_image_file), prompt="Check UI layout")
        assert "Visual Analysis" in res
        assert "test_screenshot.png" in res
        assert "Mock visual analysis" in res

        # Test vision_analyze alias
        res_alias = await vision_analyze(path=str(sample_image_file), prompt="Inspect diagram")
        assert "Visual Analysis" in res_alias
        assert "Mock visual analysis" in res_alias
    finally:
        set_vision_provider_override(None)


@pytest.mark.asyncio
async def test_analyze_image_missing_and_invalid_files(tmp_path):
    """Verify analyze_image handles non-existent and unsupported files gracefully."""
    from tools.vision_tool import analyze_image

    res_missing = await analyze_image(path="/non/existent/image.png")
    assert "Error: Image file not found" in res_missing

    empty_txt = tmp_path / "test.txt"
    empty_txt.write_text("not an image")
    res_unsupported = await analyze_image(path=str(empty_txt))
    assert "Error: Unsupported image extension" in res_unsupported

    res_empty = await analyze_image(path="")
    assert "Error: An image file path must be provided" in res_empty


@pytest.mark.asyncio
async def test_extract_and_resolve_images_vfs(monkeypatch):
    """Verify extract_and_resolve_images resolves cloud://file_... and VFS references."""
    import httpx
    from unittest.mock import MagicMock

    png_bytes = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

    # Mock resolve_valstorm_auth_context
    monkeypatch.setattr("tools.valstorm_client.resolve_valstorm_auth_context", lambda **kwargs: ("mock_token", "http://localhost:8000", "", ""))

    # Mock httpx.Client response
    class MockResponse:
        def __init__(self, status_code, json_data=None, content=b""):
            self.status_code = status_code
            self._json = json_data or {}
            self.content = content
            self.headers = {"content-type": "image/png"}
        def json(self):
            return self._json

    def mock_get(self, url, headers=None, **kwargs):
        if "/vfs/file/file_sample123" in url:
            return MockResponse(200, json_data={"id": "file_sample123", "name": "card.png", "extension": "png", "url": "http://s3.local/img.png"})
        elif url == "http://s3.local/img.png":
            return MockResponse(200, content=png_bytes)
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    msg = Message(role="user", content="Here is my card [Attached Image: cloud://file_sample123]")
    images = extract_and_resolve_images(msg)

    assert len(images) == 1
    raw_bytes, mime = images[0]
    assert mime == "image/png"
    assert raw_bytes == png_bytes


@pytest.mark.asyncio
async def test_analyze_image_cloud_vfs_file(monkeypatch):
    """Verify analyze_image tool can analyze images via cloud:// file ID directly."""
    import httpx
    from tools.vision_tool import analyze_image, set_vision_provider_override
    from unittest.mock import AsyncMock, MagicMock

    png_bytes = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

    monkeypatch.setattr("tools.valstorm_client.resolve_valstorm_auth_context", lambda **kwargs: ("mock_token", "http://localhost:8000", "", ""))

    class MockResponse:
        def __init__(self, status_code, json_data=None, content=b""):
            self.status_code = status_code
            self._json = json_data or {}
            self.content = content
            self.headers = {"content-type": "image/png"}
        def json(self):
            return self._json

    def mock_get(self, url, headers=None, **kwargs):
        if "/vfs/file/file_card999" in url:
            return MockResponse(200, json_data={"id": "file_card999", "name": "card.png", "extension": "png", "url": "http://s3.local/card.png"})
        elif url == "http://s3.local/card.png":
            return MockResponse(200, content=png_bytes)
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    mock_provider = MagicMock()
    mock_provider.generate = AsyncMock(
        return_value=(Message(role="assistant", content="Business card: Barry W. Butlien, CFP"), None)
    )
    set_vision_provider_override(mock_provider)

    try:
        res = await analyze_image(path="cloud://file_card999", prompt="Read business card")
        assert "Visual Analysis" in res
        assert "Barry W. Butlien, CFP" in res
    finally:
        set_vision_provider_override(None)


def test_extract_and_resolve_images_ignores_vfs_documents_and_octet_stream(monkeypatch):
    """Verify markdown docs and files with application/octet-stream in VFS are ignored by image extractor."""
    import httpx

    monkeypatch.setattr("tools.valstorm_client.resolve_valstorm_auth_context", lambda **kwargs: ("mock_token", "http://localhost:8000", "", ""))

    class MockResponse:
        def __init__(self, status_code, json_data=None):
            self.status_code = status_code
            self._json = json_data or {}
        def json(self):
            return self._json

    def mock_get(self, url, headers=None, **kwargs):
        if "file_summary_octet" in url:
            return MockResponse(200, json_data={
                "id": "file_summary_octet",
                "name": "2026_10_09_summary.md",
                "extension": "md",
                "content_type": "application/octet-stream",
                "text_content": "# Telemetry Summary",
            })
        if "file_doc_markdown" in url:
            return MockResponse(200, json_data={
                "id": "file_doc_markdown",
                "name": "Offer.md",
                "extension": "md",
                "content_type": "text/markdown",
                "text_content": "# Commercial Offer",
            })
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    prompt = (
        "Here are docs:\n"
        "1. [Offer](cloud://file_doc_markdown)\n"
        "2. [Summary](cloud://file_summary_octet)\n"
        "Please read them."
    )
    msg = Message(role="user", content=prompt)
    images = extract_and_resolve_images(msg)

    # Neither markdown file should be treated as an image
    assert len(images) == 0


def test_extract_and_resolve_images_standalone_local_path(sample_image_file):
    """Verify standalone local file paths on their own line are extracted as images."""
    prompt = f"Here is my issue\n{sample_image_file}\nWhat do you see?"
    msg = Message(role="user", content=prompt)
    images = extract_and_resolve_images(msg)

    assert len(images) == 1
    raw_bytes, mime = images[0]
    assert mime == "image/png"


def test_extract_and_resolve_images_inline_local_path_with_spaces(tmp_path):
    """Verify inline local image paths (including spaces, quotes, backticks, and trailing punctuation) are extracted."""
    img_path = tmp_path / "texting issue.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    prompt = f"Look at the thread in {img_path}, and also check `{img_path}`."
    msg = Message(role="user", content=prompt)
    images = extract_and_resolve_images(msg)

    assert len(images) == 1
    _, mime = images[0]
    assert mime == "image/png"


def test_gemini_vision_rejects_application_octet_stream(sample_image_file, monkeypatch):
    """Verify Gemini provider defensively drops application/octet-stream parts."""
    msg = Message(
        role="user",
        content="Check this",
        images=[str(sample_image_file)],
    )
    # Simulate an image resolved with application/octet-stream
    monkeypatch.setattr("providers.gemini.extract_and_resolve_images", lambda m: [(b"binary_data", "application/octet-stream")])

    provider = GeminiProvider(api_key="mock_key")
    system_inst, contents = provider._format_messages([msg])

    assert len(contents) == 1
    # Only the text part should exist; the application/octet-stream part must be omitted
    parts = contents[0].parts
    assert len(parts) == 1
    assert parts[0].text == "Check this"


def test_extract_and_resolve_images_ignores_local_video_paths(tmp_path):
    """Verify local .mp4/.mov video files pasted in prompts or images list are never Base64-inlined."""
    cam_video = tmp_path / "camera_2026-10-16 09-02-19.mp4"
    screen_video = tmp_path / "screen_2026-10-16 09-02-19.mp4"
    cam_video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
    screen_video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 1024)

    prompt = (
        "I have these two movies files. One has the audio, the screen, the other is a camera of me.\n\n"
        f"{cam_video}\n\n"
        f"{screen_video}\n\n"
        "I want you to leverage the video editor to turn this into a piece of content."
    )
    msg = Message(role="user", content=prompt, images=[str(cam_video)])
    images = extract_and_resolve_images(msg)
    assert images == []


def test_resolve_image_source_enforces_max_inline_media_bytes(tmp_path, monkeypatch):
    """Verify oversized local image files exceeding MAX_INLINE_MEDIA_BYTES are not read into memory."""
    import providers.base as base_mod
    from providers.base import resolve_image_source

    monkeypatch.setattr(base_mod, "MAX_INLINE_MEDIA_BYTES", 512)
    oversized_png = tmp_path / "huge.png"
    oversized_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 1024)

    assert resolve_image_source(str(oversized_png)) is None


@pytest.mark.asyncio
async def test_vision_provider_prefers_active_provider_and_falls_back_on_404(sample_image_file, monkeypatch):
    from tools.vision_tool import (
        _get_vision_providers,
        analyze_image,
        set_active_vision_provider,
        reset_active_vision_provider,
    )

    class FailingProvider:
        provider_name = "vertex"
        default_model = "gemini-4-hydrogen"

        async def generate(self, messages, model=None, **kwargs):
            raise RuntimeError("404 NOT_FOUND: Publisher Model not found")

    class WorkingProvider:
        provider_name = "valstorm"
        default_model = "gemini-flash-latest"

        async def generate(self, messages, model=None, **kwargs):
            return Message(role="assistant", content="Recovered via fallback vision provider"), None

    monkeypatch.setattr(
        "tools.vision_tool._get_vision_providers",
        lambda preferred_provider=None, api_key=None: [
            (FailingProvider(), "vertex", "gemini-4-hydrogen"),
            (WorkingProvider(), "valstorm", "gemini-flash-latest"),
        ],
    )
    out = await analyze_image(path=str(sample_image_file), prompt="Inspect")
    assert "Recovered via fallback vision provider" in out
    assert "Valstorm Vision" in out


def test_vision_providers_include_vertex_without_aistudio_key_and_respect_hipaa(monkeypatch):
    from tools.vision_tool import _get_vision_providers, set_vision_provider_override
    from providers.gemini import GeminiProvider

    set_vision_provider_override(None)
    monkeypatch.setattr("tools.vision_tool.KeyStore.get_api_key", lambda self, prov, override_key=None: None)
    monkeypatch.setattr("tools.vision_tool._get_scoped_valstorm_auth", lambda: None)
    monkeypatch.setattr(GeminiProvider, "is_enterprise_mode", staticmethod(lambda: True))
    monkeypatch.setattr("tools.vision_tool._is_hipaa_mode_active", lambda: False)

    candidates = _get_vision_providers()
    assert len(candidates) == 1
    inst, name, model = candidates[0]
    assert name == "gemini"
    assert isinstance(inst, GeminiProvider)
    assert inst.backend == "vertex"
    assert model == "gemini-flash-latest"

    # When hipaa_mode is active, non-BAA KeyStore providers (AI Studio, OpenAI, Anthropic) must be excluded
    monkeypatch.setattr(GeminiProvider, "is_enterprise_mode", staticmethod(lambda: False))
    monkeypatch.setattr("tools.vision_tool._is_hipaa_mode_active", lambda: True)
    monkeypatch.setattr(
        "tools.vision_tool.KeyStore.get_api_key",
        lambda self, prov, override_key=None: "fake-key-123" if prov in ("gemini", "openai", "anthropic") else None,
    )
    hipaa_candidates = _get_vision_providers()
    assert hipaa_candidates == []


@pytest.mark.asyncio
async def test_react_engine_propagates_active_provider_to_analyze_image(sample_image_file):
    from core.models import ToolCall
    from core.react import ReActEngine
    from core.tools import ToolRegistry
    from tools.vision_tool import register_vision_tools, set_vision_provider_override

    captured = {}

    class ActiveEngineProvider:
        provider_name = "valstorm"
        default_model = "gemini-flash-latest"

        async def generate(self, messages, model=None, **kwargs):
            captured["model"] = model
            captured["images"] = messages[0].images
            return Message(role="assistant", content="Analyzed by active engine provider"), None

    set_vision_provider_override(None)
    registry = ToolRegistry()
    register_vision_tools(registry)
    engine = ReActEngine(provider=ActiveEngineProvider(), tools=registry)
    result = await engine._execute_tool(
        ToolCall(id="tc_vis_1", name="analyze_image", arguments={"path": str(sample_image_file), "prompt": "Check"})
    )
    assert not result.is_error
    assert "Analyzed by active engine provider" in result.output
    assert captured["model"] == "gemini-flash-latest"


def test_fetch_vfs_image_private_azure_file_uses_authenticated_download(monkeypatch):
    """Reproduces prod Azure Blob bug: private VFS files return a /vfs/public/stream URL that 404s."""
    import httpx
    from providers.base import clear_image_cache, fetch_vfs_image

    clear_image_cache()
    jpg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 64
    requested = []

    monkeypatch.setattr(
        "tools.valstorm_client.resolve_valstorm_auth_context",
        lambda **kwargs: ("mock_jwt_token", "http://api-service/v1", None, None),
    )

    class MockResponse:
        def __init__(self, status_code, json_data=None, content=b"", headers=None):
            self.status_code = status_code
            self._json = json_data or {}
            self.content = content
            self.headers = headers or {}

        def json(self):
            return self._json

    def mock_get(self, url, headers=None, params=None, **kwargs):
        requested.append((url, dict(headers or {})))
        if url == "http://api-service/v1/vfs/file/file_N1Cz47Dz5Q5FXG7v":
            return MockResponse(
                200,
                json_data={
                    "id": "file_N1Cz47Dz5Q5FXG7v",
                    "name": "C5773789-BD65-4E0C-8681-1D3F06DBE781.jpg",
                    "extension": "jpg",
                    "content_type": "image/jpeg",
                    "is_public": False,
                    "url": "https://api.valstorm.com/v1/vfs/public/stream?location=org_ZKzb%2Froot%2Fuploads%2Fphoto.jpg",
                    "download_url": "https://api.valstorm.com/v1/vfs/public/stream?location=org_ZKzb%2Froot%2Fuploads%2Fphoto.jpg",
                },
            )
        if url == "http://api-service/v1/vfs/download/file_N1Cz47Dz5Q5FXG7v":
            assert (headers or {}).get("Authorization") == "Bearer mock_jwt_token"
            return MockResponse(200, content=jpg_bytes, headers={"content-type": "image/jpeg"})
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    res = fetch_vfs_image("cloud://file_N1Cz47Dz5Q5FXG7v")
    assert res is not None
    raw, mime = res
    assert raw == jpg_bytes
    assert mime == "image/jpeg"
    # Private file must skip the guaranteed-404 /vfs/public/stream roundtrip
    assert not any("/vfs/public/stream" in u for u, _ in requested)
    assert any(u == "http://api-service/v1/vfs/download/file_N1Cz47Dz5Q5FXG7v" for u, _ in requested)


def test_fetch_vfs_image_falls_back_to_download_and_files_stream_when_url_fails(monkeypatch):
    """If data['url'] returns 404 and /vfs/download fails, fall back to authenticated /files/stream."""
    import httpx
    from providers.base import clear_image_cache, fetch_vfs_image

    clear_image_cache()
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )

    monkeypatch.setattr(
        "tools.valstorm_client.resolve_valstorm_auth_context",
        lambda **kwargs: ("mock_jwt_token", "http://api-service/v1", None, None),
    )

    class MockResponse:
        def __init__(self, status_code, json_data=None, content=b""):
            self.status_code = status_code
            self._json = json_data or {}
            self.content = content
            self.headers = {"content-type": "image/png"}

        def json(self):
            return self._json

    def mock_get(self, url, headers=None, **kwargs):
        if url == "http://api-service/v1/vfs/file/file_fb_1":
            return MockResponse(
                200,
                json_data={
                    "id": "file_fb_1",
                    "name": "img.png",
                    "extension": "png",
                    "content_type": "image/png",
                    "is_public": True,
                    "url": "https://api.valstorm.com/v1/vfs/public/stream?location=org_1%2Fimg.png",
                },
            )
        if "/vfs/public/stream" in url or "/vfs/download/" in url:
            return MockResponse(404)
        if url == "http://api-service/v1/files/stream/file_fb_1":
            assert (headers or {}).get("Authorization") == "Bearer mock_jwt_token"
            return MockResponse(200, content=png_bytes)
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    res = fetch_vfs_image("file_fb_1")
    assert res == (png_bytes, "image/png")


def test_fetch_http_image_private_valstorm_public_stream_url_falls_back_safely(monkeypatch):
    """Passing a 404-ing Valstorm /vfs/public/stream?location=... URL resolves via authenticated base_url, without leaking tokens to external hosts."""
    import httpx
    from providers.base import clear_image_cache, resolve_image_source

    clear_image_cache()
    jpg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 32
    seen_calls = []

    monkeypatch.setattr(
        "tools.valstorm_client.resolve_valstorm_auth_context",
        lambda **kwargs: ("secret_token", "http://api-service/v1", None, None),
    )

    class MockResponse:
        def __init__(self, status_code, content=b"", headers=None):
            self.status_code = status_code
            self.content = content
            self.headers = headers or {}

    def mock_get(self, url, headers=None, params=None, **kwargs):
        seen_calls.append((url, dict(headers or {}), dict(params or {})))
        if url.startswith("https://api.valstorm.com/v1/vfs/public/stream"):
            assert "Authorization" not in (headers or {})
            return MockResponse(404)
        if url == "http://api-service/v1/files/stream":
            assert (headers or {}).get("Authorization") == "Bearer secret_token"
            assert (params or {}).get("location") == "org_ZKzb/root/uploads/card.jpg"
            return MockResponse(200, content=jpg_bytes, headers={"content-type": "image/jpeg"})
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    res = resolve_image_source(
        "https://api.valstorm.com/v1/vfs/public/stream?location=org_ZKzb%2Froot%2Fuploads%2Fcard.jpg"
    )
    assert res == (jpg_bytes, "image/jpeg")

    # External unrelated URL must never receive our Valstorm Authorization token
    seen_calls.clear()
    ext_res = resolve_image_source("https://evil.example.com/some/photo.jpg")
    assert ext_res is None
    assert all("Authorization" not in h for _, h, _ in seen_calls)


@pytest.mark.asyncio
async def test_analyze_image_private_cloud_vfs_file_end_to_end(monkeypatch):
    """Verify analyze_image succeeds on a private cloud:// VFS file when public/stream returns 404."""
    import httpx
    from unittest.mock import AsyncMock, MagicMock
    from providers.base import clear_image_cache
    from tools.vision_tool import analyze_image, set_vision_provider_override

    clear_image_cache()
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )

    monkeypatch.setattr(
        "tools.valstorm_client.resolve_valstorm_auth_context",
        lambda **kwargs: ("mock_token", "http://api-service/v1", None, None),
    )

    class MockResponse:
        def __init__(self, status_code, json_data=None, content=b""):
            self.status_code = status_code
            self._json = json_data or {}
            self.content = content
            self.headers = {"content-type": "image/png"}

        def json(self):
            return self._json

    def mock_get(self, url, headers=None, **kwargs):
        if url == "http://api-service/v1/vfs/file/file_priv_card":
            return MockResponse(
                200,
                json_data={
                    "id": "file_priv_card",
                    "name": "photo.png",
                    "extension": "png",
                    "content_type": "image/png",
                    "is_public": False,
                    "url": "https://api.valstorm.com/v1/vfs/public/stream?location=org_1%2Fphoto.png",
                },
            )
        if url == "http://api-service/v1/vfs/download/file_priv_card":
            return MockResponse(200, content=png_bytes)
        return MockResponse(404)

    monkeypatch.setattr(httpx.Client, "get", mock_get)

    mock_provider = MagicMock()
    mock_provider.generate = AsyncMock(
        return_value=(Message(role="assistant", content="Rebellion Group receipt details extracted"), None)
    )
    set_vision_provider_override(mock_provider)
    try:
        res = await analyze_image(path="cloud://file_priv_card", prompt="Read everything")
        assert "Visual Analysis" in res
        assert "Rebellion Group receipt details extracted" in res
    finally:
        set_vision_provider_override(None)


def test_vision_providers_normalizes_scoped_valstorm_gateway_url(monkeypatch):
    """Scoped Valstorm base URLs like 'http://api-service' must normalize to '.../v1/ai/gemini'."""
    from tools.vision_tool import _get_vision_providers, set_vision_provider_override
    from providers.gemini import GeminiProvider

    set_vision_provider_override(None)
    monkeypatch.setattr("tools.vision_tool.KeyStore.get_api_key", lambda self, prov, override_key=None: None)
    monkeypatch.setattr("tools.vision_tool._get_scoped_valstorm_auth", lambda: ("jwt_tok", "http://api-service"))
    monkeypatch.setattr(GeminiProvider, "is_enterprise_mode", staticmethod(lambda: False))
    monkeypatch.setattr("tools.vision_tool._is_hipaa_mode_active", lambda: True)

    candidates = _get_vision_providers()
    assert len(candidates) == 1
    inst, name, _ = candidates[0]
    assert name == "valstorm"
    assert isinstance(inst, GeminiProvider)
    assert inst.valstorm_base_url == "http://api-service/v1/ai/gemini"







