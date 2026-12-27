"""Multimodal Audio Analysis & Listening QA Tool for Valstorm Agent Runtime.

Provides `analyze_audio` ("audio ears") so the Music Producer, Video Editor, and Creative Director
can listen directly to generated songs, SoundCraft bounces, stems, and voiceovers using Gemini
multimodal audio input alongside deterministic `ffprobe` / WAV metadata extraction.
"""

import asyncio
import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.tools import ToolRegistry, tool
from providers.base import Message, resolve_image_source
from tools.vision_tool import _get_vision_providers

logger = logging.getLogger(__name__)

AUDIO_EXT_MIME_MAP: Dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".caf": "audio/x-caf",
}

# Gemini inline audio accepts WAV, MP3, AAC, FLAC, OGG cleanly; transcode AIFF/CAF or oversized WAV to MP3
_GEMINI_NATIVE_AUDIO_MIMES = {"audio/wav", "audio/mpeg", "audio/mp4", "audio/aac", "audio/ogg", "audio/flac"}
_MAX_DIRECT_AUDIO_BYTES = 9 * 1024 * 1024  # 9 MB threshold before compressing to MP3 for multimodal transport


def _extract_audio_metadata(file_path: Path) -> Dict[str, Any]:
    """Extracts audio technical metadata via ffprobe (with pure-Python wave fallback)."""
    size_bytes = file_path.stat().st_size
    size_kb = size_bytes / 1024.0
    size_str = f"{size_kb:.1f} KB" if size_kb < 1024.0 else f"{size_kb / 1024.0:.2f} MB"
    meta: Dict[str, Any] = {
        "filename": file_path.name,
        "extension": file_path.suffix.lower(),
        "size_bytes": size_bytes,
        "size_str": size_str,
    }

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(file_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout)
                fmt = info.get("format") or {}
                if fmt.get("duration"):
                    meta["duration_seconds"] = round(float(fmt["duration"]), 2)
                if fmt.get("bit_rate"):
                    meta["bitrate_kbps"] = round(float(fmt["bit_rate"]) / 1000.0, 1)
                for st in info.get("streams") or []:
                    if st.get("codec_type") == "audio":
                        meta["codec"] = st.get("codec_name")
                        if st.get("sample_rate"):
                            meta["sample_rate"] = int(st["sample_rate"])
                        if st.get("channels"):
                            meta["channels"] = int(st["channels"])
                        break
                return meta
        except Exception as e:
            logger.debug("ffprobe audio metadata extraction failed: %s", e)

    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.getnframes()
                meta["sample_rate"] = sr
                meta["channels"] = wf.getnchannels()
                meta["bit_depth"] = wf.getsampwidth() * 8
                meta["codec"] = f"pcm_s{meta['bit_depth']}le"
                if sr > 0:
                    meta["duration_seconds"] = round(frames / float(sr), 2)
        except Exception:
            pass

    return meta


def _prepare_audio_data_uri(file_path: Path) -> Tuple[str, str]:
    """Reads and (if needed) transcodes audio to a compact Gemini-compatible data URI."""
    ext = file_path.suffix.lower()
    mime = AUDIO_EXT_MIME_MAP.get(ext, "audio/wav")
    raw_bytes = file_path.read_bytes()

    needs_transcode = (mime not in _GEMINI_NATIVE_AUDIO_MIMES) or (len(raw_bytes) > _MAX_DIRECT_AUDIO_BYTES)
    if needs_transcode:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            with tempfile.NamedTemporaryFile(prefix="vs_audio_tx_", suffix=".mp3", delete=True) as tmp:
                proc = subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(file_path),
                        "-t",
                        "300",
                        "-b:a",
                        "128k",
                        tmp.name,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode == 0 and os.path.exists(tmp.name) and os.path.getsize(tmp.name) > 0:
                    raw_bytes = Path(tmp.name).read_bytes()
                    mime = "audio/mpeg"

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}", mime


def _get_audio_providers() -> List[Tuple[Any, str, str]]:
    """Returns ordered multimodal providers supporting native audio input (Gemini / Valstorm Gateway)."""
    all_candidates = _get_vision_providers()
    # Filter to Gemini / Valstorm Gateway providers which natively accept audio/wav & audio/mpeg inline parts
    audio_ready = [
        cand for cand in all_candidates if cand[1].lower() in ("valstorm", "vertex", "gemini", "google")
    ]
    return audio_ready


@tool
async def analyze_audio(
    path: str,
    prompt: Optional[str] = None,
) -> str:
    """Listens to and analyzes an audio file (song, stem, SoundCraft bounce, music cue, voiceover) using multimodal audio AI.

    Supports:
      - Local disk paths: '/path/to/master.wav', 'track.mp3', 'loop.caf', 'stem.flac'
      - Cloud VFS files: 'cloud://file_123' or 'file_123'
      - Direct HTTP/HTTPS URLs: 'https://example.com/track.mp3'
      - Base64 data URIs: 'data:audio/wav;base64,...'

    Use this tool for closed-loop audio QA before delivering any song, score, or mix: verify musical
    groove, harmonic key coherence, transitions, loop seams, timbre realism, vocal intelligibility,
    stereo balance, and absence of clicks/clipping.

    Args:
        path: Path or URI to the audio file to inspect.
        prompt: Specific producer critique or question (e.g. 'Audit groove, key coherence, transitions, and mix clarity for a 118 BPM funk commercial bed').

    Returns:
        Technical audio metadata paired with a structured multimodal listening critique.
    """
    clean_path = (path or "").strip()
    if not clean_path:
        return "Error: An audio file path must be provided for analyze_audio."

    target_path = Path(os.path.expanduser(clean_path)).resolve()
    temp_file_created = False
    temp_file_path: Optional[str] = None

    if not target_path.is_file():
        resolved = resolve_image_source(clean_path)
        if not resolved:
            return f"Error: Audio file not found at '{clean_path}' (resolved to '{target_path}')."

        raw_bytes, mime_type = resolved
        ext = ".wav"
        for e, m in AUDIO_EXT_MIME_MAP.items():
            if m == mime_type:
                ext = e
                break
        try:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="vs_audio_", suffix=ext)
            with os.fdopen(tmp_fd, "wb") as f:
                f.write(raw_bytes)
            target_path = Path(tmp_name).resolve()
            temp_file_created = True
            temp_file_path = tmp_name
        except Exception as e:
            return f"Error: Could not write remote audio buffer to temporary file: {e}"

    ext = target_path.suffix.lower()
    if ext not in AUDIO_EXT_MIME_MAP:
        if temp_file_created and temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass
        supported = ", ".join(sorted(AUDIO_EXT_MIME_MAP.keys()))
        return f"Error: Unsupported audio extension '{ext}'. Supported formats: {supported}."

    try:
        meta = await asyncio.to_thread(_extract_audio_metadata, target_path)
        dur_str = f" | {meta['duration_seconds']}s" if "duration_seconds" in meta else ""
        sr_str = f" | {meta['sample_rate']} Hz" if "sample_rate" in meta else ""
        ch_str = f" | {meta['channels']}ch" if "channels" in meta else ""
        codec_str = f" | {meta['codec']}" if "codec" in meta else ""
        header_meta = f"{meta['filename']} ({meta['size_str']}{dur_str}{sr_str}{ch_str}{codec_str})"

        instruction = (prompt or "").strip()
        if not instruction:
            instruction = (
                "Listen carefully to this audio track as a senior Music Producer and Mastering Engineer. "
                "Provide a concise, actionable critique covering: "
                "1) Genre, groove/timing feel, and perceived tempo; "
                "2) Harmonic coherence and musical key/mood (flag any clashing notes or sour intervals); "
                "3) Instrumentation and timbre realism; "
                "4) Transitions, edits, loop seams, and ending decay (flag clicks, abrupt cuts, or distortion); "
                "5) Mix balance (sub/low end, midrange clarity/vocal pocket, highs, stereo width) and specific fixes."
            )

        candidates = _get_audio_providers()
        if candidates:
            data_uri, _ = await asyncio.to_thread(_prepare_audio_data_uri, target_path)
            msg = Message(
                role="user",
                content=instruction,
                images=[data_uri],
            )
            errors: List[str] = []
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
                    return f"🎧 [Audio Analysis - {prov_name.capitalize()} Multimodal]\nFile: {header_meta}\n\n{body}"
                except Exception as e:
                    logger.warning("Audio provider %s (%s) failed: %s", prov_name, default_model, e)
                    errors.append(f"{prov_name}: {e}")
            logger_err = " | ".join(errors) if errors else "All audio providers failed."
        else:
            logger_err = "No Gemini/Vertex/Valstorm multimodal audio provider configured."

        return (
            f"🎧 [Audio Metadata]\n"
            f"File: {header_meta}\n"
            f"Path: {target_path}\n\n"
            f"Note: Could not run multimodal listening inference ({logger_err}). "
            f"Use `scripting/music/analyze_track.py` for deterministic DSP metering."
        )
    finally:
        if temp_file_created and temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass


def create_audio_tools() -> List[Any]:
    """Returns the list of audio analysis tools."""
    return [analyze_audio]


def register_audio_tools(registry: ToolRegistry) -> ToolRegistry:
    """Registers audio analysis tools into the provided ToolRegistry."""
    for tool_fn in create_audio_tools():
        registry.register(tool_fn)
    return registry
