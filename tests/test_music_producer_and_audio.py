"""Tests for the Music Producer agent profile, generate_music (Lyria 3), and analyze_audio tools."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.context import load_profile
from tools import analyze_audio, create_tier1_tools, generate_music
from tools.audio_tool import _extract_audio_metadata
from tools.media_generation_tools import set_media_client_override
from tools.valstorm_platform_client import RemotePlatformContext


def _make_tiny_wav_bytes(duration_s: float = 0.1, sr: int = 48000) -> bytes:
    num_channels = 2
    bits = 16
    frames = max(1, int(sr * duration_s))
    data_size = frames * num_channels * (bits // 8)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sr,
        sr * num_channels * (bits // 8),
        num_channels * (bits // 8),
        bits,
        b"data",
        data_size,
    )
    return header + (b"\x00" * data_size)


_SAMPLE_WAV = _make_tiny_wav_bytes()


class FakeMusicValstormClient:
    def __init__(self):
        self.music_calls = []

    async def ai_generate_music(self, **kwargs):
        self.music_calls.append(kwargs)
        model = kwargs.get("model", "lyria-4")
        return {
            "status": "completed",
            "model": model,
            "prompt": kwargs.get("prompt", ""),
            "bpm": kwargs.get("bpm"),
            "key": kwargs.get("key"),
            "instrumental": kwargs.get("instrumental", True),
            "mime_type": "audio/wav",
            "audio_base64": base64.b64encode(_SAMPLE_WAV).decode("ascii"),
            "size_bytes": len(_SAMPLE_WAV),
            "thought_signature": "ts_lyria4_turn_1" if model == "lyria-4" else None,
            "song_plan": "Intro (0:00) -> Groove (0:15) -> Outro (1:30)",
            "file_id": "file_music_vfs_1" if kwargs.get("save_to_vfs") else None,
            "download_url": "https://cdn.valstorm.com/track.wav" if kwargs.get("save_to_vfs") else None,
            "filename": kwargs.get("filename"),
            "vault_id": kwargs.get("vault_id"),
            "cost_usd": 0.125 if model == "lyria-4" else (0.10 if "pro" in model else 0.05),
        }


def test_music_producer_profile_aliases_skills_and_tools():
    tier1_names = [getattr(t, "_tool_name", t.__name__) for t in create_tier1_tools()]
    assert "generate_music" in tier1_names
    assert "analyze_audio" in tier1_names

    for alias in ("music-producer", "musician", "composer", "music-agent", "audio-producer", "aia_music_producer"):
        prof = load_profile(alias)
        assert prof is not None, f"Alias '{alias}' failed to load"
        assert prof["api_name"] == "music-producer"
        assert prof["name"] == "Music Producer"
        allowed = prof.get("allowed_tools", [])
        assert "generate_music" in allowed
        assert "analyze_audio" in allowed
        assert "analyze_image" in allowed
        skills = set(prof.get("attached_skill_slugs", []))
        assert "soundcraft-composition-and-daw-control" in skills
        assert "music-theory-and-harmonic-arrangement" in skills
        assert "genre-production-playbooks" in skills
        assert "mixing-mastering-and-audio-qa" in skills
        assert "ai-music-generation-and-stem-remixing" in skills

    cos = load_profile("chief-of-staff")
    assert "music-producer" in str(cos.get("system_prompt", ""))


@pytest.mark.asyncio
async def test_generate_music_tool_local_file_and_vfs(tmp_path: Path):
    fake_client = FakeMusicValstormClient()
    set_media_client_override(fake_client)
    try:
        ref_wav = tmp_path / "ref_instrumental.wav"
        ref_wav.write_bytes(_SAMPLE_WAV)
        out_wav = tmp_path / "bounces" / "funk_cue.wav"
        res_str = await generate_music(
            prompt="Modern nu-disco funk groove, 118 BPM, A Dorian, slap bass, warm Rhodes chords",
            model="lyria-4",
            bpm=118,
            key="A dorian",
            instrumental=True,
            reference_audio=str(ref_wav),
            thought_signature="ts_prev_turn",
            negative_prompt="vocals, clipping",
            output_path=str(out_wav),
            save_to_vfs=True,
            vault_id="vaul_music_1",
            filename="funk_cue.wav",
        )
        data = json.loads(res_str)
        assert data["status"] == "completed"
        assert data["model"] == "lyria-4"
        assert data["bpm"] == 118
        assert data["key"] == "A dorian"
        assert data["thought_signature"] == "ts_lyria4_turn_1"
        assert data["file_id"] == "file_music_vfs_1"
        assert data["output_path"] == str(out_wav.resolve())
        assert data["cost_usd"] == pytest.approx(0.125)
        assert fake_client.music_calls[0]["reference_audio_base64"] == base64.b64encode(_SAMPLE_WAV).decode("ascii")
        assert fake_client.music_calls[0]["thought_signature"] == "ts_prev_turn"
        assert out_wav.is_file()
        assert out_wav.read_bytes() == _SAMPLE_WAV

        # Also test RemotePlatformContext.ai.generate_music facade
        platform = RemotePlatformContext(client=fake_client)
        sdk_out = tmp_path / "sdk_track.wav"
        sdk_res = platform.ai.generate_music(
            prompt="Lo-fi chill beat",
            model="lyria-3-clip-preview",
            output_path=str(sdk_out),
        )
        assert sdk_res["status"] == "completed"
        assert sdk_out.is_file()
    finally:
        set_media_client_override(None)


@pytest.mark.asyncio
async def test_analyze_audio_multimodal_dispatch_and_fallbacks(tmp_path: Path, monkeypatch):
    wav_path = tmp_path / "master.wav"
    wav_path.write_bytes(_SAMPLE_WAV)

    meta = _extract_audio_metadata(wav_path)
    assert meta["sample_rate"] == 48000
    assert meta["channels"] == 2

    captured = {}

    class FakeGeminiAudioProvider:
        async def generate(self, messages, model=None):
            captured["messages"] = messages
            captured["model"] = model
            return SimpleNamespace(content="Tight 118 BPM funk groove in A Dorian; clean low end and smooth ending.")

    monkeypatch.setattr(
        "tools.audio_tool._get_audio_providers",
        lambda: [(FakeGeminiAudioProvider(), "gemini", "gemini-4-neon")],
    )

    out = await analyze_audio(path=str(wav_path), prompt="Audit groove and key coherence.")
    assert "Audio Analysis - Gemini Multimodal" in out
    assert "Tight 118 BPM funk groove" in out
    assert len(captured["messages"]) == 1
    assert captured["messages"][0].images[0].startswith("data:audio/wav;base64,")

    # Unsupported extension returns clean error
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not audio")
    err = await analyze_audio(path=str(bad_file))
    assert "Unsupported audio extension" in err

    # Offline fallback returns metadata cleanly
    monkeypatch.setattr("tools.audio_tool._get_audio_providers", lambda: [])
    fallback = await analyze_audio(path=str(wav_path))
    assert "Audio Metadata" in fallback
    assert "48000 Hz" in fallback
