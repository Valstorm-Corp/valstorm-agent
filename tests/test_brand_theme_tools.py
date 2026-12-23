"""Unit tests for Custom Brand Theme Card agent tool (brand_theme_tools.py)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.tools import ToolRegistry
from tools.brand_theme_tools import (
    BRAND_THEME_SYSTEM_GUIDANCE,
    build_brand_theme_card,
    register_brand_theme_tools,
)


def test_build_brand_theme_card_validates_and_normalizes_inputs():
    raw = build_brand_theme_card(
        name="Colite Family Dentistry",
        primary="#0D1E7A",
        accent="2e7d8b",
        surface_light="#FAF7F2",
        neutral_warmth="warm",
        font="Playfair Display",
        radius="soft",
        source_url="https://colitefamilydentistry.com",
    )
    res = json.loads(raw)
    assert res["status"] == "ok"
    theme = res["theme"]
    assert theme["id"] == "custom:colite-family-dentistry"
    assert theme["primary"] == "#0d1e7a"
    assert theme["accent"] == "#2e7d8b"
    assert theme["surfaceLight"] == "#faf7f2"
    assert theme["neutralWarmth"] == "warm"
    # Decorative serif safely maps to clean UI allowlist font
    assert theme["font"] == "DM Sans"
    assert theme["radius"] == "soft"
    assert theme["sourceUrl"] == "https://colitefamilydentistry.com"
    assert res["markdown_embed"].startswith("```valstorm-theme\n")
    assert res["markdown_embed"].endswith("\n```")


def test_build_brand_theme_card_rejects_invalid_primary_hex():
    res = json.loads(
        build_brand_theme_card(
            name="Bad Colors",
            primary="not-a-hex",
            accent="#123456",
        )
    )
    assert res["status"] == "error"
    assert "primary" in res["error"].lower()


def test_register_brand_theme_tools_and_guidance():
    reg = ToolRegistry()
    register_brand_theme_tools(reg)
    assert "build_brand_theme_card" in reg._tools
    assert "Custom Brand Kit & Desktop Theme Generation" in BRAND_THEME_SYSTEM_GUIDANCE
    assert "```valstorm-theme" in BRAND_THEME_SYSTEM_GUIDANCE
