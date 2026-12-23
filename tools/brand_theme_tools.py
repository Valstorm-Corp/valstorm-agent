"""Custom Brand Kit Theme Card Builder for Valstorm Agent Runtime.

Allows any Valstorm AI agent to extract a customer's brand colors, typography,
and visual tone from a website URL (`web_scrape`) or uploaded brand kit/logo
(`analyze_image`), validate the minimal JSON schema, and return a fenced
```valstorm-theme``` block that renders an interactive 1-click [Apply & Save Theme]
card directly inside Valstorm AI Chat.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from core.tools import ToolRegistry

ALLOWED_THEME_FONTS = (
    "Geist",
    "Inter",
    "Plus Jakarta Sans",
    "DM Sans",
    "Lato",
    "Source Sans 3",
    "Manrope",
)

ALLOWED_WARMTH = ("cool", "neutral", "warm")
ALLOWED_RADIUS = ("sharp", "balanced", "soft")

BRAND_THEME_SYSTEM_GUIDANCE = """## Custom Brand Kit & Desktop Theme Generation (Available in Cloud & Desktop)
When a user asks to brand Valstorm to match their practice, company website, logo, or brand kit (for example: "brand Valstorm after our website", "create a custom theme from this logo", "match our dental practice colors"):
1. **Extract Brand Signals First**:
   - If the user provides a website URL, call `web_scrape(url=..., include_html=True)` to inspect their real colors, tone, and typography.
   - If the user uploads or references a logo, brand guidelines PDF, or screenshot, call `analyze_image(path=..., prompt="Extract primary hex color, secondary/accent hex color, light background surface tint, overall visual warmth (cool/neutral/warm), and typography feel")`.
2. **Build a Validated Brand Theme Card**:
   - Call `build_brand_theme_card(name=..., primary=..., accent=..., surface_light=..., neutral_warmth=..., font=..., radius=..., tagline=..., source_url=...)`.
   - Use clean 6-digit hex colors (`#RRGGBB`) and pick the closest clean UI font from the allowlist (`Geist`, `Inter`, `Plus Jakarta Sans`, `DM Sans`, `Lato`, `Source Sans 3`, `Manrope`).
   - Do not worry about dark-mode math: the desktop theme engine automatically clamps WCAG AA contrast and generates harmonious Light + Dark surface ramps.
3. **Render Inline in Chat**:
   - Include the returned fenced ```valstorm-theme ... ``` `markdown_embed` block verbatim in your reply so the user gets an instant interactive preview card with a 1-click **Apply & Save Theme** button right inside chat."""


_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _normalize_hex(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    m = _HEX_RE.match(raw.strip())
    if not m:
        return None
    digits = m.group(1)
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    return f"#{digits.lower()}"


def _normalize_font(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return "Inter"
    cleaned = raw.strip().lower().replace('"', "").replace("'", "")
    for font in ALLOWED_THEME_FONTS:
        if cleaned == font.lower() or cleaned.startswith(font.lower()):
            return font
    if any(k in cleaned for k in ("serif", "playfair", "cormorant", "lora")):
        return "DM Sans"
    if any(k in cleaned for k in ("jakarta", "poppins", "nunito")):
        return "Plus Jakarta Sans"
    if any(k in cleaned for k in ("manrope", "montserrat", "outfit")):
        return "Manrope"
    if any(k in cleaned for k in ("lato", "open sans")):
        return "Lato"
    if "source" in cleaned:
        return "Source Sans 3"
    if "geist" in cleaned:
        return "Geist"
    return "Inter"


def _slugify_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "brand").lower()).strip("-")[:40]
    return f"custom:{slug or 'brand'}"


def build_brand_theme_card(
    name: str,
    primary: str,
    accent: str,
    tagline: str = "",
    surface_light: str = "",
    surface_dark: str = "",
    neutral_warmth: str = "neutral",
    font: str = "Inter",
    radius: str = "balanced",
    source_url: str = "",
) -> str:
    """Build an interactive inline Brand Theme Preview Card rendered directly inside AI Chat.

    Use this after extracting a practice or company's brand colors from a website (`web_scrape`)
    or logo/brand kit (`analyze_image`) so the user can preview Light + Dark swatches and apply
    the custom theme to Valstorm Desktop in one click.

    Args:
        name: Practice or brand display name (e.g. 'Colite Family Dentistry').
        primary: Brand primary hex color (#RRGGBB, e.g. '#0D1E7A').
        accent: Brand secondary/accent hex color (#RRGGBB, e.g. '#2E7D8B').
        tagline: Short 1-line description of the palette vibe (no em-dashes).
        surface_light: Optional light canvas hex tint (e.g. '#FAF7F2').
        surface_dark: Optional dark canvas hex tint (e.g. '#14161D').
        neutral_warmth: Surface neutral tone: 'cool', 'neutral', or 'warm'.
        font: Clean UI font from allowlist ('Geist', 'Inter', 'Plus Jakarta Sans', 'DM Sans', 'Lato', 'Source Sans 3', 'Manrope').
        radius: Corner roundness style: 'sharp' (6px), 'balanced' (10px), or 'soft' (12px).
        source_url: Optional website URL the brand kit was extracted from.

    Returns:
        JSON string containing `status`, `theme` payload, and `markdown_embed` fenced ```valstorm-theme``` block.
    """
    clean_name = (name or "").strip()[:60]
    if not clean_name:
        return json.dumps({"status": "error", "error": "Brand theme 'name' is required."})

    clean_primary = _normalize_hex(primary)
    if not clean_primary:
        return json.dumps(
            {
                "status": "error",
                "error": f"Invalid 'primary' hex color '{primary}'. Provide a 6-digit hex like '#0D1E7A'.",
            }
        )

    clean_accent = _normalize_hex(accent) or clean_primary
    clean_surface_light = _normalize_hex(surface_light)
    clean_surface_dark = _normalize_hex(surface_dark)
    clean_warmth = (neutral_warmth or "neutral").strip().lower()
    if clean_warmth not in ALLOWED_WARMTH:
        clean_warmth = "neutral"

    clean_radius = (radius or "balanced").strip().lower()
    if clean_radius not in ALLOWED_RADIUS:
        clean_radius = "balanced"

    clean_font = _normalize_font(font)
    clean_tagline = (tagline or "").strip()[:120] or f"Custom brand palette for {clean_name}."
    clean_source_url = (source_url or "").strip()[:240]

    theme_obj: Dict[str, Any] = {
        "id": _slugify_id(clean_name),
        "name": clean_name,
        "tagline": clean_tagline,
        "primary": clean_primary,
        "accent": clean_accent,
        "neutralWarmth": clean_warmth,
        "font": clean_font,
        "radius": clean_radius,
    }
    if clean_surface_light:
        theme_obj["surfaceLight"] = clean_surface_light
    if clean_surface_dark:
        theme_obj["surfaceDark"] = clean_surface_dark
    if clean_source_url:
        theme_obj["sourceUrl"] = clean_source_url

    fenced_block = f"```valstorm-theme\n{json.dumps(theme_obj, indent=2)}\n```"
    return json.dumps(
        {
            "status": "ok",
            "theme": theme_obj,
            "markdown_embed": fenced_block,
            "instructions": (
                "Include the `markdown_embed` fenced ```valstorm-theme``` block verbatim in your reply "
                "so the interactive 1-click Brand Theme Preview Card renders inline for the user."
            ),
        },
        indent=2,
    )


def register_brand_theme_tools(registry: ToolRegistry) -> None:
    """Register the inline Brand Theme Card builder tool on the active agent registry."""
    registry.register(build_brand_theme_card)
