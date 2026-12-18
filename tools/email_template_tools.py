"""Email Template Builder Tools for Valstorm Agent Runtime (FI-770).

Provides deterministic, schema-validated tools used by `Valstorm UI Developer`
(and delegated from `Chief of Staff`) to:
1. Check authoritative `email_template` object permissions & org-admin status.
2. Inspect org schemas (real `{{merge_fields}}`) and existing templates for consistency.
3. Create Version 1 email templates or stage safe drafts inside `email_template.code["draft"]`
   (zero extra table columns), compiling responsive Outlook-safe HTML + plain text.
4. Commit staged drafts (`v(N) -> v(N+1)`) or discard staged drafts cleanly.
5. Emit role-aware fenced ```valstorm-email-preview``` blocks (hiding Admin links from non-admins).
"""

from __future__ import annotations

import html as html_lib
import json
import os
import re
import uuid
from typing import Any, Optional
from urllib.parse import quote

from core.tools import ToolRegistry, tool

from tools.valstorm_client import ValstormApiClient, get_current_tenant_context

ALLOWED_EMAIL_BLOCK_TYPES: tuple[str, ...] = (
    "header",
    "hero",
    "heading",
    "text",
    "image",
    "button",
    "callout",
    "columns",
    "divider",
    "spacer",
    "social",
    "footer",
    "html",
)
_ALLOWED_BLOCK_SET: set[str] = set(ALLOWED_EMAIL_BLOCK_TYPES)

_SYSTEM_MERGE_TOKENS: set[str] = {
    "unsubscribe_url",
    "company_name",
    "company_address",
    "current_year",
    "today",
    "org_name",
}

_NON_ADMIN_NOTICE = (
    "Let me know if there are any changes you'd like me to make! "
    "You must be an admin to manually edit templates in the Admin App."
)


def _escape_attr(val: Any) -> str:
    return html_lib.escape(str(val if val is not None else ""), quote=True)


def _escape_text(val: Any) -> str:
    return html_lib.escape(str(val if val is not None else ""), quote=False)


def _to_inline_style(style: Any) -> str:
    if not isinstance(style, dict):
        return ""
    parts: list[str] = []
    for k, v in style.items():
        if v is None or v == "":
            continue
        css_key = re.sub(r"([A-Z])", r"-\1", str(k)).lower()
        parts.append(f"{css_key}:{v}")
    return ";".join(parts)


def validate_email_blocks(
    raw_blocks: Any,
    *,
    _path: str = "blocks",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validates and normalizes Email Builder block JSON recursively across all 13 supported block types."""
    errors: list[str] = []
    blocks = raw_blocks
    if isinstance(blocks, str):
        try:
            blocks = json.loads(blocks)
        except Exception as exc:
            return [], [f"{_path}: blocks must be valid JSON ({exc})"]

    if not isinstance(blocks, list):
        return [], [f"{_path}: expected a list of block objects."]

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(blocks):
        loc = f"{_path}[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{loc}: each block must be a JSON object.")
            continue

        b_type = str(item.get("type") or "").strip().lower()
        if b_type not in _ALLOWED_BLOCK_SET:
            errors.append(
                f"{loc}: unsupported block type '{b_type}'. "
                f"Allowed types: {', '.join(ALLOWED_EMAIL_BLOCK_TYPES)}."
            )
            continue

        b_id = str(item.get("id") or "").strip()
        if not b_id or b_id in seen_ids:
            b_id = f"blk_{b_type}_{uuid.uuid4().hex[:8]}"
        seen_ids.add(b_id)

        props = item.get("props")
        if props is None:
            props = {}
        if not isinstance(props, dict):
            errors.append(f"{loc}.props: must be a JSON object.")
            continue

        clean_block: dict[str, Any] = {
            "id": b_id,
            "type": b_type,
            "props": dict(props),
        }
        if item.get("name"):
            clean_block["name"] = str(item["name"])

        if b_type == "columns":
            col_count = props.get("columns", 2)
            try:
                col_count_int = max(1, min(4, int(col_count)))
            except (TypeError, ValueError):
                col_count_int = 2
            clean_block["props"]["columns"] = col_count_int

            raw_children = item.get("children")
            if raw_children is None:
                raw_children = [[] for _ in range(col_count_int)]
            if not isinstance(raw_children, list):
                errors.append(f"{loc}.children: columns block children must be a list of column lists.")
                continue

            clean_children: list[list[dict[str, Any]]] = []
            for col_idx, col_items in enumerate(raw_children):
                col_norm, col_errs = validate_email_blocks(
                    col_items, _path=f"{loc}.children[{col_idx}]"
                )
                errors.extend(col_errs)
                clean_children.append(col_norm)
            while len(clean_children) < col_count_int:
                clean_children.append([])
            clean_block["children"] = clean_children

        normalized.append(clean_block)

    return normalized, errors


def _collect_strings_from_blocks(blocks: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            texts.append(obj)
        elif isinstance(obj, list):
            for el in obj:
                _walk(el)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)

    _walk(blocks)
    return texts


def extract_mustache_variables(texts: list[str]) -> list[str]:
    """Extracts unique `{{variable}}` merge tokens from a list of strings."""
    found: list[str] = []
    seen: set[str] = set()
    pattern = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")
    for txt in texts:
        if not isinstance(txt, str):
            continue
        for match in pattern.findall(txt):
            token = match.strip()
            if token and token not in seen:
                seen.add(token)
                found.append(token)
    return found


def validate_merge_fields(
    tokens: list[str],
    schema_fields: dict[str, set[str]],
) -> list[str]:
    """Checks `{{object.field}}` tokens against discovered org schema fields and returns warnings."""
    warnings: list[str] = []
    for token in tokens:
        low = token.lower()
        if low in _SYSTEM_MERGE_TOKENS:
            continue
        if "." not in token:
            continue
        obj_name, field_name = token.split(".", 1)
        obj_key = obj_name.strip().lower()
        field_key = field_name.strip().split(".", 1)[0]
        if obj_key in schema_fields and field_key not in schema_fields[obj_key]:
            warnings.append(
                f"Merge field '{{{{{token}}}}}' was not found on schema '{obj_key}'. "
                f"Verify the exact field API name."
            )
    return warnings


def compile_email_blocks_to_html(
    blocks: list[dict[str, Any]],
    background_color: str = "#f4f4f4",
    content_background_color: str = "#ffffff",
    *,
    preheader: str = "",
    subject: str = "Email Template",
) -> str:
    """Compiles structured Email Builder blocks into responsive, Outlook-safe HTML (mirrors Utils.tsx)."""

    def _render(block_list: list[dict[str, Any]]) -> str:
        out: list[str] = []
        for block in block_list or []:
            b_type = block.get("type")
            props = block.get("props") or {}
            style = props.get("style") or {}
            children = block.get("children") or []

            if b_type == "header":
                bg = style.get("backgroundColor") or "#0f172a"
                fg = style.get("color") or "#ffffff"
                pad = style.get("padding") or "20px 24px"
                align = style.get("textAlign") or "center"
                logo_url = props.get("logoUrl") or ""
                brand_name = props.get("brandName") or ""
                tagline = props.get("tagline") or ""
                logo_html = (
                    f'<img src="{_escape_attr(logo_url)}" alt="{_escape_attr(props.get("logoAlt") or brand_name or "Logo")}" '
                    f'style="width:{_escape_attr(props.get("logoWidth") or "140px")};max-width:100%;height:auto;'
                    f'display:inline-block;border:0;margin-bottom:{"8px" if (brand_name or tagline) else "0"};" />'
                    if logo_url
                    else ""
                )
                brand_html = (
                    f'<div style="font-size:20px;font-weight:700;line-height:1.25;color:{_escape_attr(fg)};">'
                    f"{_escape_text(brand_name)}</div>"
                    if brand_name
                    else ""
                )
                tag_html = (
                    f'<div style="font-size:13px;line-height:1.4;opacity:0.85;margin-top:4px;color:{_escape_attr(fg)};">'
                    f"{_escape_text(tagline)}</div>"
                    if tagline
                    else ""
                )
                merged_style = {"backgroundColor": bg, "color": fg, "padding": pad, "textAlign": align, **style}
                out.append(
                    f'<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" bgcolor="{_escape_attr(bg)}">'
                    f'<tr><td align="{_escape_attr(align)}" style="{_to_inline_style(merged_style)}">'
                    f"{logo_html}{brand_html}{tag_html}</td></tr></table>"
                )

            elif b_type == "hero":
                bg = style.get("backgroundColor") or "#eef2ff"
                fg = style.get("color") or "#0f172a"
                pad = style.get("padding") or "36px 28px"
                align = style.get("textAlign") or "center"
                bg_img = props.get("backgroundImage") or ""
                extra_bg = (
                    {"backgroundImage": f"url('{bg_img}')", "backgroundSize": "cover", "backgroundPosition": "center"}
                    if bg_img
                    else {}
                )
                btn_style = {
                    "display": "inline-block",
                    "backgroundColor": "#5100ff",
                    "color": "#ffffff",
                    "padding": "12px 24px",
                    "borderRadius": "6px",
                    "textDecoration": "none",
                    "fontWeight": "600",
                    "fontSize": "15px",
                    "msoPaddingAlt": "0",
                    **(props.get("buttonStyle") or {}),
                }
                eyebrow = props.get("eyebrow") or ""
                title_txt = props.get("title") or ""
                subtitle_txt = props.get("subtitle") or ""
                btn_txt = props.get("buttonText") or ""
                btn_link = props.get("buttonLink") or "#"

                eyebrow_html = (
                    f'<div style="font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'
                    f'opacity:0.8;margin-bottom:10px;color:{_escape_attr(fg)};">{_escape_text(eyebrow)}</div>'
                    if eyebrow
                    else ""
                )
                title_html = (
                    f'<h1 style="margin:0 0 12px 0;font-size:28px;font-weight:700;line-height:1.25;'
                    f'color:{_escape_attr(fg)};">{_escape_text(title_txt)}</h1>'
                    if title_txt
                    else ""
                )
                sub_margin = "0 0 22px 0" if btn_txt else "0"
                sub_html = (
                    f'<p style="margin:{sub_margin};font-size:16px;line-height:1.55;opacity:0.9;'
                    f'color:{_escape_attr(fg)};">{_escape_text(subtitle_txt)}</p>'
                    if subtitle_txt
                    else ""
                )
                margin_css = "0 auto" if align == "center" else ("0 0 0 auto" if align == "right" else "0")
                cta_html = (
                    f'<table role="presentation" border="0" cellspacing="0" cellpadding="0" align="{_escape_attr(align)}" style="margin:{margin_css};">'
                    f'<tr><td align="center" bgcolor="{_escape_attr(btn_style["backgroundColor"])}" '
                    f'style="border-radius:{_escape_attr(btn_style.get("borderRadius", "6px"))};">'
                    f'<a href="{_escape_attr(btn_link)}" target="_blank" style="{_to_inline_style(btn_style)}">'
                    f"{_escape_text(btn_txt)}</a></td></tr></table>"
                    if btn_txt
                    else ""
                )
                merged_style = {"backgroundColor": bg, "color": fg, "padding": pad, "textAlign": align, **extra_bg, **style}
                out.append(
                    f'<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" bgcolor="{_escape_attr(bg)}">'
                    f'<tr><td align="{_escape_attr(align)}" style="{_to_inline_style(merged_style)}">'
                    f"{eyebrow_html}{title_html}{sub_html}{cta_html}</td></tr></table>"
                )

            elif b_type == "heading":
                level = props.get("level") if props.get("level") in ("h1", "h2", "h3") else "h2"
                size_map = {"h1": "28px", "h2": "22px", "h3": "18px"}
                h_style = {
                    "margin": "0",
                    "fontSize": style.get("fontSize") or size_map[level],
                    "fontWeight": "700",
                    "lineHeight": "1.3",
                    "color": style.get("color") or "#0f172a",
                    "textAlign": style.get("textAlign") or "left",
                }
                wrap_style = {"padding": "12px 20px", **style}
                out.append(
                    f'<div style="{_to_inline_style(wrap_style)}"><{level} style="{_to_inline_style(h_style)}">'
                    f"{_escape_text(props.get('text') or '')}</{level}></div>"
                )

            elif b_type == "callout":
                accent = props.get("accentColor") or "#5100ff"
                box_style = {
                    "backgroundColor": "#f5f3ff",
                    "color": "#1e1b4b",
                    "padding": "16px 20px",
                    "borderLeft": f"4px solid {accent}",
                    "borderRadius": "4px",
                    "lineHeight": "1.5",
                    **style,
                }
                c_title = props.get("title") or ""
                title_html = (
                    f'<div style="font-weight:700;font-size:15px;margin-bottom:6px;">{_escape_text(c_title)}</div>'
                    if c_title
                    else ""
                )
                out.append(
                    '<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0">'
                    '<tr><td style="padding:10px 20px;">'
                    f'<div style="{_to_inline_style(box_style)}">{title_html}'
                    f'<div style="font-size:14px;">{props.get("content") or ""}</div></div>'
                    "</td></tr></table>"
                )

            elif b_type == "spacer":
                h = props.get("height") or "24px"
                out.append(
                    '<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0">'
                    f'<tr><td style="height:{_escape_attr(h)};line-height:{_escape_attr(h)};font-size:1px;">&nbsp;</td></tr>'
                    "</table>"
                )

            elif b_type == "social":
                accent = props.get("accentColor") or "#5100ff"
                align = style.get("textAlign") or "center"
                links = props.get("links") if isinstance(props.get("links"), list) else []
                links_html = "".join(
                    f'<a href="{_escape_attr((item or {}).get("url") or "#")}" target="_blank" '
                    f'style="display:inline-block;margin:4px 6px;padding:6px 14px;border-radius:999px;'
                    f'border:1px solid {_escape_attr(accent)};color:{_escape_attr(accent)};'
                    f'font-size:13px;font-weight:600;text-decoration:none;">'
                    f'{_escape_text((item or {}).get("label") or (item or {}).get("url") or "Link")}</a>'
                    for item in links
                )
                merged_style = {"padding": "14px 20px", "textAlign": align, **style}
                out.append(
                    '<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0">'
                    f'<tr><td align="{_escape_attr(align)}" style="{_to_inline_style(merged_style)}">{links_html}</td></tr>'
                    "</table>"
                )

            elif b_type == "footer":
                bg = style.get("backgroundColor") or "#f8fafc"
                fg = style.get("color") or "#64748b"
                align = style.get("textAlign") or "center"
                comp = props.get("companyName") or ""
                addr = props.get("address") or ""
                legal = props.get("legalText") or ""
                unsub_txt = props.get("unsubscribeText") or ""
                unsub_url = props.get("unsubscribeUrl") or "{{unsubscribe_url}}"
                parts_html = ""
                if comp:
                    parts_html += f'<div style="font-weight:600;">{_escape_text(comp)}</div>'
                if addr:
                    parts_html += f"<div>{_escape_text(addr)}</div>"
                if legal:
                    parts_html += f'<div style="margin-top:6px;">{_escape_text(legal)}</div>'
                if unsub_txt:
                    parts_html += (
                        f'<div style="margin-top:8px;"><a href="{_escape_attr(unsub_url)}" target="_blank" '
                        f'style="color:{_escape_attr(fg)};text-decoration:underline;">{_escape_text(unsub_txt)}</a></div>'
                    )
                merged_style = {
                    "backgroundColor": bg,
                    "color": fg,
                    "padding": "20px 24px",
                    "textAlign": align,
                    "fontSize": "12px",
                    "lineHeight": "1.6",
                    "borderTop": "1px solid #e2e8f0",
                    **style,
                }
                out.append(
                    f'<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" bgcolor="{_escape_attr(bg)}">'
                    f'<tr><td align="{_escape_attr(align)}" style="{_to_inline_style(merged_style)}">{parts_html}</td></tr></table>'
                )

            elif b_type == "text":
                out.append(f'<div style="{_to_inline_style(style)}">{props.get("content") or ""}</div>')

            elif b_type == "image":
                align = style.get("textAlign")
                margin = "0 auto" if align == "center" else ("0 0 0 auto" if align == "right" else "0 auto 0 0")
                img_html = (
                    f'<img src="{_escape_attr(props.get("src") or "")}" alt="{_escape_attr(props.get("alt") or "")}" '
                    f'style="width:{_escape_attr(props.get("width") or "100%")};max-width:100%;height:auto;display:block;border:0;margin:{margin};" />'
                )
                link = props.get("link") or ""
                inner = f'<a href="{_escape_attr(link)}" target="_blank">{img_html}</a>' if link else img_html
                out.append(f'<div style="{_to_inline_style(style)}">{inner}</div>')

            elif b_type == "button":
                container_style = props.get("containerStyle") or {}
                align = container_style.get("textAlign") or "center"
                btn_style = {"display": "inline-block", "textDecoration": "none", "msoPaddingAlt": "0", **style}
                out.append(
                    f'<div style="{_to_inline_style({"textAlign": align, **container_style})}">'
                    f'<a href="{_escape_attr(props.get("link") or "#")}" target="_blank" style="{_to_inline_style(btn_style)}">'
                    f'{_escape_text(props.get("text") or "Button")}</a></div>'
                )

            elif b_type == "divider":
                out.append(
                    f'<div style="padding:{_escape_attr(style.get("padding") or "0")}">'
                    f'<hr style="border:none;border-top:{_escape_attr(style.get("borderTop") or "1px solid #ccc")};'
                    f'margin:{_escape_attr(style.get("margin") or "0")}" /></div>'
                )

            elif b_type == "html":
                out.append(f'<div style="{_to_inline_style(style)}">{props.get("html") or ""}</div>')

            elif b_type == "columns":
                col_count = max(1, int(props.get("columns") or len(children) or 2))
                col_width = 100 / col_count
                col_styles = props.get("columnStyles") if isinstance(props.get("columnStyles"), list) else []
                cols_html = ""
                for idx, col_blocks in enumerate(children):
                    c_style = col_styles[idx] if idx < len(col_styles) and isinstance(col_styles[idx], dict) else {}
                    cols_html += (
                        f'<td class="val-email-col" width="{col_width:g}%" valign="top" style="{_to_inline_style(c_style)}">'
                        f"{_render(col_blocks)}</td>"
                    )
                out.append(
                    f'<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" style="{_to_inline_style(style)}">'
                    f"<tr>{cols_html}</tr></table>"
                )

        return "\n".join(out)

    block_html = _render(blocks)
    preheader_html = (
        f'<div data-valstorm-preheader="true" style="display:none;max-height:0;overflow:hidden;opacity:0;'
        f'color:transparent;mso-hide:all;">{_escape_text(preheader)}</div>'
        if preheader
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en" xmlns="http://www.w3.org/1999/xhtml" xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta http-equiv="X-UA-Compatible" content="IE=edge">
  <title>{_escape_text(subject)}</title>
  <style type="text/css">
    body, table, td, a {{ -webkit-text-size-adjust: 100%; -ms-text-size-adjust: 100%; }}
    table, td {{ mso-table-lspace: 0pt; mso-table-rspace: 0pt; }}
    img {{ -ms-interpolation-mode: bicubic; border: 0; outline: none; text-decoration: none; }}
    @media only screen and (max-width: 620px) {{
      .val-email-container {{ width: 100% !important; max-width: 100% !important; margin-top: 0 !important; margin-bottom: 0 !important; }}
      .val-email-col {{ display: block !important; width: 100% !important; box-sizing: border-box !important; }}
    }}
  </style>
</head>
<body style="margin:0;padding:0;background-color:{_escape_attr(background_color)};font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
  {preheader_html}
  <table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" bgcolor="{_escape_attr(background_color)}">
    <tr>
      <td align="center" style="padding:16px 8px;">
        <!--[if mso]>
        <table role="presentation" align="center" border="0" cellspacing="0" cellpadding="0" width="600">
          <tr>
            <td align="center" valign="top" width="600">
        <![endif]-->
        <table role="presentation" class="val-email-container" width="600" border="0" cellspacing="0" cellpadding="0" bgcolor="{_escape_attr(content_background_color)}" style="width:100%;max-width:600px;margin:0 auto;background-color:{_escape_attr(content_background_color)};border-radius:8px;overflow:hidden;box-shadow:0 2px 10px rgba(15,23,42,0.06);">
          <tr>
            <td>
              {block_html}
            </td>
          </tr>
        </table>
        <!--[if mso]>
            </td>
          </tr>
        </table>
        <![endif]-->
      </td>
    </tr>
  </table>
</body>
</html>""".strip()


def compile_html_to_plain_text(html_str: str) -> str:
    """Converts compiled email HTML into a clean plain-text fallback (`text_message`)."""
    if not html_str or not isinstance(html_str, str):
        return ""
    text = html_str
    text = re.sub(r"<head[\s\S]*?</head>", "", text, flags=re.I)
    text = re.sub(r"<style[\s\S]*?</style>", "", text, flags=re.I)
    text = re.sub(r"<script[\s\S]*?</script>", "", text, flags=re.I)
    text = re.sub(r'<div[^>]*data-valstorm-preheader="true"[^>]*>[\s\S]*?</div>', "", text, flags=re.I)
    text = re.sub(r"<!--[\s\S]*?-->", "", text)

    def _replace_anchor(match: re.Match) -> str:
        href = (match.group(1) or "").strip()
        label = re.sub(r"<[^>]+>", "", match.group(2) or "").strip()
        if not label:
            return href if href and href != "#" else ""
        if not href or href == "#" or label == href:
            return label
        return f"{label} ({href})"

    text = re.sub(r"""<a\b[^>]*href=["']([^"']+)["'][^>]*>([\s\S]*?)</a>""", _replace_anchor, text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</(p|div|h1|h2|h3|h4|h5|h6|tr|li|section|header|footer)>", "\n", text, flags=re.I)
    text = re.sub(r"<hr\b[^>]*>", "\n---\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    compact: list[str] = []
    for ln in lines:
        if ln or (compact and compact[-1]):
            compact.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(compact)).strip()


def resolve_admin_email_builder_url(
    template_id: str,
    org_id: Optional[str] = None,
    api_base_url: Optional[str] = None,
) -> str:
    """Resolves the environment-aware Admin App Email Builder deep link for a template ID."""
    override = (os.environ.get("VALSTORM_ADMIN_URL") or "").strip().rstrip("/")
    if override:
        admin_base = override
    else:
        api = (api_base_url or os.environ.get("VALSTORM_API_URL") or "").strip().lower()
        if any(tok in api for tok in ("localhost", "127.0.0.1", "host.docker.internal", "open-api")):
            admin_base = "http://localhost:5190"
        elif "api-dev.valstorm.com" in api or "dev.valstorm.com" in api:
            admin_base = "https://admin-dev.valstorm.com"
        else:
            admin_base = "https://admin.valstorm.com"

    clean_id = quote(str(template_id).strip(), safe="")
    url = f"{admin_base}/view/email_template/{clean_id}"
    if org_id and str(org_id).strip():
        url = f"{url}?org_id={quote(str(org_id).strip(), safe='')}"
    return url


def build_email_preview_card_block(
    *,
    template_id: str,
    name: str,
    subject: str,
    preheader: Optional[str] = None,
    version: int = 1,
    has_draft: bool = False,
    is_draft: bool = False,
    is_admin: bool = False,
    admin_edit_url: Optional[str] = None,
    block_count: Optional[int] = None,
) -> str:
    """Builds the fenced ```valstorm-email-preview``` JSON block rendered by Valstorm Desktop/Web."""
    payload = {
        "template_id": template_id,
        "name": name,
        "subject": subject,
        "preheader": preheader or "",
        "version": int(version or 1),
        "has_draft": bool(has_draft),
        "is_draft": bool(is_draft),
        "preview_uri": f"app://template-preview/email/{template_id}",
        "is_admin": bool(is_admin),
        "admin_edit_url": admin_edit_url if is_admin else None,
        **({"block_count": int(block_count)} if block_count is not None else {}),
    }
    return f"```valstorm-email-preview\n{json.dumps(payload, indent=2)}\n```"


def _resolve_org_id(access: dict[str, Any]) -> Optional[str]:
    org = access.get("organization_id")
    if org:
        return str(org)
    t_ctx = get_current_tenant_context()
    if t_ctx and t_ctx.org_id:
        return str(t_ctx.org_id)
    return None


def _extract_schema_field_names(schema_obj: Any) -> set[str]:
    fields: set[str] = set()
    if isinstance(schema_obj, dict):
        props = schema_obj.get("properties")
        if isinstance(props, dict):
            fields.update(str(k) for k in props.keys())
        raw_fields = schema_obj.get("fields")
        if isinstance(raw_fields, list):
            for f in raw_fields:
                if isinstance(f, dict) and f.get("api_name"):
                    fields.add(str(f["api_name"]))
    return fields


def create_email_template_tools(client: Optional[ValstormApiClient] = None) -> list[Any]:
    """Creates Email Template Builder tools bound to a specific ValstormApiClient instance."""
    api_client = client or ValstormApiClient()

    @tool
    async def email_template_check_access() -> str:
        """Checks whether the current user has permission to view/create/update `email_template` records and whether they are an org admin.

        ALWAYS call this FIRST before asking clarifying questions or building an email template.
        If the user lacks `email_template` permissions, immediately inform them politely and stop.
        """
        access = await api_client.get_object_access("email_template")
        can_read = bool(access.get("can_read"))
        can_create = bool(access.get("can_create"))
        can_update = bool(access.get("can_update"))
        is_admin = bool(access.get("is_admin"))
        allowed = can_read or can_create or can_update

        if not allowed:
            guidance = (
                "ACCESS DENIED: This user does not have permission to view or create email templates. "
                "Politely inform them that they lack Email Template permissions and ask their administrator for access."
            )
        elif not can_create and not can_update:
            guidance = (
                "READ-ONLY: This user can view existing email templates but does not have permission "
                "to create or edit them. Inform them politely if they asked to create/update a template."
            )
        elif is_admin:
            guidance = (
                "FULL ACCESS (ADMIN): User can create/update email templates AND edit them manually in the Admin App. "
                "Include BOTH the clickable visual preview card AND the direct Admin Editor link underneath."
            )
        else:
            guidance = (
                "NON-ADMIN WITH TEMPLATE PERMISSIONS: User can create/update email templates through AI, "
                "but is NOT an Admin. Include ONLY the clickable visual preview card (NO Admin link) and say: "
                f'"{_NON_ADMIN_NOTICE}"'
            )

        return json.dumps(
            {
                **access,
                "allowed": allowed,
                "guidance": guidance,
            },
            indent=2,
        )

    @tool
    async def email_template_inspect_context(
        object_names: Optional[str] = None,
        limit_templates: int = 10,
    ) -> str:
        """Silently discovers existing email templates and real CRM schema fields for accurate `{{merge_fields}}`.

        Args:
            object_names: Optional comma-separated schema API names to inspect (e.g. 'contact,deal,account'). Defaults to 'contact,lead,account,deal'.
            limit_templates: Maximum existing email templates to list for style/naming awareness (default: 10).
        """
        access = await api_client.get_object_access("email_template")
        if not access.get("can_read"):
            return json.dumps(
                {
                    "error": "Permission denied: user cannot read email_template records.",
                    "can_read": False,
                }
            )

        safe_limit = max(1, min(25, int(limit_templates or 10)))
        existing_templates: list[dict[str, Any]] = []
        try:
            rows = await api_client.sql_query(
                f"SELECT id, name, subject, code FROM email_template LIMIT {safe_limit}",
                limit=safe_limit,
            )
            if isinstance(rows, dict):
                rows = rows.get("data") or rows.get("records") or []
            for r in rows or []:
                if not isinstance(r, dict):
                    continue
                raw_code = r.get("code")
                if isinstance(raw_code, str):
                    try:
                        raw_code = json.loads(raw_code)
                    except Exception:
                        raw_code = {}
                ver = raw_code.get("version", 1) if isinstance(raw_code, dict) else 1
                has_draft = bool(isinstance(raw_code, dict) and raw_code.get("draft"))
                existing_templates.append(
                    {
                        "id": r.get("id"),
                        "name": r.get("name"),
                        "subject": r.get("subject"),
                        "version": ver,
                        "has_draft": has_draft,
                    }
                )
        except Exception:
            existing_templates = []

        target_list = [
            s.strip().lower()
            for s in (object_names or "contact,lead,account,deal").split(",")
            if s.strip()
        ]
        schema_fields: dict[str, list[str]] = {}
        for obj_name in target_list[:6]:
            try:
                schema_obj = await api_client.schema_inspect(api_name=obj_name)
                names = sorted(_extract_schema_field_names(schema_obj))
                if names:
                    schema_fields[obj_name] = names[:40]
            except Exception:
                continue

        return json.dumps(
            {
                "existing_templates": existing_templates,
                "schema_fields": schema_fields,
                "allowed_block_types": list(ALLOWED_EMAIL_BLOCK_TYPES),
            },
            indent=2,
        )

    @tool
    async def email_template_create_or_stage_draft(
        name: str,
        subject: str,
        blocks: str | list[dict[str, Any]],
        template_id: Optional[str] = None,
        preheader: Optional[str] = None,
        background_color: str = "#f4f4f4",
        content_background_color: str = "#ffffff",
        target_objects: Optional[str] = None,
    ) -> str:
        """Creates a Version 1 `email_template` (when `template_id` is omitted) OR stages a safe Draft inside `code["draft"]` on an existing template.

        Validates all blocks against the 13 supported Admin Email Builder block types, checks `{{object.field}}`
        merge fields against real org schemas, compiles responsive Outlook-safe HTML + plain text, enforces
        permissions, and returns the fenced ```valstorm-email-preview``` card block to embed verbatim.

        Args:
            name: Clear template name (e.g. 'Customer Welcome Onboarding').
            subject: Email subject line (supports `{{contact.first_name}}` Mustache tags).
            blocks: List of Email Builder block dicts (or JSON string) using supported types:
                    header, hero, heading, text, image, button, callout, columns, divider, spacer, social, footer, html.
            template_id: Optional existing `emat_...` ID. Omit to create Version 1; provide to stage a safe draft without overwriting live sends.
            preheader: Optional short inbox preview snippet shown beside the subject line.
            background_color: Outer email canvas background color (default '#f4f4f4').
            content_background_color: Inner 600px card background color (default '#ffffff').
            target_objects: Optional comma-separated schema names (e.g. 'contact,deal') to validate merge fields against.
        """
        is_update = bool(template_id and str(template_id).strip())
        access = await api_client.get_object_access("email_template")
        required_op = "can_update" if is_update else "can_create"
        if not access.get(required_op):
            verb = "update" if is_update else "create"
            return (
                f"Permission denied: You do not have permission to {verb} email templates "
                f"in this organization. Please ask your organization administrator for Email Template access."
            )

        clean_name = (name or "").strip()
        clean_subject = (subject or "").strip()
        if not clean_name:
            return "Validation error: 'name' is required."
        if not clean_subject:
            return "Validation error: 'subject' is required."

        normalized_blocks, block_errors = validate_email_blocks(blocks)
        if block_errors:
            return "Block validation failed:\n- " + "\n- ".join(block_errors)
        if not normalized_blocks:
            return "Validation error: 'blocks' must contain at least one email block."

        # Validate merge fields against real org schemas when target_objects provided
        warnings: list[str] = []
        tokens = extract_mustache_variables(
            [clean_subject, preheader or "", *_collect_strings_from_blocks(normalized_blocks)]
        )
        obj_names_to_check: set[str] = {
            s.strip().lower() for s in (target_objects or "").split(",") if s.strip()
        }
        for tok in tokens:
            if "." in tok:
                obj_names_to_check.add(tok.split(".", 1)[0].strip().lower())
        if obj_names_to_check:
            schema_map: dict[str, set[str]] = {}
            for obj_name in sorted(obj_names_to_check)[:5]:
                try:
                    s_obj = await api_client.schema_inspect(api_name=obj_name)
                    fields = _extract_schema_field_names(s_obj)
                    if fields:
                        schema_map[obj_name] = fields
                except Exception:
                    continue
            if schema_map:
                warnings = validate_merge_fields(tokens, schema_map)

        compiled_html = compile_email_blocks_to_html(
            normalized_blocks,
            background_color=background_color or "#f4f4f4",
            content_background_color=content_background_color or "#ffffff",
            preheader=preheader or "",
            subject=clean_subject,
        )
        compiled_plain = compile_html_to_plain_text(compiled_html)

        is_admin = bool(access.get("is_admin"))
        org_id = _resolve_org_id(access)
        api_base = getattr(api_client, "base_url", None)

        if is_update:
            clean_tid = str(template_id).strip()
            draft_code = {
                "blocks": normalized_blocks,
                "backgroundColor": background_color or "#f4f4f4",
                "contentBackgroundColor": content_background_color or "#ffffff",
            }
            staged = await api_client.stage_email_template_draft(
                clean_tid,
                {
                    "subject": clean_subject,
                    "preheader": preheader,
                    "code": draft_code,
                    "body": compiled_html,
                    "html_message": compiled_html,
                    "text_message": compiled_plain,
                },
            )
            saved_id = str((staged or {}).get("id") or clean_tid)
            saved_version = int((staged or {}).get("version") or 1)
            admin_url = (
                resolve_admin_email_builder_url(saved_id, org_id, api_base) if is_admin else None
            )
            card_block = build_email_preview_card_block(
                template_id=saved_id,
                name=(staged or {}).get("name") or clean_name,
                subject=clean_subject,
                preheader=preheader,
                version=saved_version,
                has_draft=True,
                is_draft=True,
                is_admin=is_admin,
                admin_edit_url=admin_url,
                block_count=len(normalized_blocks),
            )
            summary = {
                "status": "draft_staged",
                "template_id": saved_id,
                "name": (staged or {}).get("name") or clean_name,
                "subject": clean_subject,
                "version": saved_version,
                "next_version": saved_version + 1,
                "has_draft": True,
                "is_admin": is_admin,
                "preview_uri": f"app://template-preview/email/{saved_id}",
                "admin_edit_url": admin_url,
                "warnings": warnings,
                "next_step_guidance": (
                    f"Show the preview card verbatim. Live v{saved_version} is untouched. "
                    f"Ask whether the user wants to save this draft as v{saved_version + 1}, tweak anything, or discard the draft."
                    + (
                        f" Include the direct Admin Editor link: {admin_url}"
                        if is_admin and admin_url
                        else f" Do NOT include any Admin URL. Tell the user: {_NON_ADMIN_NOTICE}"
                    )
                ),
            }
            return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

        # Create Version 1 — ZERO extra table columns; version & preheader stored inside `code`!
        code_payload: dict[str, Any] = {
            "blocks": normalized_blocks,
            "backgroundColor": background_color or "#f4f4f4",
            "contentBackgroundColor": content_background_color or "#ffffff",
            "version": 1,
        }
        if preheader:
            code_payload["preheader"] = preheader

        record_payload = {
            "name": clean_name,
            "subject": clean_subject,
            "body": compiled_html,
            "html_message": compiled_html,
            "text_message": compiled_plain,
            "code": code_payload,
        }
        created_res = await api_client.records_create("email_template", [record_payload])
        created_rec = (
            created_res[0]
            if isinstance(created_res, list) and created_res
            else (
                created_res.get("data", [{}])[0]
                if isinstance(created_res, dict) and isinstance(created_res.get("data"), list) and created_res["data"]
                else (created_res if isinstance(created_res, dict) else {})
            )
        )
        saved_id = str(created_rec.get("id") or "")
        admin_url = (
            resolve_admin_email_builder_url(saved_id, org_id, api_base)
            if (is_admin and saved_id)
            else None
        )
        card_block = build_email_preview_card_block(
            template_id=saved_id,
            name=clean_name,
            subject=clean_subject,
            preheader=preheader,
            version=1,
            has_draft=False,
            is_draft=False,
            is_admin=is_admin,
            admin_edit_url=admin_url,
            block_count=len(normalized_blocks),
        )
        summary = {
            "status": "created_v1",
            "template_id": saved_id,
            "name": clean_name,
            "subject": clean_subject,
            "version": 1,
            "has_draft": False,
            "is_admin": is_admin,
            "preview_uri": f"app://template-preview/email/{saved_id}",
            "admin_edit_url": admin_url,
            "warnings": warnings,
            "next_step_guidance": (
                "Include the fenced ```valstorm-email-preview``` block verbatim so the user can click to preview Version 1 in a new tab. "
                + (
                    f"Underneath the preview, provide the direct Admin Email Builder link ({admin_url}), "
                    "ask if they'd like you to update anything, and note they can tweak any block manually in the Admin App."
                    if is_admin and admin_url
                    else f"Do NOT include any Admin link. Tell the user: {_NON_ADMIN_NOTICE}"
                )
            ),
        }
        return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

    @tool
    async def email_template_manage_draft(
        template_id: str,
        action: str,
    ) -> str:
        """Commits (`action='commit'`) a staged email template draft as the next live version (`v(N+1)`) or discards (`action='discard'`) it.

        Args:
            template_id: The `emat_...` template record ID.
            action: Either 'commit' (save draft as next live version) or 'discard' (drop draft and keep live version).
        """
        clean_id = (template_id or "").strip()
        clean_action = (action or "").strip().lower()
        if not clean_id:
            return "Validation error: 'template_id' is required."
        if clean_action not in ("commit", "discard"):
            return "Validation error: 'action' must be either 'commit' or 'discard'."

        access = await api_client.get_object_access("email_template")
        if not access.get("can_update"):
            return (
                "Permission denied: You do not have permission to update email templates "
                "in this organization."
            )

        is_admin = bool(access.get("is_admin"))
        org_id = _resolve_org_id(access)
        api_base = getattr(api_client, "base_url", None)

        if clean_action == "commit":
            res = await api_client.commit_email_template_draft(clean_id)
            status_label = "draft_committed"
        else:
            res = await api_client.discard_email_template_draft(clean_id)
            status_label = "draft_discarded"

        saved_version = int((res or {}).get("version") or 1)
        admin_url = resolve_admin_email_builder_url(clean_id, org_id, api_base) if is_admin else None
        card_block = build_email_preview_card_block(
            template_id=clean_id,
            name=(res or {}).get("name") or "Email Template",
            subject=(res or {}).get("subject") or "",
            preheader=(res or {}).get("preheader"),
            version=saved_version,
            has_draft=False,
            is_draft=False,
            is_admin=is_admin,
            admin_edit_url=admin_url,
        )
        summary = {
            "status": status_label,
            "template_id": clean_id,
            "version": saved_version,
            "has_draft": False,
            "is_admin": is_admin,
            "preview_uri": f"app://template-preview/email/{clean_id}",
            "admin_edit_url": admin_url,
            "non_admin_notice": None if is_admin else _NON_ADMIN_NOTICE,
        }
        return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

    @tool
    async def email_template_preview(
        template_id: str,
        use_draft: bool = False,
    ) -> str:
        """Returns the clickable read-only visual preview card (```valstorm-email-preview```) and role-aware Admin link for an existing email template.

        ALWAYS call this tool whenever a user asks to preview, view, look at, or inspect an email template!

        Args:
            template_id: The `emat_...` (or legacy `temp_...`) email template record ID.
            use_draft: Set True to preview the staged draft instead of the live version (if a draft exists).
        """
        clean_id = (template_id or "").strip()
        if not clean_id:
            return "Validation error: 'template_id' is required."

        access = await api_client.get_object_access("email_template")
        if not access.get("can_read"):
            return (
                "Permission denied: You do not have permission to view email templates "
                "in this organization. Please ask your organization administrator for Email Template access."
            )

        is_admin = bool(access.get("is_admin"))
        org_id = _resolve_org_id(access)
        api_base = getattr(api_client, "base_url", None)

        preview_res = await api_client.preview_email_template(
            {
                "template_id": clean_id,
                "preserve_unresolved": True,
                "use_draft": bool(use_draft),
            }
        )

        # Fetch template name cleanly
        tmpl_name = "Email Template"
        block_count: Optional[int] = None
        try:
            safe_id = clean_id.replace("'", "")
            rows = await api_client.sql_query(
                f"SELECT id, name, code FROM email_template WHERE id = '{safe_id}' LIMIT 1",
                limit=1,
            )
            if isinstance(rows, dict):
                rows = rows.get("data") or rows.get("records") or []
            if rows and isinstance(rows[0], dict):
                if rows[0].get("name"):
                    tmpl_name = str(rows[0]["name"])
                raw_code = rows[0].get("code")
                if isinstance(raw_code, str):
                    try:
                        raw_code = json.loads(raw_code)
                    except Exception:
                        raw_code = None
                if isinstance(raw_code, dict) and isinstance(raw_code.get("blocks"), list):
                    block_count = len(raw_code["blocks"])
                elif isinstance(raw_code, list):
                    block_count = len(raw_code)
        except Exception:
            pass

        saved_version = int((preview_res or {}).get("version") or 1)
        has_draft = bool((preview_res or {}).get("has_draft"))
        previewing_draft = bool((preview_res or {}).get("previewing_draft"))
        subject = str((preview_res or {}).get("subject") or "")
        preheader = str((preview_res or {}).get("preheader") or "")

        admin_url = resolve_admin_email_builder_url(clean_id, org_id, api_base) if is_admin else None
        card_block = build_email_preview_card_block(
            template_id=clean_id,
            name=tmpl_name,
            subject=subject,
            preheader=preheader or None,
            version=saved_version,
            has_draft=has_draft,
            is_draft=previewing_draft,
            is_admin=is_admin,
            admin_edit_url=admin_url,
            block_count=block_count,
        )
        summary = {
            "status": "preview_ready",
            "template_id": clean_id,
            "name": tmpl_name,
            "subject": subject,
            "preheader": preheader,
            "version": saved_version,
            "has_draft": has_draft,
            "previewing_draft": previewing_draft,
            "is_admin": is_admin,
            "preview_uri": f"app://template-preview/email/{clean_id}",
            "admin_edit_url": admin_url,
            "next_step_guidance": (
                "Include the fenced ```valstorm-email-preview``` block VERBATIM so the user gets the clickable visual preview card that opens in a new tab. "
                + (
                    f"Right underneath the card, include the direct Admin Editor link ({admin_url}) and ask if they want any changes."
                    if is_admin and admin_url
                    else f"Do NOT include any Admin link. Tell the user: {_NON_ADMIN_NOTICE}"
                )
            ),
        }
        return f"{json.dumps(summary, indent=2)}\n\n{card_block}"

    return [
        email_template_check_access,
        email_template_inspect_context,
        email_template_preview,
        email_template_create_or_stage_draft,
        email_template_manage_draft,
    ]


def register_email_template_tools(
    registry: ToolRegistry,
    client: Optional[ValstormApiClient] = None,
) -> ToolRegistry:
    """Registers the Email Template Builder tools into a ToolRegistry."""
    for t in create_email_template_tools(client=client):
        registry.register(t)
    return registry
