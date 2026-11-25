"""Render a validated SVG or HTML/CSS structure sketch to PNG."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


_BROWSER_BINARIES = (
    "chrome-headless-shell",
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
)
_RENDER_TIMEOUT_SECONDS = 25
_UNIFORM_FRACTION = 0.985
class RenderEnvironmentError(RuntimeError):
    """Rendering needs a local resource; rewriting the sketch cannot provide it."""



def render_sketch(
    sketch_type: str,
    code: str,
    output_path: Path,
    width: int,
    height: int,
    records: list[dict[str, Any]] | None = None,
    *, lightweight: bool = False,
) -> str:
    """Render the same bounded code-sketch contract used by StructurePE."""
    del records
    if sketch_type == "svg":
        if "<svg" not in code.casefold():
            raise ValueError("SVG guide must contain an <svg> element")
        if lightweight:
            _render_svg_pillow(code, output_path, width, height)
            return "pillow_layout"
        document = _wrap_html(code, width, height)
        if _browser_screenshot(document, output_path, width, height) and _has_content(
            output_path
        ):
            return "browser_svg"
        _render_svg_pillow(code, output_path, width, height)
        return "pillow_svg"
    if sketch_type == "html_css":
        if _browser_screenshot(code, output_path, width, height) and _has_content(
            output_path
        ):
            return "browser_html_css"
        _render_html_pillow(code, output_path, width, height)
        return "pillow_html_css"
    raise ValueError(f"unsupported structure sketch_type: {sketch_type}")


def renderer_capabilities() -> dict[str, Any]:
    return {"browser": bool(_browser_executable()),
            "svg": "rect/circle/ellipse/line/polygon/polyline/text/tspan/g; straight paths; translate/uniform scale",
            "html_css": "inline styles and absolute pixel positioning; use SVG for counts/relations/paths"}


def _browser_executable() -> str | None:
    if os.environ.get("EDITROUTER_BROWSER_RENDERING", "1").strip().casefold() in {
        "0",
        "false",
        "no",
    }:
        return None
    for name in _BROWSER_BINARIES:
        path = shutil.which(name)
        if path:
            return path
    return None


def _browser_screenshot(
    document: str, output_path: Path, width: int, height: int
) -> bool:
    browser = _browser_executable()
    if not browser:
        return False
    output_path.unlink(missing_ok=True)
    source_path = output_path.with_suffix(".render.html")
    try:
        source_path.write_text(document, encoding="utf-8")
        completed = subprocess.run(
            [
                browser,
                "--headless=new",
                "--hide-scrollbars",
                "--no-sandbox",
                "--virtual-time-budget=1000",
                f"--window-size={width},{height}",
                f"--screenshot={output_path}",
                source_path.resolve().as_uri(),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_RENDER_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        source_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        return False
    return output_path.is_file()


def _wrap_html(code: str, width: int, height: int) -> str:
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<style>html,body{margin:0;padding:0;overflow:hidden;}*{box-sizing:border-box;}</style>"
        f'</head><body><div style="width:{width}px;height:{height}px;overflow:hidden;">'
        f"{code}</div></body></html>"
    )


def _has_content(path: Path) -> bool:
    try:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
    except OSError:
        return False
    total = image.width * image.height
    colors = image.getcolors(maxcolors=total) or []
    return not colors or max(count for count, _ in colors) < _UNIFORM_FRACTION * total


def _render_svg_pillow(svg: str, output_path: Path, width: int, height: int) -> None:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    root = ET.fromstring(svg)
    if any(node.get("transform") or _tag(node.tag) == "path" for node in root.iter()):
        raise ValueError(
            "Pillow SVG renderer cannot preserve paths/transforms; configure a browser renderer"
        )
    for node in root.iter():
        if _tag(node.tag) == "text":
            _font(int(_number(node.get("font-size"), 12.0)), "".join(node.itertext()))
    for node in _inherit_paint(root):
        tag = _tag(node.tag)
        style = _svg_style(node)
        if tag == "rect":
            x, y = _number(node.get("x")), _number(node.get("y"))
            w, h = _number(node.get("width")), _number(node.get("height"))
            draw.rectangle(
                [x, y, x + w, y + h],
                fill=style["fill"],
                outline=style["stroke"],
                width=style["stroke_width"],
            )
        elif tag == "circle":
            cx, cy, radius = (
                _number(node.get("cx")),
                _number(node.get("cy")),
                _number(node.get("r")),
            )
            draw.ellipse(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                fill=style["fill"],
                outline=style["stroke"],
                width=style["stroke_width"],
            )
        elif tag == "ellipse":
            cx, cy = _number(node.get("cx")), _number(node.get("cy"))
            rx, ry = _number(node.get("rx")), _number(node.get("ry"))
            draw.ellipse(
                [cx - rx, cy - ry, cx + rx, cy + ry],
                fill=style["fill"],
                outline=style["stroke"],
                width=style["stroke_width"],
            )
        elif tag == "line":
            coordinates = [
                _number(node.get("x1")),
                _number(node.get("y1")),
                _number(node.get("x2")),
                _number(node.get("y2")),
            ]
            stroke = style["stroke"] or "black"
            draw.line(coordinates, fill=stroke, width=style["stroke_width"])
        elif tag in {"polygon", "polyline"}:
            points = _points(str(node.get("points") or ""))
            if len(points) >= 2 and tag == "polygon":
                draw.polygon(points, fill=style["fill"], outline=style["stroke"])
            elif len(points) >= 2:
                if len(points) >= 3 and style["fill"] is not None:
                    draw.polygon(points, fill=style["fill"])
                draw.line(
                    points,
                    fill=style["stroke"] or "black",
                    width=style["stroke_width"],
                )
        elif tag == "text":
            _draw_text(draw, node, style)
    image.save(output_path, format="PNG")


_HTML_DRAWABLE = {
    "div",
    "span",
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "footer",
    "section",
    "article",
    "main",
    "label",
    "li",
}


def _render_html_pillow(
    code: str, output_path: Path, width: int, height: int
) -> None:
    if re.search(r"<style\b", code, re.IGNORECASE):
        raise ValueError(
            "HTML Pillow renderer needs inline style attributes; use SVG or inline pixel layout"
        )
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for node in _HTMLNodes.parse(code):
        style = node["style"]
        if (
            style.get("display") in {"flex", "inline-flex", "grid", "inline-grid"}
            or style.get("transform", "none") != "none"
            or any(
                "%" in value or "calc(" in value
                for key, value in style.items()
                if key in {"left", "top", "width", "height", "font-size"}
            )
        ):
            raise ValueError(
                "HTML Pillow renderer needs simple pixel positions; use SVG or absolute pixel blocks"
            )
        x, y = node["x"], node["y"]
        w = _number(style.get("width"), 0.0)
        h = _number(style.get("height"), 0.0)
        fill = _paint(style.get("background") or style.get("background-color"))
        stroke = _border_color(style.get("border"))
        if w > 0 and h > 0 and (fill or stroke):
            draw.rectangle([x, y, x + w, y + h], fill=fill, outline=stroke)
        text = " ".join(str(node.get("text") or "").split())
        if not text:
            continue
        color = _paint(style.get("color")) or "black"
        font = _font(
            int(_number(style.get("font-size"), _default_font_size(node["tag"]))),
            text,
        )
        box = draw.textbbox((0, 0), text, font=font)
        text_width, text_height = box[2] - box[0], box[3] - box[1]
        text_x = x + _number(
            style.get("padding-left"), _number(style.get("padding"), 0.0)
        )
        align = str(style.get("text-align") or "").strip().casefold()
        if align in {"center", "middle"} and w > 0:
            text_x = x + max(0.0, (w - text_width) / 2.0)
        elif align == "right" and w > 0:
            text_x = x + max(0.0, w - text_width)
        line_height = _number(style.get("line-height"), 0.0)
        text_y = (
            y + max(0.0, (line_height - text_height) / 2.0)
            if line_height > 0
            else y + max(0.0, (h - text_height) / 2.0)
            if h > 0
            else y
        )
        draw.text((text_x, text_y), text, fill=color, font=font)
    image.save(output_path, format="PNG")


class _HTMLNodes(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[dict[str, Any]] = []
        self._stack: list[dict[str, Any]] = []

    @classmethod
    def parse(cls, code: str) -> list[dict[str, Any]]:
        parser = cls()
        parser.feed(code)
        parser.close()
        return [item for item in parser.out if item["tag"] in _HTML_DRAWABLE]

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attributes = {key.casefold(): str(value or "") for key, value in attrs}
        parent = self._stack[-1] if self._stack else None
        style = {
            key: value
            for key, value in (parent["style"].items() if parent else [])
            if key in {"font-size", "color", "text-align", "line-height"}
        }
        style.update(_style_dict(attributes.get("style", "")))
        position = style.get("position", "static").casefold()
        origin = parent
        if position == "absolute":
            origin = next(
                (
                    item
                    for item in reversed(self._stack)
                    if item["style"].get("position", "static") != "static"
                ),
                None,
            )
        elif position == "fixed":
            origin = None
        node = {
            "tag": tag.casefold(),
            "attrs": attributes,
            "style": style,
            "x": (origin["x"] if origin else 0.0)
            + _number(style.get("left") or attributes.get("x")),
            "y": (origin["y"] if origin else 0.0)
            + _number(style.get("top") or attributes.get("y")),
            "text": "",
        }
        self.out.append(node)
        if tag.casefold() not in {
            "area", "base", "br", "col", "embed", "hr", "img", "input",
            "link", "meta", "param", "source", "track", "wbr",
        }:
            self._stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        name = tag.casefold()
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index]["tag"] == name:
                del self._stack[index:]
                break

    def handle_data(self, data: str) -> None:
        if self._stack:
            self._stack[-1]["text"] = str(self._stack[-1].get("text") or "") + data


def _style_dict(style: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for chunk in style.split(";"):
        if ":" in chunk:
            key, value = chunk.split(":", 1)
            values[key.strip().casefold()] = value.strip()
    return values


def _border_color(value: str | None) -> str | None:
    if not value:
        return None
    for part in reversed(str(value).split()):
        if part.casefold() not in {"solid", "dashed", "dotted", "none"} and not re.match(
            r"^\d", part
        ):
            color = _paint(part)
            if color:
                return color
    return None


def _default_font_size(tag: str) -> float:
    return {"h1": 32.0, "h2": 24.0, "h3": 20.0}.get(tag, 16.0)


def _inherit_paint(root: ET.Element, inherited: dict[str, str] | None = None):
    values = dict(inherited or {})
    values.update(
        {
            key: value
            for key, value in root.attrib.items()
            if key in {"fill", "stroke", "stroke-width", "font-size", "text-anchor"}
        }
    )
    for chunk in str(root.get("style") or "").split(";"):
        if ":" in chunk:
            key, value = chunk.split(":", 1)
            if key.strip() in {
                "fill",
                "stroke",
                "stroke-width",
                "font-size",
                "text-anchor",
            }:
                values[key.strip()] = value.strip()
    node = ET.Element(root.tag, {**values, **root.attrib})
    node.text = root.text
    node.extend(list(root))
    yield node
    for child in root:
        yield from _inherit_paint(child, values)


def _draw_text(
    draw: ImageDraw.ImageDraw,
    node: ET.Element,
    style: dict[str, Any],
) -> None:
    x, y = _number(node.get("x")), _number(node.get("y"))
    text = "".join(node.itertext())
    font = _font(int(_number(node.get("font-size"), 12.0)), text)
    if any(_tag(child.tag) == "tspan" for child in node):
        if node.text and node.text.strip():
            draw.text(
                (x, y), node.text, fill=style["fill"] or "black", font=font, anchor="ls"
            )
        for child in node:
            x = _number(child.get("x"), x) + _number(child.get("dx"))
            y = _number(child.get("y"), y) + _number(child.get("dy"))
            child_text = "".join(child.itertext())
            draw.text(
                (x, y),
                child_text,
                fill=style["fill"] or "black",
                font=font,
                anchor="ls",
            )
            x += draw.textlength(child_text, font=font)
        return
    anchor = str(node.get("text-anchor") or "").strip()
    box = draw.textbbox((0, 0), text, font=font)
    if anchor in {"middle", "center"}:
        x -= (box[2] - box[0]) / 2.0
    elif anchor == "end":
        x -= box[2] - box[0]
    draw.text(
        (x, y),
        text,
        fill=style["fill"] or style["stroke"] or "black",
        font=font,
        anchor="ls",
    )


def _svg_style(node: ET.Element) -> dict[str, Any]:
    values: dict[str, str] = {}
    for chunk in str(node.get("style") or "").split(";"):
        if ":" in chunk:
            key, value = chunk.split(":", 1)
            values[key.strip()] = value.strip()
    for key in ("fill", "stroke", "stroke-width"):
        if node.get(key) is not None:
            values[key] = str(node.get(key))
    return {
        "fill": _paint(values.get("fill")),
        "stroke": _paint(values.get("stroke")),
        "stroke_width": max(1, int(_number(values.get("stroke-width"), 1.0))),
    }


def _paint(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if not text or text.casefold() in {"none", "transparent"}:
        return None
    return text


def _font(size: int, text: str = "") -> ImageFont.ImageFont:
    for name in (
        os.environ.get("EDITROUTER_SVG_FONT", ""),
        "NotoSansCJK-Regular.ttc",
        "NotoSansSC-Regular.ttf",
        "DejaVuSans.ttf",
        "Arial.ttf",
        "Helvetica.ttf",
    ):
        if not name:
            continue
        try:
            font = ImageFont.truetype(name, max(1, int(size)))
            missing = bytes(font.getmask("\U0010ffff"))
            if any(
                ord(char) > 127 and bytes(font.getmask(char)) == missing
                for char in text
                if not char.isspace()
            ):
                continue
            return font
        except OSError:
            continue
    if any(ord(char) > 127 for char in text):
        raise RenderEnvironmentError(
            "SVG font lacks requested glyphs; configure EDITROUTER_SVG_FONT"
        )
    return ImageFont.load_default()


def _number(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else default


def _points(value: str) -> list[tuple[float, float]]:
    numbers = [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?", value)]
    return [
        (numbers[index], numbers[index + 1])
        for index in range(0, len(numbers) - 1, 2)
    ]


def _tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].casefold()
