"""Safety and contract validation for explicit legacy SVG/HTML inputs."""
from __future__ import annotations
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any
from harnessedit.primitives.sketch.normalize import normalize_svg

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_DRAWABLE_TAGS = {"rect", "circle", "ellipse", "line", "polygon", "polyline", "path", "text"}
_ALLOWED_SVG_TAGS = _DRAWABLE_TAGS | {"svg", "g", "tspan"}
_FORBIDDEN_HTML_TAGS = {"script", "iframe", "object", "embed", "link", "base"}

def validate_code(
    sketch_type: str,
    code: str,
    spec: dict[str, Any],
    *,
    max_elements: int,
    max_text_nodes: int,
    max_bytes: int,
) -> tuple[str, dict[str, Any]]:
    if len(code.encode("utf-8")) > max_bytes:
        raise ValueError("code sketch exceeds max_code_bytes")
    if sketch_type == "svg":
        root = ET.fromstring(extract_svg(code))
        canvas = spec["canvas"]
        for name in ("width", "height"):
            if name not in root.attrib:
                root.set(name, str(canvas[name]))
        if "viewBox" not in root.attrib:
            root.set("viewBox", f"0 0 {canvas['width']} {canvas['height']}")
        svg = sanitize_svg(ET.tostring(root, encoding="unicode"))
        checks = validate_svg(
            svg,
            spec,
            max_elements=max_elements,
            max_text_nodes=max_text_nodes,
            max_bytes=max_bytes,
        )
        return svg, checks
    if sketch_type == "html_css":
        html = sanitize_html(code)
        return html, validate_html(html, spec, max_bytes=max_bytes)
    raise ValueError(f"unsupported sketch_type: {sketch_type}")


def extract_svg(text: str) -> str:
    match = re.search(r"<svg\b[\s\S]*?</svg\s*>", text, flags=re.IGNORECASE)
    if not match:
        raise ValueError("code-sketch response does not contain one complete svg element")
    if re.search(r"<svg\b", text[match.end() :], flags=re.IGNORECASE):
        raise ValueError("code-sketch response contains multiple svg roots")
    return match.group(0)


def sanitize_svg(svg: str) -> str:
    lowered = svg.casefold()
    if "<!doctype" in lowered or "<!entity" in lowered or "url(" in lowered:
        raise ValueError("SVG external resources, DOCTYPE, and entities are forbidden")
    root = ET.fromstring(svg)
    if _tag(root.tag) != "svg":
        raise ValueError("SVG root must be svg")
    for element in root.iter():
        tag = _tag(element.tag)
        if tag not in _ALLOWED_SVG_TAGS:
            raise ValueError(f"unsupported or unsafe SVG element: {tag}")
        for name, value in element.attrib.items():
            attr = _tag(name)
            lowered_value = str(value).strip().casefold()
            if attr.startswith("on"):
                raise ValueError(f"SVG event attribute is forbidden: {attr}")
            if attr in {"href", "src"} and lowered_value:
                raise ValueError(f"SVG resource attribute is forbidden: {attr}")
            if "javascript:" in lowered_value or "@import" in lowered_value:
                raise ValueError(f"unsafe SVG attribute value: {attr}")
    normalize_svg(root)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    return ET.tostring(root, encoding="unicode")


def validate_svg(
    svg: str,
    spec: dict[str, Any],
    *,
    max_elements: int,
    max_text_nodes: int,
    max_bytes: int,
) -> dict[str, Any]:
    svg_bytes = len(svg.encode("utf-8"))
    if svg_bytes > max_bytes:
        raise ValueError("SVG exceeds max_code_bytes")
    root = ET.fromstring(svg)
    elements = list(root.iter())
    if len(elements) > max_elements:
        raise ValueError("SVG element budget exceeded")
    texts = [item for item in elements if _tag(item.tag) == "text"]
    if len(texts) > max_text_nodes:
        raise ValueError("SVG text-node budget exceeded")
    width, height = _expected_canvas(root, spec)
    drawable = [item for item in elements if _tag(item.tag) in _DRAWABLE_TAGS]
    if not drawable:
        raise ValueError("SVG code sketch has no drawable content")
    visible_text = "\n".join("".join(item.itertext()) for item in texts)
    _validate_exact_text(visible_text, spec)
    return {
        "code_bytes": svg_bytes,
        "element_count": len(elements),
        "drawable_count": len(drawable),
        "text_node_count": len(texts),
        "canvas": [width, height],
        "exact_text_values": list(spec.get("required_text_values", [])),
    }


class _HTMLSafetyParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.visible_text: list[str] = []
        self._hidden: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        name = tag.casefold()
        if name in _FORBIDDEN_HTML_TAGS:
            raise ValueError(f"unsafe HTML element: {name}")
        for key, value in attrs:
            attr = key.casefold()
            content = str(value or "").casefold()
            if attr.startswith("on") or attr in {"src", "href", "srcset"}:
                raise ValueError(f"unsafe HTML attribute: {attr}")
            if "url(" in content or "javascript:" in content or "@import" in content:
                raise ValueError(f"unsafe HTML attribute value: {attr}")
        if name in {"head", "style", "title", "template"}:
            self._hidden.append(name)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._hidden:
            del self._hidden[self._hidden.index(tag) :]

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.visible_text.append(data)


def sanitize_html(code: str) -> str:
    lowered = code.casefold()
    if "<!entity" in lowered or "@import" in lowered or "url(" in lowered:
        raise ValueError("HTML external resources and entities are forbidden")
    parser = _HTMLSafetyParser()
    parser.feed(code)
    parser.close()
    if "<html" not in lowered or "</html>" not in lowered:
        raise ValueError("html_css sketch must be a complete HTML document")
    return code.strip()


def validate_html(
    html: str, spec: dict[str, Any], *, max_bytes: int
) -> dict[str, Any]:
    code_bytes = len(html.encode("utf-8"))
    if code_bytes > max_bytes:
        raise ValueError("HTML exceeds max_code_bytes")
    parser = _HTMLSafetyParser()
    parser.feed(html)
    parser.close()
    _validate_exact_text(" ".join(parser.visible_text), spec)
    return {
        "code_bytes": code_bytes,
        "canvas": [spec["canvas"]["width"], spec["canvas"]["height"]],
        "exact_text_values": list(spec.get("required_text_values", [])),
    }


def _expected_canvas(root: ET.Element, spec: dict[str, Any]) -> tuple[int, int]:
    canvas = dict(spec.get("canvas", {}))
    expected_w, expected_h = int(canvas.get("width", 0)), int(canvas.get("height", 0))
    width, height = _dimension(root.get("width")), _dimension(root.get("height"))
    viewbox = _numbers(root.get("viewBox") or root.get("viewbox") or "")
    if width != expected_w or height != expected_h:
        raise ValueError(
            f"SVG canvas {width}x{height} must match edit base {expected_w}x{expected_h}"
        )
    if viewbox != [0.0, 0.0, float(expected_w), float(expected_h)]:
        raise ValueError("SVG viewBox must exactly match the edit-base coordinate system")
    return width, height


def _validate_exact_text(visible_text: str, spec: dict[str, Any]) -> None:
    compact = " ".join(visible_text.split())
    required = [
        " ".join(str(value).split())
        for value in spec.get("required_text_values", [])
        if str(value).strip()
    ]
    missing = [
        value for value in required if value not in compact
    ]
    if missing:
        raise ValueError(f"code sketch is missing required exact text: {missing}")
    # A replacement may extend the original string (AAAI -> AAAI 2027).
    # Exclude complete requested strings before looking for stale old labels.
    remaining = compact
    for value in sorted(required, key=len, reverse=True):
        remaining = remaining.replace(value, " ")
    retained = [
        value
        for value in (
            " ".join(str(item).split())
            for item in spec.get("removed_text_values", [])
        )
        if value and value in remaining
    ]
    if retained:
        raise ValueError(f"code sketch retained replaced/removed text: {retained}")


def _tag(value: str) -> str:
    return value.rsplit("}", 1)[-1].casefold()


def _numbers(value: str) -> list[float]:
    return [float(item) for item in _NUMBER.findall(str(value))]


def _dimension(value: str | None) -> int:
    numbers = _numbers(value or "")
    return int(numbers[0]) if numbers and numbers[0] > 0 else 0


