"""Lossless normalization of common SVG geometry for the portable renderer."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

_NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(rf"[A-Za-z]|{_NUMBER}")


def normalize_svg(root: ET.Element) -> None:
    """Flatten translations/uniform scales and polygonal paths without guessing curves."""
    def walk(node: ET.Element, inherited: tuple[float, float, float], font_size: float = 12, stroke_width: float = 1) -> None:
        scale, tx, ty = inherited
        transform = node.attrib.pop("transform", "")
        local_s, local_x, local_y = _transform(transform)
        scale, tx, ty = scale * local_s, tx + scale * local_x, ty + scale * local_y
        tag = node.tag.rsplit("}", 1)[-1]
        styles = dict(part.strip().split(":", 1) for part in node.get("style", "").split(";") if ":" in part)
        font_size = _scalar(styles.get("font-size", node.get("font-size", str(font_size))))
        stroke_width = _scalar(styles.get("stroke-width", node.get("stroke-width", str(stroke_width))))
        if tag == "path":
            points, closed = _path(node.attrib.pop("d", ""))
            node.tag = node.tag.replace("path", "polygon" if closed else "polyline")
            node.set("points", " ".join(f"{x:g},{y:g}" for x, y in points))
            tag = "polygon" if closed else "polyline"
        if scale != 1 or tx or ty:
            for key, offset in (("x", tx), ("cx", tx), ("x1", tx), ("x2", tx),
                                ("y", ty), ("cy", ty), ("y1", ty), ("y2", ty)):
                if key in node.attrib or (key in {"x", "y"} and tag in {"rect", "text"}) or (key in {"cx", "cy"} and tag in {"circle", "ellipse"}) or (key in {"x1", "x2", "y1", "y2"} and tag == "line"):
                    node.set(key, f"{_scalar(node.get(key, '0')) * scale + offset:g}")
            for key in ("width", "height", "r", "rx", "ry", "dx", "dy"):
                if key in node.attrib and tag != "svg":
                    node.set(key, f"{_scalar(node.get(key, '0')) * scale:g}")
            if tag in {"polyline", "polygon"}:
                values = re.findall(_NUMBER, node.get("points", ""))
                if len(values) % 2:
                    raise ValueError("SVG points require coordinate pairs")
                node.set("points", " ".join(
                    f"{float(values[i]) * scale + tx:g},{float(values[i + 1]) * scale + ty:g}"
                    for i in range(0, len(values), 2)))
        if scale != 1:
            node.set("font-size", f"{font_size * scale:g}")
            node.set("stroke-width", f"{stroke_width * scale:g}")
            for key in ("font-size", "stroke-width"):
                styles.pop(key, None)
            if "style" in node.attrib:
                node.set("style", ";".join(f"{key}:{value}" for key, value in styles.items()))
        for child in node:
            walk(child, (scale, tx, ty), font_size, stroke_width)
    walk(root, (1.0, 0.0, 0.0))


def _scalar(value: str) -> float:
    if not re.fullmatch(rf"\s*({_NUMBER})(?:px)?\s*", value):
        raise ValueError(f"SVG geometry requires a pixel coordinate: {value!r}")
    result = float(re.search(_NUMBER, value).group())
    if not math.isfinite(result):
        raise ValueError("SVG geometry must be finite")
    return result


def _transform(value: str) -> tuple[float, float, float]:
    scale, tx, ty = 1.0, 0.0, 0.0
    pattern = re.compile(r"(translate|scale)\s*\(([^)]*)\)")
    if pattern.sub("", value).strip(" ,\t\n"):
        raise ValueError("Use translate/uniform positive scale, or emit absolute coordinates for other SVG transforms")
    for match in pattern.finditer(value):
        if re.sub(_NUMBER, "", match[2]).strip(" ,\t\n"):
            raise ValueError("Invalid SVG transform coordinates")
        nums = [float(v) for v in re.findall(_NUMBER, match[2])]
        if not 1 <= len(nums) <= 2 or not all(math.isfinite(n) for n in nums):
            raise ValueError("Invalid SVG transform coordinates")
        if match[1] == "translate":
            tx += scale * nums[0]
            ty += scale * (nums[1] if len(nums) == 2 else 0)
        else:
            if nums[0] <= 0 or (len(nums) == 2 and nums[0] != nums[1]):
                raise ValueError("Emit absolute coordinates for nonuniform/reflected SVG scaling")
            scale *= nums[0]
    return scale, tx, ty


def _path(value: str) -> tuple[list[tuple[float, float]], bool]:
    tokens = _TOKEN.findall(value)
    if not tokens or tokens[0] not in {"M", "m"} or _TOKEN.sub("", value).strip(" ,\t\n"):
        raise ValueError("Invalid SVG path syntax")
    points: list[tuple[float, float]] = []
    x = y = 0.0
    command, index, closed = "", 0, False
    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
            if command in "Zz":
                if index != len(tokens):
                    raise ValueError("Use separate SVG shapes for multiple path subpaths")
                closed = True
                break
        if command not in {"M", "m", "L", "l", "H", "h", "V", "v"}:
            raise ValueError("Portable SVG paths support M/L/H/V/Z; use polygon/polyline for the guide contour")
        count = 2 if command in "MmLl" else 1
        values = tokens[index:index + count]
        if len(values) != count or any(v.isalpha() for v in values):
            raise ValueError("Incomplete SVG path coordinates")
        nums = [float(v) for v in values]
        if not all(math.isfinite(n) for n in nums):
            raise ValueError("SVG path coordinates must be finite")
        if command in "Mm" and points:
            raise ValueError("Use separate SVG shapes for multiple path subpaths")
        if command in "MmLlHh":
            x = nums[0] + (x if command.islower() else 0)
        if command in "MmLlVv":
            y = nums[-1] + (y if command.islower() else 0)
        points.append((x, y))
        index += count
        if command in "Mm":
            command = "l" if command == "m" else "L"
    if len(points) < 2:
        raise ValueError("SVG path requires at least two points")
    return points, closed
