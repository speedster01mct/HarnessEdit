"""Check explicit counts and simple relations against actual SVG geometry."""
from __future__ import annotations

import re
import math
import xml.etree.ElementTree as ET


def validate_semantics(code: str, sketch_type: str, records: list[dict], requirements: dict, canvas: tuple[int, int] | None = None) -> dict:
    counts, relations = requirements.get("counts", []), requirements.get("relations", [])
    paths = [record for record in records if record.get("kind") == "path"]
    if not counts and not relations and not paths:
        return {"checked_counts": 0, "checked_relations": 0, "limitations": ["No geometric constraints supplied; solver correctness is not established by rendering."]}
    if sketch_type != "svg":
        raise ValueError("Use SVG with data-record markers for verifiable count/relation requirements")
    root = ET.fromstring(code)
    groups = {}
    for element in root.iter():
        identifier = element.get("data-record")
        if identifier:
            groups.setdefault(identifier, []).append(element)
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("structure record ids must be unique")
    checked_counts = 0
    count_limitations = []
    for row in counts:
        if row.get("scope") == "remove":
            count_limitations.append("Removal count requires source/final verification, not a positive instance count in the guide.")
            continue
        named = [record for record in records if record["name"].casefold() == row["target"].casefold()]
        matches = named or [record for record in records if record["id"] == row["goal_id"] or
            (record.get("goal_id") == row["goal_id"] and record.get("kind") == "entity")]
        if not matches:
            raise ValueError("structure count lacks a corresponding record")
        identifiers = {record["id"] for record in matches}
        actual = sum(len(groups.get(identifier, [])) for identifier in identifiers)
        if actual != row["value"]:
            raise ValueError(f"structure count mismatch: required {row['value']}, drawn {actual}")
        if sum(record["count"] for record in matches) != row["value"]:
            raise ValueError("structure record count disagrees with the requested count")
        boxes = [_bounds(element) for identifier in identifiers for element in groups.get(identifier, [])]
        if any(box is None or not all(math.isfinite(v) for v in box) or box[2] <= 0 or box[3] <= 0 for box in boxes):
            raise ValueError("counted instances require finite, nonempty geometry")
        if canvas and any(x + w <= 0 or y + h <= 0 or x >= canvas[0] or y >= canvas[1] for x, y, w, h in boxes):
            raise ValueError(f"counted instances for {row['goal_id']} lie outside canvas {canvas}")
        checked_counts += 1
    checked_relations, limitations = 0, count_limitations
    for row in relations:
        target = _entity(row["target"], records, groups)
        reference = _entity(row["reference"], records, groups)
        relation = re.sub(r"[ _-]+", " ", row["relation"].casefold()).strip()
        if target is None or reference is None:
            raise ValueError("structure relation endpoints lack identifiable SVG geometry")
        tx, ty, tw, th = target
        rx, ry, rw, rh = reference
        tests = {"left of": tx + tw / 2 < rx + rw / 2, "right of": tx + tw / 2 > rx + rw / 2,
                 "above": ty + th / 2 < ry + rh / 2, "below": ty + th / 2 > ry + rh / 2,
                 "inside": tx >= rx and ty >= ry and tx + tw <= rx + rw and ty + th <= ry + rh}
        aliases = {"left": "left of", "right": "right of", "over": "above", "under": "below", "in": "inside"}
        relation = aliases.get(relation, relation)
        if relation not in tests:
            limitations.append("Relation requires visual verification: " + row["relation"])
        elif not tests[relation]:
            raise ValueError("structure geometry violates relation: " + row["relation"])
        else:
            checked_relations += 1
    for record in paths:
        points = record.get("path_points")
        if (not isinstance(points, list) or not 2 <= len(points) <= 128 or any(
                not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                for point in points)):
            raise ValueError("path requires 2–128 finite path_points")
        elements = groups.get(record["id"], [])
        if len(elements) != 1:
            raise ValueError("path record requires one matching SVG line/polyline")
        element = elements[0]
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "polyline":
            actual = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", element.get("points", ""))]
        elif tag == "line":
            actual = [float(element.get(key, "nan")) for key in ("x1", "y1", "x2", "y2")]
        else:
            raise ValueError("path record must reference SVG line/polyline")
        expected = [value for point in points for value in point]
        if len(actual) != len(expected) or any(not math.isfinite(a) or abs(a - b) > .01 for a, b in zip(actual, expected)):
            raise ValueError("drawn path disagrees with solved waypoints/endpoints")
    if paths:
        limitations.append("Path geometry matches supplied solution; obstacle/rule correctness still requires verification.")
    return {"checked_counts": checked_counts, "checked_relations": checked_relations,
            "checked_paths": len(paths), "limitations": limitations}


def _entity(name: str, records: list[dict], groups: dict):
    record = next((item for item in records if name.casefold() in {item["id"].casefold(), item["name"].casefold()}), None)
    bounds = [_bounds(element) for element in groups.get(record["id"], [])] if record else []
    bounds = [item for item in bounds if item is not None]
    if not bounds:
        return None
    x, y = min(item[0] for item in bounds), min(item[1] for item in bounds)
    return x, y, max(a + w for a, _, w, _ in bounds) - x, max(b + h for _, b, _, h in bounds) - y


def _bounds(element):
    tag = element.tag.rsplit("}", 1)[-1]
    try:
        if tag == "rect":
            return tuple(float(element.get(key, "0")) for key in ("x", "y", "width", "height"))
        if tag in {"circle", "ellipse"}:
            x, y = float(element.get("cx", "0")), float(element.get("cy", "0"))
            rx = float(element.get("r", element.get("rx", "0")))
            ry = float(element.get("r", element.get("ry", "0")))
            return x - rx, y - ry, rx * 2, ry * 2
        if tag in {"polygon", "polyline"}:
            coords = [float(value) for value in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?", element.get("points", ""))]
            if len(coords) >= 4 and len(coords) % 2 == 0:
                xs, ys = coords[0::2], coords[1::2]
                return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        if tag == "g":
            boxes = [_bounds(child) for child in element]
            boxes = [item for item in boxes if item]
            if boxes:
                x, y = min(a for a, _, _, _ in boxes), min(b for _, b, _, _ in boxes)
                return x, y, max(a + w for a, _, w, _ in boxes) - x, max(b + h for _, b, _, h in boxes) - y
    except ValueError:
        return None
    return None
