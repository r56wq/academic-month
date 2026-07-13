"""Create short, closed SVG targets from the original Sonnet SVGs.

The first training run learned SVG openings but often failed to close the
document.  This script creates a second-stage SFT set with compact SVGs derived
from the original targets: preserve a few safe visible shapes, drop oversized
background hacks, and always emit a closed 256x256 SVG.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


SHAPE_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "line"}
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", re.I)
SAFE_ATTRS = {
    "d",
    "points",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
    "fill",
    "stroke",
    "stroke-width",
    "stroke-linecap",
    "stroke-linejoin",
    "opacity",
    "transform",
}
HEX_LIKE_RE = re.compile(r"#[0-9A-Za-z]+\b")
VALID_HEX_RE = re.compile(r"^#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?$")


def strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def assistant_svg(row: dict[str, Any]) -> str:
    for message in row["messages"]:
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


def too_large_background(elem: ET.Element) -> bool:
    tag = strip_ns(elem.tag)
    if tag != "rect":
        return False
    nums = []
    for key in ("x", "y", "width", "height"):
        nums.extend(float(x) for x in NUMBER_RE.findall(elem.attrib.get(key, "")))
    return any(abs(value) > 512 for value in nums)


def clean_attrs(elem: ET.Element) -> ET.Element | None:
    new = ET.Element(strip_ns(elem.tag))
    for key, value in elem.attrib.items():
        if key not in SAFE_ATTRS:
            continue
        if key in {"fill", "stroke"}:
            bad_hex = [token for token in HEX_LIKE_RE.findall(value) if not VALID_HEX_RE.match(token)]
            if bad_hex:
                value = "#777777"
        new.set(key, value)
    if strip_ns(elem.tag) in {"path", "polygon"} and not list(new.attrib):
        return None
    return new


def compact_svg(svg: str, max_shapes: int) -> str:
    root = ET.fromstring(svg)
    shapes: list[ET.Element] = []
    for elem in root.iter():
        tag = strip_ns(elem.tag)
        if tag not in SHAPE_TAGS:
            continue
        if too_large_background(elem):
            continue
        clean = clean_attrs(elem)
        if clean is not None:
            shapes.append(clean)
        if len(shapes) >= max_shapes:
            break

    if not shapes:
        shapes = [
            ET.Element("circle", {"cx": "128", "cy": "128", "r": "96", "fill": "#E8ECEF"}),
            ET.Element("circle", {"cx": "128", "cy": "128", "r": "64", "fill": "#1F4E79"}),
        ]

    # Ensure there is a stable base shape and a little contrast even when the
    # first extracted shape is tiny.
    has_base = any(strip_ns(s.tag) in {"circle", "rect"} for s in shapes[:3])
    if not has_base:
        shapes.insert(0, ET.Element("circle", {"cx": "128", "cy": "128", "r": "104", "fill": "#F7F1DF"}))

    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">']
    for shape in shapes[:max_shapes]:
        pieces.append(ET.tostring(shape, encoding="unicode", short_empty_elements=True))
    pieces.append("</svg>")
    return "".join(pieces)


def convert_file(src: Path, dst: Path, max_shapes: int) -> None:
    rows = read_jsonl(src)
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        new_row = copy.deepcopy(row)
        try:
            compact = compact_svg(assistant_svg(row), max_shapes=max_shapes)
        except ET.ParseError:
            compact = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="128" cy="128" r="104" fill="#F7F1DF"/><circle cx="128" cy="128" r="64" fill="#1F4E79"/></svg>'
        for message in new_row["messages"]:
            if message.get("role") == "assistant":
                message["content"] = compact
        out_rows.append(new_row)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-in", default="data/train.jsonl")
    parser.add_argument("--valid-in", default="data/valid.jsonl")
    parser.add_argument("--train-out", default="data/train_compact.jsonl")
    parser.add_argument("--valid-out", default="data/valid_compact.jsonl")
    parser.add_argument("--max-shapes", type=int, default=12)
    args = parser.parse_args()

    convert_file(Path(args.train_in), Path(args.train_out), args.max_shapes)
    convert_file(Path(args.valid_in), Path(args.valid_out), args.max_shapes)


if __name__ == "__main__":
    main()
