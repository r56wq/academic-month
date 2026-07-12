"""Programmatic reward for prompt-conditioned SVG logo generation.

The reward is intentionally conservative: a model should first emit one safe,
parseable, centered SVG document, then receive smaller bonuses for color,
composition, and prompt keyword coverage.  This keeps the proxy useful for
training selection without making it too easy to win by printing one fixed logo.
"""

from __future__ import annotations

import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from typing import Any


SVG_NS = "http://www.w3.org/2000/svg"
SHAPE_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "line"}
SAFE_TAGS = {
    "svg",
    "defs",
    "g",
    "path",
    "circle",
    "ellipse",
    "rect",
    "polygon",
    "line",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "title",
    "desc",
}
BAD_TAGS = {"script", "image", "foreignObject", "iframe", "object", "embed", "style", "text"}
COLOR_RE = re.compile(
    r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)|hsla?\([^)]*\)|\b(?:white|black|red|green|blue|yellow|orange|purple|pink|brown|gray|grey|navy|teal|gold|cream)\b"
)
HEX_LIKE_RE = re.compile(r"#[0-9A-Za-z]+\b")
VALID_HEX_RE = re.compile(r"^#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?$")
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", re.I)

COLOR_KEYWORDS = {
    "red": ("red", "coral", "crimson", "rose", "maroon"),
    "orange": ("orange", "coral", "amber"),
    "yellow": ("yellow", "gold", "golden", "mustard"),
    "green": ("green", "teal", "mint", "emerald", "leaf"),
    "blue": ("blue", "navy", "cyan"),
    "purple": ("purple", "violet", "lavender"),
    "pink": ("pink", "rose"),
    "brown": ("brown", "walnut", "tan"),
    "white": ("white", "cream", "off-white"),
    "black": ("black",),
    "gray": ("gray", "grey", "silver"),
}

FEATURE_KEYWORDS = {
    "circle": ("circle", "round", "circular", "badge", "ring", "dot", "coin"),
    "rect": ("square", "rounded-square", "rectangle", "badge", "frame"),
    "line": ("line", "ray", "rays", "stroke", "staff", "outline"),
    "polygon": ("triangle", "star", "sparkle", "roof", "ray", "rays"),
    "path": (
        "leaf",
        "swirl",
        "curve",
        "hand",
        "house",
        "brush",
        "ribbon",
        "note",
        "stem",
        "dollop",
        "sun",
    ),
}


@dataclass
class RewardBreakdown:
    total: float
    validity: float
    safety: float
    geometry: float
    palette: float
    prompt: float
    anti_degenerate: float
    notes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": round(self.total, 6),
            "validity": round(self.validity, 6),
            "safety": round(self.safety, 6),
            "geometry": round(self.geometry, 6),
            "palette": round(self.palette, 6),
            "prompt": round(self.prompt, 6),
            "anti_degenerate": round(self.anti_degenerate, 6),
            "notes": self.notes,
        }


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def extract_svg(text: str) -> str:
    """Return the first complete SVG document candidate from a model output."""

    if not text:
        return ""
    match = re.search(r"<svg\b.*?</svg>", text, flags=re.I | re.S)
    return match.group(0).strip() if match else text.strip()


def _safe_parse(svg: str) -> tuple[ET.Element | None, list[str]]:
    notes: list[str] = []
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        return None, [f"xml_parse_error:{exc}"]
    if _strip_ns(root.tag) != "svg":
        notes.append("root_not_svg")
    return root, notes


def _numbers_from_attrs(root: ET.Element) -> list[float]:
    values: list[float] = []
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag not in SHAPE_TAGS:
            continue
        for key, value in elem.attrib.items():
            if key in {"fill", "stroke", "style", "transform", "id", "class", "clip-path"}:
                continue
            values.extend(float(x) for x in NUMBER_RE.findall(value))
    return values


def _shape_counts(root: ET.Element) -> Counter[str]:
    counts: Counter[str] = Counter()
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag in SHAPE_TAGS:
            counts[tag] += 1
    return counts


def _collect_colors(svg: str, root: ET.Element) -> list[str]:
    found = [m.group(0).lower() for m in COLOR_RE.finditer(svg)]
    for elem in root.iter():
        style = elem.attrib.get("style", "")
        found.extend(m.group(0).lower() for m in COLOR_RE.finditer(style))
    return sorted(set(found))


def _viewbox_score(root: ET.Element, notes: list[str]) -> float:
    viewbox = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if not viewbox:
        notes.append("missing_viewbox")
        return 0.25
    vals = [float(x) for x in NUMBER_RE.findall(viewbox)]
    if len(vals) != 4:
        notes.append("malformed_viewbox")
        return 0.25
    target = [0.0, 0.0, 256.0, 256.0]
    max_err = max(abs(a - b) for a, b in zip(vals, target))
    if max_err <= 1e-3:
        return 1.0
    if vals[2] > 0 and vals[3] > 0:
        notes.append("nonstandard_viewbox")
        return 0.55
    notes.append("invalid_viewbox")
    return 0.0


def _validity_score(text: str, svg: str, root: ET.Element | None, notes: list[str]) -> float:
    if root is None:
        return 0.0
    score = 0.0
    score += 0.25 if _strip_ns(root.tag) == "svg" else 0.0
    score += 0.20 if re.search(r"<svg\b", svg, re.I) and re.search(r"</svg>\s*$", svg, re.I) else 0.0
    score += 0.20 * _viewbox_score(root, notes)
    score += 0.15 if ("xmlns" in svg[:250] or root.tag.startswith("{")) else 0.0
    shape_count = sum(_shape_counts(root).values())
    if shape_count >= 3:
        score += 0.20
    elif shape_count > 0:
        score += 0.08
        notes.append("too_few_shapes")
    else:
        notes.append("no_shapes")

    outside = text.replace(svg, "", 1).strip()
    if outside:
        score *= 0.75
        notes.append("extra_text_outside_svg")
    if "```" in text:
        score *= 0.75
        notes.append("markdown_fence")
    return min(score, 1.0)


def _safety_score(svg: str, root: ET.Element | None, notes: list[str]) -> float:
    if root is None:
        return 0.0
    score = 1.0
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag in BAD_TAGS:
            score -= 0.35
            notes.append(f"bad_tag:{tag}")
        elif tag not in SAFE_TAGS:
            score -= 0.10
            notes.append(f"unknown_tag:{tag}")
        for key, value in elem.attrib.items():
            lowered = f"{key}={value}".lower()
            if "javascript:" in lowered or "data:" in lowered or "http://" in lowered or "https://" in lowered:
                score -= 0.25
                notes.append("external_or_active_reference")
            if key in {"fill", "stroke", "stop-color", "color"} or key == "style":
                for token in HEX_LIKE_RE.findall(value):
                    if not VALID_HEX_RE.match(token):
                        score -= 0.12
                        notes.append("invalid_hex_color")
    if len(svg) > 7000:
        score -= 0.15
        notes.append("very_long_svg")
    return max(0.0, min(score, 1.0))


def _geometry_score(root: ET.Element | None, notes: list[str]) -> float:
    if root is None:
        return 0.0
    counts = _shape_counts(root)
    shape_count = sum(counts.values())
    if shape_count == 0:
        return 0.0

    score = 0.0
    if 4 <= shape_count <= 55:
        score += 0.30
    elif 1 <= shape_count <= 80:
        score += 0.16
        notes.append("shape_count_borderline")
    else:
        notes.append("shape_count_extreme")

    diversity = sum(1 for count in counts.values() if count)
    score += 0.18 * min(diversity / 4.0, 1.0)

    numbers = _numbers_from_attrs(root)
    if numbers:
        in_bounds = sum(-32.0 <= value <= 288.0 for value in numbers) / len(numbers)
        score += 0.25 * in_bounds
        if in_bounds < 0.90:
            notes.append("coordinates_out_of_bounds")
        spread = statistics.pstdev(numbers) if len(numbers) > 1 else 0.0
        if 8.0 <= spread <= 150.0:
            score += 0.14
        else:
            notes.append("geometry_low_or_extreme_spread")
        if any(16.0 <= value <= 240.0 for value in numbers):
            score += 0.13
    else:
        notes.append("no_numeric_geometry")
    return max(0.0, min(score, 1.0))


def _palette_score(svg: str, root: ET.Element | None, notes: list[str]) -> float:
    if root is None:
        return 0.0
    colors = _collect_colors(svg, root)
    count = len(colors)
    score = 0.0
    if 2 <= count <= 10:
        score += 0.55
    elif count == 1 or 11 <= count <= 14:
        score += 0.28
        notes.append("palette_borderline")
    else:
        notes.append("palette_missing_or_too_large")

    has_fill = "fill=" in svg or "fill:" in svg
    has_stroke = "stroke=" in svg or "stroke:" in svg
    if has_fill:
        score += 0.20
    if has_stroke:
        score += 0.15
    if "url(#" in svg or "gradient" in svg.lower():
        score += 0.10
    return max(0.0, min(score, 1.0))


def _prompt_score(prompt: str | None, svg: str, root: ET.Element | None, notes: list[str]) -> float:
    if root is None or not prompt:
        return 0.45 if root is not None else 0.0
    prompt_l = prompt.lower()
    svg_l = svg.lower()
    counts = _shape_counts(root)

    requested: list[bool] = []
    for feature, words in FEATURE_KEYWORDS.items():
        if any(word in prompt_l for word in words):
            if feature == "circle":
                requested.append(counts["circle"] > 0 or " r=" in svg_l or "arc" in svg_l)
            elif feature == "rect":
                requested.append(counts["rect"] > 0)
            elif feature == "line":
                requested.append(counts["line"] > 0 or "stroke=" in svg_l)
            elif feature == "polygon":
                requested.append(counts["polygon"] > 0 or " l" in svg_l)
            elif feature == "path":
                requested.append(counts["path"] > 0)

    color_hits: list[bool] = []
    for color, words in COLOR_KEYWORDS.items():
        if any(word in prompt_l for word in words):
            color_hits.append(color in svg_l or any(word in svg_l for word in words))

    parts: list[float] = []
    if requested:
        parts.append(sum(requested) / len(requested))
    if color_hits:
        parts.append(sum(color_hits) / len(color_hits))

    # Cheap lexical grounding: key nouns from the prompt should not be entirely
    # ignored, but the SVG language itself will not contain every noun.
    prompt_words = {
        w
        for w in re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", prompt_l)
        if w
        not in {
            "with",
            "that",
            "from",
            "into",
            "like",
            "logo",
            "mark",
            "shape",
            "filled",
            "overall",
            "centered",
            "giving",
            "small",
            "thin",
            "soft",
            "clean",
        }
    }
    svg_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", svg_l))
    lexical = len(prompt_words & svg_tokens) / max(1, min(len(prompt_words), 12))
    parts.append(min(lexical, 1.0))

    if not parts:
        notes.append("no_prompt_features_detected")
        return 0.45
    return max(0.0, min(sum(parts) / len(parts), 1.0))


def _anti_degenerate_score(svg: str, root: ET.Element | None, notes: list[str]) -> float:
    if root is None:
        return 0.0
    score = 1.0
    length = len(svg)
    if not (180 <= length <= 6500):
        score -= 0.25
        notes.append("length_outside_expected_range")

    lower = svg.lower()
    repeated = max((len(m.group(0)) for m in re.finditer(r"(.)\1{9,}", lower)), default=0)
    if repeated:
        score -= 0.25
        notes.append("repeated_character_run")

    tag_counts = _shape_counts(root)
    if tag_counts and max(tag_counts.values()) / max(1, sum(tag_counts.values())) > 0.85:
        score -= 0.12
        notes.append("single_shape_type_dominates")

    text_chars = [ch for ch in svg if not ch.isspace()]
    if text_chars:
        entropy = 0.0
        total = len(text_chars)
        for count in Counter(text_chars).values():
            p = count / total
            entropy -= p * math.log2(p)
        if entropy < 3.2:
            score -= 0.20
            notes.append("low_character_entropy")
    return max(0.0, min(score, 1.0))


def score_svg(svg_text: str, prompt: str | None = None) -> dict[str, Any]:
    """Score a generated logo SVG on a 0..1 scale and return a breakdown."""

    notes: list[str] = []
    svg = extract_svg(svg_text)
    root, parse_notes = _safe_parse(svg)
    notes.extend(parse_notes)

    validity = _validity_score(svg_text, svg, root, notes)
    safety = _safety_score(svg, root, notes)
    geometry = _geometry_score(root, notes)
    palette = _palette_score(svg, root, notes)
    prompt_score = _prompt_score(prompt, svg, root, notes)
    anti_degenerate = _anti_degenerate_score(svg, root, notes)

    total = (
        0.30 * validity
        + 0.18 * safety
        + 0.20 * geometry
        + 0.14 * palette
        + 0.10 * prompt_score
        + 0.08 * anti_degenerate
    )
    if validity < 0.45 or safety < 0.60:
        total *= 0.45
    breakdown = RewardBreakdown(
        total=max(0.0, min(total, 1.0)),
        validity=validity,
        safety=safety,
        geometry=geometry,
        palette=palette,
        prompt=prompt_score,
        anti_degenerate=anti_degenerate,
        notes=sorted(set(notes)),
    )
    return breakdown.as_dict()


def reward_svg(svg_text: str, prompt: str | None = None) -> float:
    """Compatibility helper returning only the scalar reward."""

    return float(score_svg(svg_text, prompt)["total"])


def score(svg_text: str, prompt: str | None = None) -> float:
    """Short alias used by some simple graders."""

    return reward_svg(svg_text, prompt)
