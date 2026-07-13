"""Shared data and prompt helpers for the SVG logo task."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def message_content(row: dict[str, Any], role: str) -> str:
    for message in row["messages"]:
        if message.get("role") == role:
            return message.get("content", "")
    return ""


def render_prompt(row: dict[str, Any]) -> str:
    """Render system+user messages into a stable Gemma-style prompt."""

    system = message_content(row, "system").strip()
    user = message_content(row, "user").strip()
    instruction = (
        "Follow the system rules and output exactly one complete SVG document. "
        "Keep the SVG compact, use a few clear vector shapes, and always finish "
        "with the literal closing tag </svg>. Do not add prose, markdown, or code fences."
    )
    return (
        "<start_of_turn>user\n"
        f"{system}\n\n"
        f"{instruction}\n\n"
        f"Logo prompt:\n{user}"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def target_svg(row: dict[str, Any]) -> str:
    return message_content(row, "assistant").strip()


def prompt_text(row: dict[str, Any]) -> str:
    return message_content(row, "user").strip()
