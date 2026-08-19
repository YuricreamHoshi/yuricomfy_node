"""Artist mixer node logic.

The formatter is kept independent from ComfyUI imports so it can be tested
without installing the ComfyUI runtime.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any


DEFAULT_ITEM = {
    "enable": True,
    "weight": 1.0,
    "artist_name": "",
    "layer_router": [0, 63],
    "time_router": [0.0, 1.0],
}


def _number(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _range_values(value: Any, defaults: tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, dict):
        raw_left = value.get("left", value.get("start", defaults[0]))
        raw_right = value.get("right", value.get("end", defaults[1]))
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        raw_left, raw_right = value[0], value[1]
    else:
        raw_left, raw_right = defaults
    return _number(raw_left, defaults[0]), _number(raw_right, defaults[1])


def _normalise_layer(value: Any) -> tuple[int, int]:
    left, right = _range_values(value, (0, 63))
    left = max(0, min(63, int(round(left))))
    right = max(0, min(63, int(round(right))))
    return (left, right) if left <= right else (right, left)


def _normalise_time(value: Any) -> tuple[float, float]:
    left, right = _range_values(value, (0.0, 1.0))
    left = max(0.0, min(1.0, round(left, 2)))
    right = max(0.0, min(1.0, round(right, 2)))
    return (left, right) if left <= right else (right, left)


def _artist_name(value: Any) -> str:
    return re.sub(r"[\r\n]+", " ", str(value or "")).strip()


def _enabled(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def _format_weight(value: Any) -> str:
    number = _number(value, 1.0)
    return format(number, ".15g")


def format_artist_router_text(router_items: Any) -> str:
    """Format a JSON-decoded artist router list as the node's output text."""
    if not isinstance(router_items, list):
        return ""

    lines = []
    for item in router_items:
        if not isinstance(item, dict):
            continue

        if not _enabled(item.get("enable", True)):
            continue

        artist = _artist_name(item.get("artist_name", ""))
        if not artist:
            continue

        weight = _format_weight(item.get("weight", 1.0))
        layer_left, layer_right = _normalise_layer(item.get("layer_router"))
        time_left, time_right = _normalise_time(item.get("time_router"))
        lines.append(
            f"{weight}::@{artist}@{layer_left}-{layer_right}%"
            f"{time_left:.2f}-{time_right:.2f}::"
        )

    return "\n".join(lines)


def format_artist_router_json(router_items_json: Any) -> str:
    """Parse the hidden widget value and format it for execution."""
    if isinstance(router_items_json, list):
        return format_artist_router_text(router_items_json)
    try:
        decoded = json.loads(str(router_items_json or ""))
    except (TypeError, ValueError, json.JSONDecodeError):
        return ""
    return format_artist_router_text(decoded)


class ArtistMixerWithDrag:
    """Build artist router prompt text from a dynamic frontend editor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "router_items": (
                    "STRING",
                    {
                        "default": json.dumps([DEFAULT_ITEM], separators=(",", ":")),
                        "multiline": False,
                        "tooltip": "Internal serialized artist mixer state",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("output",)
    FUNCTION = "mix"
    CATEGORY = "yuri"
    DESCRIPTION = "Mix artist names with draggable layer and time ranges."

    def mix(self, router_items: Any):
        return (format_artist_router_json(router_items),)
