"""Programmatic reward for prompt-to-SVG logo generation.

The reward is intentionally conservative: it first checks whether the output is
valid, bounded SVG, then adds partial credit for logo-like structure, visual
variety, non-degeneracy, and prompt alignment.  It does not try to judge beauty;
the target model is tiny, so stable valid SVGs with some prompt evidence should
score better than ornate but broken markup.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


SVG_NS = "{http://www.w3.org/2000/svg}"
SVG_TAGS = {
    "svg",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "g",
    "text",
    "defs",
    "style",
    "use",
    "animate",
    "clipPath",
    "mask",
    "filter",
    "feGaussianBlur",
    "feDropShadow",
    "feColorMatrix",
    "feDisplacementMap",
    "feMerge",
    "feMergeNode",
    "feTurbulence",
    "linearGradient",
    "radialGradient",
    "stop",
}
SHAPE_TAGS = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text"}
COLOR_RE = re.compile(
    r"(#[0-9a-fA-F]{3,8}\b|rgba?\([^)]+\)|hsla?\([^)]+\)|\b(?:red|blue|green|black|white|gray|grey|orange|yellow|purple|pink|cyan|magenta|brown|navy|teal|gold|silver)\b)"
)
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{2,}")
DANGEROUS_RE = re.compile(
    r"<\s*(?:script|iframe|object|embed|foreignObject)\b|on[a-z]+\s*=|javascript:|@import",
    re.I,
)


PROMPT_STOPWORDS = {
    "logo",
    "brand",
    "design",
    "style",
    "modern",
    "minimal",
    "minimalist",
    "simple",
    "clean",
    "professional",
    "vector",
    "svg",
    "icon",
    "mark",
    "company",
    "with",
    "and",
    "the",
    "for",
    "that",
    "using",
    "featuring",
    "include",
    "includes",
    "should",
    "create",
    "make",
}


@dataclass
class RewardBreakdown:
    validity: float = 0.0
    safety: float = 0.0
    structure: float = 0.0
    geometry: float = 0.0
    color: float = 0.0
    non_degenerate: float = 0.0
    prompt_alignment: float = 0.0
    brevity: float = 0.0

    @property
    def total(self) -> float:
        value = (
            0.22 * self.validity
            + 0.08 * self.safety
            + 0.14 * self.structure
            + 0.14 * self.geometry
            + 0.12 * self.color
            + 0.14 * self.non_degenerate
            + 0.12 * self.prompt_alignment
            + 0.04 * self.brevity
        )
        return round(max(0.0, min(1.0, value)), 4)


def score_svg(prompt: str, svg: str, return_breakdown: bool = False):
    """Return a reward in [0, 1] for a generated SVG logo.

    Args:
        prompt: Natural-language logo prompt.
        svg: Candidate SVG string.
        return_breakdown: If true, return a dict with sub-scores.
    """

    breakdown = RewardBreakdown()
    text = _strip_code_fence(svg or "").strip()

    if not text:
        return _format_result(breakdown, return_breakdown)

    breakdown.safety = 1.0 if not DANGEROUS_RE.search(text) else 0.0
    if breakdown.safety == 0.0:
        return _format_result(breakdown, return_breakdown)

    root = _parse_svg(text)
    if root is None:
        return _format_result(breakdown, return_breakdown)

    if _local_name(root.tag) != "svg":
        return _format_result(breakdown, return_breakdown)

    elements = list(root.iter())
    tags = [_local_name(el.tag) for el in elements]
    if any(tag not in SVG_TAGS for tag in tags):
        return _format_result(breakdown, return_breakdown)
    if _has_external_reference(elements):
        return _format_result(breakdown, return_breakdown)

    shape_elements = [el for el in elements if _local_name(el.tag) in SHAPE_TAGS]
    numbers = [float(x) for x in NUMBER_RE.findall(text)]
    colors = COLOR_RE.findall(text)

    breakdown.validity = 1.0
    breakdown.structure = _score_structure(root, shape_elements, tags)
    breakdown.geometry = _score_geometry(root, numbers)
    breakdown.color = _score_color(colors)
    breakdown.non_degenerate = _score_non_degenerate(text, shape_elements, numbers, colors)
    breakdown.prompt_alignment = _score_prompt_alignment(prompt or "", text)
    breakdown.brevity = _score_brevity(text)

    return _format_result(breakdown, return_breakdown)


def reward_fn(prompt: str, completion: str) -> float:
    """Compatibility wrapper for simple evaluation scripts."""

    return float(score_svg(prompt, completion))


def batch_reward(prompts: Iterable[str], completions: Iterable[str]) -> list[float]:
    return [reward_fn(prompt, completion) for prompt, completion in zip(prompts, completions)]


def _format_result(breakdown: RewardBreakdown, return_breakdown: bool):
    if return_breakdown:
        values = breakdown.__dict__.copy()
        values["total"] = breakdown.total
        return values
    return breakdown.total


def _strip_code_fence(text: str) -> str:
    match = re.search(r"```(?:svg|xml)?\s*(.*?)```", text, flags=re.I | re.S)
    return match.group(1) if match else text


def _parse_svg(text: str):
    start = text.lower().find("<svg")
    end = text.lower().rfind("</svg>")
    if start == -1 or end == -1:
        return None
    fragment = text[start : end + len("</svg>")]
    try:
        return ET.fromstring(fragment)
    except ET.ParseError:
        return None


def _local_name(tag: str) -> str:
    return tag[len(SVG_NS) :] if tag.startswith(SVG_NS) else tag.rsplit("}", 1)[-1]


def _has_external_reference(elements: list[ET.Element]) -> bool:
    for element in elements:
        for attr, value in element.attrib.items():
            name = _local_name(attr).lower()
            raw = str(value).strip().lower()
            if name in {"href", "xlink:href", "src"} and not raw.startswith("#"):
                return True
            if "url(" in raw and ("http://" in raw or "https://" in raw):
                return True
    return False


def _score_structure(root: ET.Element, shapes: list[ET.Element], tags: list[str]) -> float:
    score = 0.0
    if root.get("viewBox") or (root.get("width") and root.get("height")):
        score += 0.25
    shape_count = len(shapes)
    if 2 <= shape_count <= 18:
        score += 0.35
    elif shape_count == 1 or 19 <= shape_count <= 35:
        score += 0.18
    unique_shapes = len(set(_local_name(el.tag) for el in shapes))
    if unique_shapes >= 2:
        score += 0.2
    elif unique_shapes == 1:
        score += 0.1
    if "path" in tags or "polygon" in tags:
        score += 0.1
    if len(tags) <= 60:
        score += 0.1
    return min(1.0, score)


def _score_geometry(root: ET.Element, numbers: list[float]) -> float:
    if not numbers:
        return 0.0
    viewbox = _viewbox(root)
    if viewbox is None:
        low, high = -1024.0, 2048.0
    else:
        x, y, w, h = viewbox
        pad = max(w, h) * 0.25
        low, high = min(x, y) - pad, max(x + w, y + h) + pad

    finite = [n for n in numbers if math.isfinite(n)]
    if len(finite) != len(numbers):
        return 0.0
    bounded_ratio = sum(low <= n <= high for n in finite) / len(finite)
    variation = 1.0 if len({round(n, 2) for n in finite}) >= 4 else 0.45
    scale_ok = 1.0 if max(abs(n) for n in finite) <= 4096 else 0.4
    return round(0.55 * bounded_ratio + 0.25 * variation + 0.2 * scale_ok, 4)


def _viewbox(root: ET.Element):
    raw = root.get("viewBox")
    if raw:
        values = [float(x) for x in NUMBER_RE.findall(raw)]
        if len(values) == 4 and values[2] > 0 and values[3] > 0:
            return values
    width = _css_number(root.get("width"))
    height = _css_number(root.get("height"))
    if width and height:
        return [0.0, 0.0, width, height]
    return None


def _css_number(value: str | None):
    if not value:
        return None
    match = NUMBER_RE.search(value)
    return float(match.group(0)) if match else None


def _score_color(colors: list[str]) -> float:
    if not colors:
        return 0.0
    normalized = {c.lower() for c in colors}
    count = len(normalized)
    if 2 <= count <= 5:
        return 1.0
    if count == 1:
        return 0.55
    if 6 <= count <= 8:
        return 0.75
    return 0.35


def _score_non_degenerate(
    text: str, shapes: list[ET.Element], numbers: list[float], colors: list[str]
) -> float:
    score = 0.0
    lower = text.lower()
    if len(text) >= 120 and len(text) <= 6000:
        score += 0.25
    if len(shapes) >= 2:
        score += 0.25
    if numbers and (max(numbers) - min(numbers)) >= 8:
        score += 0.2
    if colors:
        score += 0.15
    repeated_tokens = Counter(re.findall(r"<[^>]+>", lower)).most_common(1)
    if not repeated_tokens or repeated_tokens[0][1] <= 4:
        score += 0.15
    return min(1.0, score)


def _score_prompt_alignment(prompt: str, svg_text: str) -> float:
    prompt_words = {
        w.lower()
        for w in WORD_RE.findall(prompt)
        if w.lower() not in PROMPT_STOPWORDS and not w.isdigit()
    }
    if not prompt_words:
        return 0.45

    svg_words = {w.lower() for w in WORD_RE.findall(svg_text)}
    matched = len(prompt_words & svg_words)
    lexical = min(1.0, matched / min(6, max(1, len(prompt_words))))

    color_words = {
        "red",
        "blue",
        "green",
        "black",
        "white",
        "gray",
        "grey",
        "orange",
        "yellow",
        "purple",
        "pink",
        "cyan",
        "gold",
        "silver",
        "teal",
        "navy",
    }
    prompt_colors = prompt_words & color_words
    color_bonus = 0.0
    if prompt_colors:
        color_bonus = 0.25 if prompt_colors & svg_words else -0.15

    return max(0.0, min(1.0, 0.3 + 0.65 * lexical + color_bonus))


def _score_brevity(text: str) -> float:
    length = len(text)
    if 180 <= length <= 3500:
        return 1.0
    if 80 <= length < 180 or 3500 < length <= 7000:
        return 0.55
    return 0.2


if __name__ == "__main__":
    example_prompt = "A modern blue mountain logo for an outdoor travel brand"
    example_svg = """
    <svg viewBox="0 0 256 256" xmlns="http://www.w3.org/2000/svg">
      <rect width="256" height="256" rx="36" fill="#0f172a"/>
      <polygon points="42,178 116,70 158,132 190,96 226,178" fill="#38bdf8"/>
      <text x="128" y="218" text-anchor="middle" fill="white">mountain</text>
    </svg>
    """
    print(score_svg(example_prompt, example_svg, return_breakdown=True))
