from __future__ import annotations

import html
import json
import re
from pathlib import Path


HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{2,}")

COLOR_WORDS = {
    "navy": "#1F3A5F",
    "blue": "#2F6FBD",
    "teal": "#3AAFA9",
    "green": "#4E9F3D",
    "orange": "#F2994A",
    "yellow": "#F2C94C",
    "gold": "#D9A441",
    "coral": "#E87461",
    "red": "#D94A4A",
    "pink": "#D96BA0",
    "purple": "#7B5FB2",
    "brown": "#7A4A2A",
    "cream": "#F7ECD8",
    "white": "#FFFFFF",
    "black": "#111827",
    "gray": "#8A94A6",
    "grey": "#8A94A6",
}

STOPWORDS = {
    "logo",
    "brand",
    "shape",
    "style",
    "mark",
    "base",
    "overall",
    "centered",
    "simple",
    "clean",
    "modern",
    "soft",
    "warm",
    "deep",
    "thin",
    "small",
    "large",
    "with",
    "and",
    "the",
    "for",
    "from",
    "inside",
    "behind",
    "front",
    "like",
    "giving",
    "symbolizing",
    "represents",
    "suggesting",
}


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def colors_from_prompt(prompt: str) -> list[str]:
    colors = []
    for color in HEX_RE.findall(prompt):
        if color.upper() not in [c.upper() for c in colors]:
            colors.append(color)
    lower = prompt.lower()
    for name, value in COLOR_WORDS.items():
        if name in lower and value.upper() not in [c.upper() for c in colors]:
            colors.append(value)
    defaults = ["#F7ECD8", "#1F4E79", "#F2994A", "#FFFFFF"]
    for color in defaults:
        if len(colors) >= 4:
            break
        if color.upper() not in [c.upper() for c in colors]:
            colors.append(color)
    return colors[:4]


def keyword(prompt: str) -> str:
    words = [w.lower() for w in WORD_RE.findall(prompt)]
    for word in words:
        if word not in STOPWORDS and not word.startswith("color"):
            return word[:12]
    return "logo"


def motif(prompt: str, primary: str, accent: str, light: str) -> str:
    p = prompt.lower()
    if any(w in p for w in ["mountain", "peak", "outdoor"]):
        return (
            f'<polygon points="46,178 104,82 138,138 164,104 212,178" fill="{primary}"/>'
            f'<polygon points="104,82 124,116 90,116" fill="{light}" opacity="0.75"/>'
        )
    if any(w in p for w in ["leaf", "plant", "sprout", "botanical", "natural"]):
        return (
            f'<path d="M68 166 C88 98 164 70 198 92 C172 114 156 168 88 188 Z" fill="{primary}"/>'
            f'<path d="M84 174 C118 144 154 118 188 96" fill="none" stroke="{light}" stroke-width="8" stroke-linecap="round"/>'
        )
    if any(w in p for w in ["sun", "ray", "hope"]):
        return (
            f'<circle cx="128" cy="122" r="42" fill="{accent}"/>'
            f'<path d="M128 48 L128 78 M78 70 L96 92 M178 70 L160 92" stroke="{accent}" stroke-width="12" stroke-linecap="round"/>'
        )
    if any(w in p for w in ["house", "home", "shelter", "roof"]):
        return (
            f'<path d="M66 132 L128 78 L190 132" fill="none" stroke="{primary}" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<rect x="84" y="128" width="88" height="58" rx="10" fill="{primary}"/>'
        )
    if any(w in p for w in ["music", "note", "song"]):
        return (
            f'<circle cx="104" cy="166" r="24" fill="{primary}"/>'
            f'<path d="M126 164 V78 C150 92 170 94 186 82 V112 C166 124 146 122 126 108" fill="{accent}"/>'
        )
    if any(w in p for w in ["brush", "paint", "creative", "crayon"]):
        return (
            f'<rect x="74" y="82" width="96" height="22" rx="11" fill="{accent}" transform="rotate(-35 122 93)"/>'
            f'<path d="M142 128 C164 142 170 170 150 188 C126 176 118 152 142 128 Z" fill="{primary}"/>'
        )
    return (
        f'<circle cx="128" cy="118" r="46" fill="{primary}"/>'
        f'<path d="M78 170 C104 148 152 148 178 170" fill="none" stroke="{accent}" stroke-width="16" stroke-linecap="round"/>'
    )


def simple_svg(prompt: str) -> str:
    colors = colors_from_prompt(prompt)
    bg, primary, accent, light = colors
    label = html.escape(keyword(prompt))
    body = motif(prompt, primary, accent, light)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        f'<rect x="20" y="20" width="216" height="216" rx="38" fill="{bg}"/>'
        f'<circle cx="128" cy="128" r="94" fill="none" stroke="{primary}" stroke-width="8" opacity="0.9"/>'
        f"{body}"
        f'<text x="128" y="218" text-anchor="middle" font-size="18" font-family="Arial" fill="{primary}">{label}</text>'
        "</svg>"
    )


def convert(src: Path, dst: Path) -> None:
    rows = load_rows(src)
    out = []
    for row in rows:
        messages = row["messages"]
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        converted = []
        for msg in messages:
            if msg["role"] == "assistant":
                converted.append({"role": "assistant", "content": simple_svg(prompt)})
            else:
                converted.append(msg)
        out.append(json.dumps({"messages": converted}, ensure_ascii=False))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    convert(Path("logo-detailed-prompt/train.jsonl"), Path("data/simple_train.jsonl"))
    convert(Path("logo-detailed-prompt/valid.jsonl"), Path("data/simple_valid.jsonl"))
    print("wrote data/simple_train.jsonl and data/simple_valid.jsonl")


if __name__ == "__main__":
    main()
