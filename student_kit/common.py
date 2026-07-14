from __future__ import annotations

import json
from pathlib import Path


def load_chat_jsonl(path: str | Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item["messages"]
        system = next(m["content"] for m in messages if m["role"] == "system")
        user = next(m["content"] for m in messages if m["role"] == "user")
        assistant = next(m["content"] for m in messages if m["role"] == "assistant")
        records.append({"system": system, "user": user, "assistant": assistant})
    return records


def format_prompt(system: str, user: str) -> str:
    return (
        "<start_of_turn>system\n"
        f"{system}\n"
        "<end_of_turn>\n"
        "<start_of_turn>user\n"
        f"{user}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def extract_svg(text: str) -> str:
    start = text.lower().find("<svg")
    end = text.lower().rfind("</svg>")
    if start == -1 or end == -1:
        return text.strip()
    return text[start : end + len("</svg>")].strip()
