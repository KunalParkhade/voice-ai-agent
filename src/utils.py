from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime
from typing import Any


def now_ms() -> float:
    return time.perf_counter() * 1000


def duration_sec(start_ms: float, end_ms: float) -> float:
    return round((end_ms - start_ms) / 1000, 3)


def default_filename_for_text(text: str, ext: str = ".txt") -> str:
    stamp = datetime.utcnow().strftime("%Y_%m_%d_%H%M%S")
    if "python" in text.lower():
        ext = ".py"
    elif "javascript" in text.lower() or "js" in text.lower():
        ext = ".js"
    elif "markdown" in text.lower():
        ext = ".md"
    return f"file_{stamp}{ext}"


def extract_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = raw.rstrip("`").strip()

    candidates: list[str] = [raw]

    # Try extracting the broadest JSON object first.
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])

    # Then try each non-greedy object candidate if there is additional text noise.
    candidates.extend(re.findall(r"\{[\s\S]*?\}", raw))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse planner JSON output")


def sanitize_generated_code(raw: str) -> str:
    text = raw.strip()

    # Prefer explicit fenced code if present.
    code_blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]+)?\n([\s\S]*?)```", text)
    if code_blocks:
        text = max(code_blocks, key=len).strip()

    lines = text.splitlines()
    if not lines:
        return ""

    code_start_pattern = re.compile(
        r"^(from\s+|import\s+|def\s+|class\s+|if\s+__name__\s*==|for\s+|while\s+|try:|with\s+|@|[A-Za-z_][A-Za-z0-9_]*\s*=|#|\"\"\"|''')"
    )
    start_idx = 0
    for i, line in enumerate(lines):
        if code_start_pattern.match(line.strip()):
            start_idx = i
            break

    cleaned = "\n".join(lines[start_idx:]).strip()
    cleaned = cleaned.replace("```", "").strip()
    return cleaned


def bytes_to_buffer(data: bytes) -> io.BytesIO:
    bio = io.BytesIO(data)
    bio.seek(0)
    return bio
