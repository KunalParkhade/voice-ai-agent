from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

IntentName = Literal["create_file", "write_code", "summarize_text", "general_chat"]


@dataclass
class PlanStep:
    intent: IntentName
    args: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0


@dataclass
class PipelineResult:
    transcript: str
    language: str
    steps: list[PlanStep]
    actions: list[str] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    blocked: bool = False
    error: str | None = None
