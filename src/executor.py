from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import PlanStep
from .safety import safe_path


class ToolExecutor:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir

    def execute(self, step: PlanStep) -> dict[str, Any]:
        if step.intent == "create_file":
            return self._create_file(step)
        if step.intent == "write_code":
            return self._write_code(step)
        if step.intent == "summarize_text":
            return self._summarize(step)
        if step.intent == "general_chat":
            return self._chat(step)
        return {"status": "skipped", "reason": f"Unsupported intent {step.intent}"}

    def _create_file(self, step: PlanStep) -> dict[str, Any]:
        filename = step.args.get("filename", "untitled.txt")
        target = safe_path(self.output_dir, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=True)
        return {
            "status": "ok",
            "action": "create_file",
            "file": str(target),
            "preview": "",
        }

    def _write_code(self, step: PlanStep) -> dict[str, Any]:
        filename = step.args.get("filename", "generated.py")
        code = step.args.get("content", "")
        mode = step.args.get("mode", "overwrite")
        target = safe_path(self.output_dir, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_mode = "a" if mode == "append" else "w"
        with target.open(write_mode, encoding="utf-8") as f:
            if write_mode == "a" and target.stat().st_size > 0:
                f.write("\n")
            f.write(code)
        preview = code[:500]
        return {
            "status": "ok",
            "action": "write_code",
            "file": str(target),
            "preview": preview,
        }

    def _summarize(self, step: PlanStep) -> dict[str, Any]:
        text = step.args.get("summary", step.args.get("text", ""))
        return {
            "status": "ok",
            "action": "summarize_text",
            "summary": text,
            "preview": text[:500],
        }

    def _chat(self, step: PlanStep) -> dict[str, Any]:
        response = step.args.get("response", "I can help with file creation, code writing, and summarization.")
        return {
            "status": "ok",
            "action": "general_chat",
            "response": response,
            "preview": response,
        }
