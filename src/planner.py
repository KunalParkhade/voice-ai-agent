from __future__ import annotations

from dataclasses import asdict
from typing import Any

from langdetect import detect

from .config import CONFIG
from .llm import RoleLLM, chat_prompt, code_prompt, planner_prompt, planner_repair_prompt, summarize_prompt
from .models import PlanStep
from .utils import default_filename_for_text, extract_json, sanitize_generated_code


class Planner:
    def __init__(self, llm: RoleLLM):
        self.llm = llm

    def detect_language(self, transcript: str) -> str:
        try:
            return detect(transcript)
        except Exception:
            return "unknown"

    def create_steps(self, transcript: str, fallback_language: str = "unknown") -> tuple[list[PlanStep], str]:
        language = self.detect_language(transcript) if transcript else fallback_language
        parsed = self._plan_json_with_retries(transcript, language)
        steps_data = parsed.get("steps", [])
        steps: list[PlanStep] = []
        for step in steps_data:
            intent = step.get("intent", "general_chat")
            confidence = float(step.get("confidence", 0.6))
            args = step.get("args", {})
            steps.append(PlanStep(intent=intent, args=args, confidence=confidence))

        if not steps:
            steps = [PlanStep(intent="general_chat", args={"text": transcript}, confidence=0.65)]

        return self._enrich_steps(steps, transcript), language

    def _plan_json_with_retries(self, transcript: str, language: str) -> dict[str, Any]:
        attempt_prompt = planner_prompt(transcript, language)
        max_attempts = max(1, CONFIG.planner_max_retries)
        last_raw = ""

        for _ in range(max_attempts):
            last_raw = self.llm.plan(attempt_prompt)
            try:
                return extract_json(last_raw)
            except ValueError:
                attempt_prompt = planner_repair_prompt(transcript, language, last_raw)

        # If the planner cannot return valid JSON, fail safely to chat.
        return {
            "steps": [
                {
                    "intent": "general_chat",
                    "confidence": 0.4,
                    "args": {
                        "text": transcript,
                        "planner_error": "invalid_json",
                        "raw_preview": last_raw[:240],
                    },
                }
            ]
        }

    def _enrich_steps(self, steps: list[PlanStep], transcript: str) -> list[PlanStep]:
        enriched: list[PlanStep] = []
        for step in steps:
            args = dict(step.args)
            if step.intent in {"create_file", "write_code"} and not args.get("filename"):
                args["filename"] = default_filename_for_text(transcript)
            if step.intent == "write_code":
                instruction = args.get("instruction", transcript)
                raw_code = self.llm.code(code_prompt(instruction))
                args["content"] = sanitize_generated_code(raw_code)
            elif step.intent == "summarize_text":
                source = args.get("text", transcript)
                args["summary"] = self.llm.summarize(summarize_prompt(source))
            elif step.intent == "general_chat":
                source = args.get("text", transcript)
                args["response"] = self.llm.chat(chat_prompt(source))
            enriched.append(PlanStep(intent=step.intent, args=args, confidence=step.confidence))
        return enriched

    def debug_plan(self, steps: list[PlanStep]) -> list[dict[str, Any]]:
        return [asdict(step) for step in steps]
