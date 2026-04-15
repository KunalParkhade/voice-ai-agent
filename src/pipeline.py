from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from .config import CONFIG
from .executor import ToolExecutor
from .llm import RoleLLM
from .models import PipelineResult, PlanStep
from .planner import Planner
from .stt import save_audio_bytes_to_wav, transcribe_audio


class AgentPipeline:
    def __init__(self):
        self.llm = RoleLLM()
        self.planner = Planner(self.llm)
        self.executor = ToolExecutor(CONFIG.output_dir)

    def from_audio_bytes(self, audio_bytes: bytes) -> PipelineResult:
        timings: dict[str, float] = {}
        trace: list[dict[str, Any]] = []
        pipeline_error: str | None = None

        t0 = perf_counter()
        audio_path = save_audio_bytes_to_wav(audio_bytes)
        t1 = perf_counter()
        timings["audio_preprocess_sec"] = round(t1 - t0, 3)
        trace.append({"stage": "audio", "status": "ok", "detail": str(audio_path)})

        stt_start = perf_counter()
        transcript, stt_meta = transcribe_audio(audio_path)
        stt_end = perf_counter()
        timings["stt_sec"] = round(stt_end - stt_start, 3)
        trace.append({"stage": "stt", "status": "ok", "detail": transcript})

        if not transcript.strip():
            # Graceful degradation when speech is not detected or transcription is empty.
            steps = [
                PlanStep(
                    intent="general_chat",
                    args={
                        "response": "I could not detect clear speech from the audio. Please try again with a clearer recording.",
                    },
                    confidence=1.0,
                )
            ]
            language = stt_meta.get("language", "unknown")
            trace.append({"stage": "planner", "status": "degraded", "detail": "Skipped planning due to empty transcript"})
            return PipelineResult(
                transcript=transcript,
                language=language,
                steps=steps,
                trace=trace,
                timings=timings,
            )

        plan_start = perf_counter()
        try:
            steps, detected_language = self.planner.create_steps(transcript, stt_meta.get("language", "unknown"))
            trace.append({"stage": "planner", "status": "ok", "detail": self.planner.debug_plan(steps)})
        except Exception as exc:
            pipeline_error = (
                "Planner backend unavailable. Start Ollama (or switch provider in .env) and retry. "
                f"Details: {exc}"
            )
            steps = [
                PlanStep(
                    intent="general_chat",
                    args={"response": pipeline_error},
                    confidence=1.0,
                )
            ]
            detected_language = stt_meta.get("language", "unknown")
            trace.append({"stage": "planner", "status": "degraded", "detail": str(exc)})
        plan_end = perf_counter()
        timings["planning_sec"] = round(plan_end - plan_start, 3)

        language = detected_language if detected_language != "unknown" else stt_meta.get("language", "unknown")
        return PipelineResult(
            transcript=transcript,
            language=language,
            steps=steps,
            trace=trace,
            timings=timings,
            error=pipeline_error,
        )

    def execute_steps(self, result: PipelineResult, confirmed: bool = False) -> PipelineResult:
        execution_start = perf_counter()
        actions: list[str] = []
        outputs: list[dict[str, Any]] = []
        blocked = False

        for idx, step in enumerate(result.steps, start=1):
            if step.confidence < CONFIG.confidence_threshold:
                blocked = True
                result.trace.append(
                    {
                        "stage": f"step_{idx}",
                        "status": "blocked",
                        "detail": f"Low confidence {step.confidence:.2f} for {step.intent}",
                    }
                )
                continue

            mutating = step.intent in {"create_file", "write_code"}
            if mutating and not confirmed:
                blocked = True
                outputs.append(
                    {
                        "status": "confirmation_required",
                        "action": step.intent,
                        "preview": step.args,
                    }
                )
                result.trace.append({"stage": f"step_{idx}", "status": "pending_confirmation", "detail": step.args})
                continue

            tool_out = self.executor.execute(step)
            outputs.append(tool_out)
            actions.append(tool_out.get("action", step.intent))
            result.trace.append({"stage": f"step_{idx}", "status": tool_out.get("status", "ok"), "detail": tool_out})

        execution_end = perf_counter()
        result.timings["execution_sec"] = round(execution_end - execution_start, 3)
        result.timings["total_sec"] = round(sum(result.timings.values()), 3)
        result.actions = actions
        result.outputs = outputs
        result.blocked = blocked
        return result
