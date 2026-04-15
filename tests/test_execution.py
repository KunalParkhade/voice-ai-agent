from src.models import PipelineResult, PlanStep
from src.pipeline import AgentPipeline


def test_low_confidence_blocks_execution():
    pipeline = AgentPipeline()
    result = PipelineResult(
        transcript="demo",
        language="en",
        steps=[PlanStep(intent="create_file", args={"filename": "x.py"}, confidence=0.2)],
    )
    out = pipeline.execute_steps(result, confirmed=True)
    assert out.blocked is True
    assert any(e["status"] == "blocked" for e in out.trace)


def test_mutating_step_requires_confirmation(tmp_path, monkeypatch):
    pipeline = AgentPipeline()
    pipeline.executor.output_dir = tmp_path / "output"
    result = PipelineResult(
        transcript="demo",
        language="en",
        steps=[PlanStep(intent="create_file", args={"filename": "x.py"}, confidence=0.99)],
    )
    out = pipeline.execute_steps(result, confirmed=False)
    assert out.blocked is True
    assert out.outputs[0]["status"] == "confirmation_required"


def test_planner_failure_degrades_to_safe_chat(monkeypatch):
    pipeline = AgentPipeline()

    monkeypatch.setattr("src.pipeline.save_audio_bytes_to_wav", lambda _data: "dummy.wav")
    monkeypatch.setattr("src.pipeline.transcribe_audio", lambda _path: ("create a file", {"language": "en"}))

    def _raise_planner(_transcript, _fallback_language):
        raise RuntimeError("ollama unavailable")

    monkeypatch.setattr(pipeline.planner, "create_steps", _raise_planner)

    result = pipeline.from_audio_bytes(b"abc")
    assert len(result.steps) == 1
    assert result.steps[0].intent == "general_chat"
    assert "Planner backend unavailable" in result.steps[0].args["response"]
    assert result.error is not None
