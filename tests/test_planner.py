from src.models import PlanStep
from src.planner import Planner


class FakeLLM:
    def plan(self, _prompt: str) -> str:
        return '{"steps":[{"intent":"create_file","confidence":0.95,"args":{"filename":"a.py"}},{"intent":"write_code","confidence":0.91,"args":{"filename":"a.py","instruction":"add retry"}}]}'

    def code(self, _prompt: str) -> str:
        return "def retry():\n    pass"

    def summarize(self, _prompt: str) -> str:
        return "summary"

    def chat(self, _prompt: str) -> str:
        return "hello"


class RetryLLM:
    def __init__(self):
        self.calls = 0

    def plan(self, _prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return "This is not valid JSON"
        return '{"steps":[{"intent":"summarize_text","confidence":0.82,"args":{"text":"hello world"}}]}'

    def code(self, _prompt: str) -> str:
        return ""

    def summarize(self, _prompt: str) -> str:
        return "- hello\n- world"

    def chat(self, _prompt: str) -> str:
        return "hello"


def test_planner_returns_multistep_plan():
    planner = Planner(FakeLLM())
    steps, language = planner.create_steps("Create file and write retry code")
    assert language
    assert len(steps) == 2
    assert steps[0].intent == "create_file"
    assert steps[1].intent == "write_code"
    assert steps[1].args["content"].startswith("def retry")


def test_planner_retries_when_first_json_is_invalid():
    planner = Planner(RetryLLM())
    steps, _ = planner.create_steps("Summarize hello world")
    assert len(steps) == 1
    assert steps[0].intent == "summarize_text"
    assert "hello" in steps[0].args["summary"]


class VerboseCodeLLM(FakeLLM):
    def code(self, _prompt: str) -> str:
        return (
            "Sure, here is the script.\n\n"
            "```python\n"
            "import time\n"
            "def retry():\n"
            "    return True\n"
            "```\n\n"
            "### Explanation\n"
            "Details"
        )


def test_planner_sanitizes_write_code_content():
    planner = Planner(VerboseCodeLLM())
    steps, _ = planner.create_steps("Create python retry function")
    write_step = next(step for step in steps if step.intent == "write_code")
    content = write_step.args["content"]
    assert "```" not in content
    assert "Explanation" not in content
    assert content.startswith("import time")
