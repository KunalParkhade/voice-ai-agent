from src.utils import extract_json, sanitize_generated_code


def test_extract_json_handles_noisy_wrapper_text():
    raw = "Planner output:\n```json\n{\"steps\":[{\"intent\":\"general_chat\",\"confidence\":0.8,\"args\":{\"text\":\"hello\"}}]}\n```\nThanks"
    parsed = extract_json(raw)
    assert parsed["steps"][0]["intent"] == "general_chat"


def test_sanitize_generated_code_removes_prose_and_fences():
    raw = (
        "Certainly! Here is code:\n\n"
        "```python\n"
        "import time\n"
        "def retry():\n"
        "    return True\n"
        "```\n\n"
        "### Explanation\n"
        "- this should be removed"
    )
    cleaned = sanitize_generated_code(raw)
    assert "Certainly!" not in cleaned
    assert "```" not in cleaned
    assert "Explanation" not in cleaned
    assert cleaned.startswith("import time")
