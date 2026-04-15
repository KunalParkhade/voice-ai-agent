from __future__ import annotations

import json
from typing import Any

import requests
from openai import OpenAI

from .config import CONFIG


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def generate(self, model: str, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        response = requests.post(url, json=payload, timeout=90)
        if response.status_code >= 400:
            raise LLMError(f"Ollama error: {response.status_code} {response.text}")
        data = response.json()
        return data.get("response", "")


class OpenAIClient:
    def __init__(self, api_key: str, base_url: str | None = None):
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def generate(self, model: str, prompt: str) -> str:
        response = self.client.responses.create(
            model=model,
            input=prompt,
            max_output_tokens=700,
        )
        return response.output_text


class RoleLLM:
    def __init__(self):
        self.ollama = OllamaClient(CONFIG.ollama_base_url)
        self.openai = None
        if CONFIG.openai_api_key:
            self.openai = OpenAIClient(CONFIG.openai_api_key, CONFIG.openai_base_url or None)

    def _run(self, provider: str, model: str, prompt: str) -> str:
        if provider == "ollama":
            return self.ollama.generate(model, prompt)
        if provider == "openai" and self.openai:
            return self.openai.generate(model, prompt)
        raise LLMError(f"Unsupported or unavailable provider: {provider}")

    def plan(self, prompt: str) -> str:
        return self._run(CONFIG.planner_provider, CONFIG.ollama_planner_model if CONFIG.planner_provider == "ollama" else CONFIG.openai_model, prompt)

    def code(self, prompt: str) -> str:
        return self._run(CONFIG.code_provider, CONFIG.ollama_code_model if CONFIG.code_provider == "ollama" else CONFIG.openai_model, prompt)

    def summarize(self, prompt: str) -> str:
        return self._run(CONFIG.summary_provider, CONFIG.ollama_summary_model if CONFIG.summary_provider == "ollama" else CONFIG.openai_model, prompt)

    def chat(self, prompt: str) -> str:
        return self._run(CONFIG.chat_provider, CONFIG.ollama_chat_model if CONFIG.chat_provider == "ollama" else CONFIG.openai_model, prompt)


def planner_prompt(transcript: str, language: str) -> str:
    schema = {
        "steps": [
            {
                "intent": "create_file|write_code|summarize_text|general_chat",
                "confidence": 0.0,
                "args": {"filename": "optional", "instruction": "optional", "text": "optional"},
            }
        ]
    }
    return (
        "You are an intent planner. Return JSON only."
        " Convert user text into ordered executable steps."
        " Prefer multiple steps if needed."
        f" Language={language}.\n"
        f"Schema example: {json.dumps(schema)}\n"
        f"User: {transcript}"
    )


def planner_repair_prompt(transcript: str, language: str, bad_output: str) -> str:
    return (
        "Your previous planner output was invalid JSON. "
        "Return valid JSON only with top-level key 'steps' as an array. "
        "Each step must include: intent, confidence, args. "
        f"Language={language}.\n"
        f"Original user request: {transcript}\n"
        f"Invalid output to repair: {bad_output}"
    )


def code_prompt(instruction: str) -> str:
    return (
        "Generate only code with no markdown fences. "
        "If language is unclear, produce Python.\n"
        f"Instruction: {instruction}"
    )


def summarize_prompt(text: str) -> str:
    return "Summarize this text in 4-6 concise bullet points:\n" + text


def chat_prompt(text: str) -> str:
    return "Respond helpfully and concisely to the user:\n" + text
