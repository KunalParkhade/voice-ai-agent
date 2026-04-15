from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    app_name: str = os.getenv("APP_NAME", "Voice AI Agent")
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "output"))

    stt_provider: str = os.getenv("STT_PROVIDER", "local_whisper")
    planner_provider: str = os.getenv("PLANNER_PROVIDER", "ollama")
    code_provider: str = os.getenv("CODE_PROVIDER", "ollama")
    summary_provider: str = os.getenv("SUMMARY_PROVIDER", "ollama")
    chat_provider: str = os.getenv("CHAT_PROVIDER", "ollama")

    whisper_model_size: str = os.getenv("WHISPER_MODEL_SIZE", "base")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_planner_model: str = os.getenv("OLLAMA_PLANNER_MODEL", "qwen2.5:3b-instruct")
    ollama_code_model: str = os.getenv("OLLAMA_CODE_MODEL", "qwen2.5-coder:3b")
    ollama_summary_model: str = os.getenv("OLLAMA_SUMMARY_MODEL", "qwen2.5:3b-instruct")
    ollama_chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b-instruct")

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    planner_max_retries: int = int(os.getenv("PLANNER_MAX_RETRIES", "3"))


CONFIG = AppConfig()
