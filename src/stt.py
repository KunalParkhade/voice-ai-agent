from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf
from faster_whisper import WhisperModel
from openai import OpenAI

from .config import CONFIG


class STTError(RuntimeError):
    pass


class LocalWhisperSTT:
    def __init__(self, model_size: str):
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio_path: Path) -> tuple[str, dict[str, Any]]:
        segments, info = self.model.transcribe(str(audio_path))
        text = " ".join([segment.text.strip() for segment in segments]).strip()
        meta = {"language": getattr(info, "language", "unknown"), "probability": getattr(info, "language_probability", 0.0)}
        return text, meta


class OpenAIWhisperSTT:
    def __init__(self, api_key: str, base_url: str | None = None):
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def transcribe(self, audio_path: Path) -> tuple[str, dict[str, Any]]:
        with audio_path.open("rb") as f:
            response = self.client.audio.transcriptions.create(model="whisper-1", file=f)
        return response.text, {"language": "unknown", "probability": 0.0}


def save_audio_bytes_to_wav(data: bytes) -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(data)
    tmp.flush()
    tmp.close()
    # Read/write roundtrip to normalize container and sample format.
    samples, sr = sf.read(tmp.name)
    normalized = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(normalized.name, samples, sr)
    normalized.close()
    return Path(normalized.name)


def transcribe_audio(audio_path: Path) -> tuple[str, dict[str, Any]]:
    provider = CONFIG.stt_provider
    if provider == "local_whisper":
        stt = LocalWhisperSTT(CONFIG.whisper_model_size)
        return stt.transcribe(audio_path)
    if provider == "openai" and CONFIG.openai_api_key:
        stt = OpenAIWhisperSTT(CONFIG.openai_api_key, CONFIG.openai_base_url or None)
        return stt.transcribe(audio_path)
    raise STTError("No valid STT provider configured")
