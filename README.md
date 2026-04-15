# Voice AI Agent

Local-first, voice-controlled AI agent with a Streamlit UI.

The app accepts microphone or uploaded audio, transcribes speech, plans structured multi-step actions, applies safety checks, executes local tools inside `output/`, and shows full execution trace with latency metrics.

## Features

- Dual audio input:
	- Microphone recording
	- Audio file upload (`.wav`, `.mp3`, `.m4a`)
- STT:
	- Local-first using Faster-Whisper
	- Optional API fallback using OpenAI Whisper-compatible transcription API
- Multi-step planning:
	- LLM returns ordered JSON steps instead of a single intent
	- Built-in JSON repair retries for malformed planner output
- Supported intents (required):
	- `create_file`
	- `write_code`
	- `summarize_text`
	- `general_chat`
- LLM role separation:
	- Intent planner model
	- Code generator model
	- Summarizer model
	- Chat model
- Safety and reliability:
	- Confidence threshold gate for step execution
	- Human-in-the-loop confirmation for mutating file actions
	- Strict path sandbox to `output/` only
- UI transparency:
	- Transcript
	- Planned steps + confidence
	- Action output previews
	- Execution trace
	- Latency metrics (`stt`, `planning`, `execution`, `total`)
- Session memory:
	- In-session history of transcripts, plans, actions, and timings

## Architecture

```text
Audio Input (Mic / Upload)
	-> STT (Local Whisper or API fallback)
	-> Intent Planner (LLM -> JSON steps)
	-> Planner JSON Retry/Repair
	-> Safety Layer (confidence + validation + confirmation)
	-> Task Executor (router)
	-> Tools (create file / write code / summarize / chat)
	-> Streamlit UI (transcript, intents, trace, metrics, output)
	-> Session History
```

## Project Structure

```text
.
├── app.py
├── output/
├── requirements.txt
├── src/
│   ├── config.py
│   ├── executor.py
│   ├── llm.py
│   ├── models.py
│   ├── pipeline.py
│   ├── planner.py
│   ├── safety.py
│   ├── stt.py
│   └── utils.py
└── tests/
		├── fixtures/
		│   ├── demo_commands.json
		│   ├── sample_request_1.wav
		│   └── sample_request_2.wav
		├── test_execution.py
		├── test_planner.py
		├── test_safety.py
		└── test_utils.py
```

## Setup

### 1. Create environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Update `.env` values as needed.

Optional tuning:
- `PLANNER_MAX_RETRIES=3` controls how many planner JSON repair attempts are made before safe fallback.

### 3. Run app

```bash
streamlit run app.py
```

## Model Choices and Tradeoffs

### STT

- Default: Faster-Whisper (`WHISPER_MODEL_SIZE=base`)
- Tradeoff:
	- `small`/`base`: faster, slightly lower accuracy
	- `medium`+: better accuracy, higher latency and memory

### LLM providers

- Default provider: Ollama (`*_PROVIDER=ollama`)
- Optional fallback: OpenAI-compatible API (`*_PROVIDER=openai`)

Suggested local models:
- Planner/chat/summary: `qwen2.5:3b-instruct`
- Code generation: `qwen2.5-coder:3b`

Tradeoff:
- Local-first: better privacy and lower recurring cost
- API fallback: better reliability on low-resource hardware

## Why Local-First

- Privacy: audio and tool actions can remain on-device
- Cost: no mandatory per-request API cost
- Control: deterministic routing and strict local safety boundaries

## Safety Model

All file operations are restricted to `output/`.

Core safety logic:

```python
from pathlib import Path

BASE_DIR = Path("output").resolve()

def safe_path(filename: str) -> Path:
		path = (BASE_DIR / filename).resolve()
		if not str(path).startswith(str(BASE_DIR)):
				raise Exception("Unsafe path")
		return path
```

Additional controls:
- Confidence gate (`CONFIDENCE_THRESHOLD`, default `0.70`)
- Confirmation required before mutating steps (`create_file`, `write_code`)

## Demo Flow

Example voice command:

`Create a Python file with retry logic and save it as retry.py`

Expected pipeline:
1. STT transcription completes.
2. Planner returns multi-step JSON:
	 - `create_file` (`retry.py`)
	 - `write_code` (retry function)
3. UI asks for confirmation.
4. Executor writes file under `output/retry.py`.
5. UI shows trace + preview + metrics.

## Testing

Run tests:

```bash
pytest -q
```

Current coverage includes:
- Path traversal blocking
- Multi-step plan parsing and code generation enrichment
- Confidence blocking and confirmation gate behavior
- Planner JSON parsing retries
- JSON extraction from noisy LLM wrappers

## Demo Fixtures

Use the bundled fixtures under `tests/fixtures/` for quick UI demos and repeatable test prompts.

- `demo_commands.json` contains canonical utterances and expected step intents.
- `sample_request_1.wav` and `sample_request_2.wav` are tiny upload-safe WAV samples for smoke tests.

## Assignment Deliverables Checklist

- [x] Repository implementation
- [ ] 2-3 minute demo video link
- [ ] Technical article link (Substack / Dev.to / Medium)
- [ ] Submission form completed

## Hardware Workaround Note

If local Whisper/LLM models are too slow on your machine, use API fallback by configuring provider values in `.env`. This is supported intentionally and should be documented in your final submission article/README with hardware constraints and rationale.
