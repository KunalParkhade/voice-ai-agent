from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import sha1

import streamlit as st

from src.config import CONFIG
from src.models import PipelineResult
from src.pipeline import AgentPipeline

st.set_page_config(page_title=CONFIG.app_name, page_icon="🎙", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_history_key" not in st.session_state:
    st.session_state.last_history_key = ""

pipeline = AgentPipeline()

st.title("Voice-Controlled Local AI Agent")
st.caption("Local-first voice pipeline with multi-step planning, safety checks, and execution trace")


def _status_icon(status: str) -> str:
    icons = {
        "ok": "✅",
        "blocked": "⛔",
        "pending_confirmation": "🛑",
        "confirmation_required": "🛑",
        "skipped": "⏭️",
    }
    return icons.get(status, "ℹ️")


def _event_card(stage: str, status: str, detail: str) -> str:
    return (
        '<div style="border:1px solid #E4E7EB; border-left:6px solid #3B82F6; '
        'border-radius:10px; padding:10px; margin:8px 0; background:#FAFBFC;">'
        f"<div><strong>{_status_icon(status)} {stage}</strong>"
        f"<span style='margin-left:8px; color:#4B5563;'>status: {status}</span></div>"
        f"<div style='margin-top:6px; color:#111827; white-space:pre-wrap;'>{detail}</div>"
        "</div>"
    )

left, right = st.columns([1, 1.4])

with left:
    st.subheader("Input")
    mode = st.radio("Choose input type", ["Microphone", "Upload"], horizontal=True)

    audio_bytes = None
    if mode == "Microphone":
        recorded = st.audio_input("Record from microphone")
        if recorded is not None:
            audio_bytes = recorded.read()
            st.audio(audio_bytes)
    else:
        uploaded = st.file_uploader("Upload audio (.wav/.mp3/.m4a)", type=["wav", "mp3", "m4a"])
        if uploaded is not None:
            audio_bytes = uploaded.read()
            st.audio(audio_bytes)

    run_clicked = st.button("Run Pipeline", type="primary", use_container_width=True)
    confirm_clicked = st.button("Confirm File Operations", use_container_width=True)

with right:
    st.subheader("Pipeline View")

    if run_clicked:
        if not audio_bytes:
            st.error("Provide microphone recording or upload an audio file first.")
        else:
            with st.spinner("Processing audio, planning steps, and preparing actions..."):
                try:
                    result = pipeline.from_audio_bytes(audio_bytes)
                    result = pipeline.execute_steps(result, confirmed=False)
                    st.session_state.last_result = result
                except Exception as exc:
                    st.session_state.last_result = PipelineResult(
                        transcript="",
                        language="unknown",
                        steps=[],
                        blocked=True,
                        error=str(exc),
                    )

    if confirm_clicked and st.session_state.last_result is not None:
        with st.spinner("Executing confirmed filesystem actions..."):
            st.session_state.last_result = pipeline.execute_steps(st.session_state.last_result, confirmed=True)

    result: PipelineResult | None = st.session_state.last_result
    if result is not None:
        st.markdown("### Transcription")
        st.write(result.transcript or "(empty)")

        st.markdown("### Detected Language")
        st.write(result.language)

        st.markdown("### Planned Steps")
        if result.steps:
            st.json([
                {"intent": s.intent, "confidence": s.confidence, "args": s.args}
                for s in result.steps
            ])
        else:
            st.info("No steps were planned.")

        st.markdown("### Safety + Actions")
        if result.blocked:
            st.warning("One or more actions were blocked or waiting for confirmation.")
        if result.outputs:
            for item in result.outputs:
                action = item.get("action", "unknown")
                with st.container(border=True):
                    st.markdown(f"**Action:** {action}")
                    if item.get("file"):
                        st.caption(f"File: {item['file']}")
                    if item.get("summary"):
                        st.write(item["summary"])
                    if item.get("response"):
                        st.write(item["response"])
                    preview = item.get("preview", "")
                    if preview:
                        st.code(preview)
                    st.json(item)
        else:
            st.info("No actions executed yet.")

        st.markdown("### Execution Trace")
        for event in result.trace:
            stage = str(event.get("stage", "unknown"))
            status = str(event.get("status", "unknown"))
            detail = event.get("detail", "")
            detail_text = detail if isinstance(detail, str) else json.dumps(detail, indent=2)
            st.markdown(_event_card(stage, status, detail_text), unsafe_allow_html=True)

        st.markdown("### Latency Metrics")
        st.json(result.timings)

        if result.error:
            st.error(result.error)

        history_item = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "transcript": result.transcript,
            "steps": [{"intent": s.intent, "confidence": s.confidence} for s in result.steps],
            "actions": result.actions,
            "timings": result.timings,
            "error": result.error,
        }
        history_key = sha1(
            json.dumps(
                {
                    "transcript": history_item["transcript"],
                    "steps": history_item["steps"],
                    "actions": history_item["actions"],
                    "error": history_item["error"],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        if history_key != st.session_state.last_history_key:
            st.session_state.history.append(history_item)
            st.session_state.last_history_key = history_key

st.divider()
st.subheader("Session History")
if st.session_state.history:
    st.json(st.session_state.history[-10:])
else:
    st.caption("No requests in this session yet.")
