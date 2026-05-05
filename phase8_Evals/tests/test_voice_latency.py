"""Voice module correctness and latency tests."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

try:
    from phase6_Voice_Implementation import asr, tts
except Exception as import_error:  # pragma: no cover - optional runtime dependency guard
    asr = None
    tts = None
    IMPORT_ERROR = str(import_error)
else:
    IMPORT_ERROR = ""

from phase3_Conversation_Manager.conversation_manager import ConversationManager
from phase8_Evals.utils.visualization import make_bar_chart_svg

pytestmark = pytest.mark.skipif(asr is None or tts is None, reason=IMPORT_ERROR or "Voice modules unavailable")


def _write_voice_artifact(
    artifact_writer,
    *,
    suite: str,
    case_id: str,
    query: str,
    answer: str,
    passed: bool,
    comment: str,
    latency_ms: float | None = None,
    metrics: dict | None = None,
    extra: dict | None = None,
    visuals: dict | None = None,
) -> None:
    artifact_writer.write_case(
        suite=suite,
        case_id=case_id,
        query=query,
        answer=answer,
        passed=passed,
        comment=comment,
        latency_ms=latency_ms,
        metrics=metrics or {},
        extra=extra or {},
        visuals=visuals or {},
    )


class DummyWhisperModel:
    def __init__(self, text: str):
        self.text = text

    def transcribe(self, file_path: str, language: str = "en", fp16: bool = False):
        return {"text": self.text}


class DummyTtsEngine:
    def __init__(self):
        self.saved = []

    def setProperty(self, *_args, **_kwargs):
        return None

    def getProperty(self, name):
        if name == "voices":
            return []
        return None

    def save_to_file(self, text, output_file):
        self.saved.append((text, output_file))
        Path(output_file).write_bytes(b"RIFF0000")

    def runAndWait(self):
        return None


def test_asr_audio_preparation_handles_stereo_and_resampling(artifact_writer):
    """ASR preprocessing should downmix and resample input audio."""
    audio = np.array([[1000, -1000], [2000, -2000]], dtype=np.int16)
    processed_audio, processed_rate = asr._prepare_audio_for_asr(audio, 8000)

    artifact_writer.write_case(
        suite="voice_asr",
        case_id="audio_preparation",
        query="Prepare stereo 8kHz audio for ASR",
        answer=f"shape={processed_audio.shape}, rate={processed_rate}",
        passed=processed_rate == 16000 and processed_audio.ndim == 1,
        comment="passed" if processed_rate == 16000 and processed_audio.ndim == 1 else "fail",
        metrics={"sample_rate": processed_rate, "num_samples": int(processed_audio.shape[0])},
    )

    assert processed_rate == 16000
    assert processed_audio.ndim == 1


def test_asr_transcribe_file_fallback_and_latency(monkeypatch, tmp_path, artifact_writer):
    """ASR should fall back to Whisper and return the mocked transcript."""
    dummy_model = DummyWhisperModel("hello world from asr")
    monkeypatch.setattr(asr, "MoonshineTranscriber", None)
    monkeypatch.setattr(asr, "load_wav_file", None)
    monkeypatch.setattr(asr, "get_whisper_model", lambda model_name="base": dummy_model)

    wav_path = tmp_path / "dummy.wav"
    wav_path.write_bytes(b"RIFF0000")

    start_time = time.perf_counter()
    transcript = asr.transcribe_file(str(wav_path))
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    _write_voice_artifact(
        artifact_writer,
        suite="voice_asr",
        case_id="transcribe_file_fallback",
        query="Transcribe a small WAV sample",
        answer=transcript,
        passed=transcript == "hello world from asr",
        comment="passed" if transcript == "hello world from asr" else "fail",
        latency_ms=round(latency_ms, 2),
        metrics={"latency_ms": round(latency_ms, 2)},
        visuals={
            "transcription_latency": make_bar_chart_svg(
                "ASR Fallback Latency",
                {"transcribe": float(round(latency_ms, 2))},
                units=" ms",
                max_value=max(float(round(latency_ms, 2)), 1.0),
                color="#2f6f8f",
                secondary_color="#8b5a2b",
            )
        },
    )

    assert transcript == "hello world from asr"


def test_tts_sanitization_and_streaming_without_engine(monkeypatch, artifact_writer):
    """TTS should sanitize markdown and stream sentence chunks without a backend engine."""
    monkeypatch.setattr(tts, "get_tts_engine", lambda: None)

    raw_text = "**1.** Hello world.\n- second line?\n3. third line!"
    cleaned = tts.sanitize_tts_text(raw_text)
    start_time = time.perf_counter()
    streamed = list(tts.text_to_speech_stream(raw_text))
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    sentences = [sentence for _, sentence in streamed]
    _write_voice_artifact(
        artifact_writer,
        suite="voice_tts",
        case_id="sanitize_and_stream",
        query=raw_text,
        answer=" | ".join(sentences),
        passed="1." not in cleaned and "**" not in cleaned and len(sentences) >= 2,
        comment="passed" if "1." not in cleaned and "**" not in cleaned and len(sentences) >= 2 else "fail",
        latency_ms=round(latency_ms, 2),
        metrics={"sentence_count": len(sentences), "latency_ms": round(latency_ms, 2)},
        visuals={
            "tts_stream_latency": make_bar_chart_svg(
                "TTS Stream Latency",
                {"stream": float(round(latency_ms, 2))},
                units=" ms",
                max_value=max(float(round(latency_ms, 2)), 1.0),
                color="#6a8f2f",
                secondary_color="#8b5a2b",
            )
        },
    )

    assert "**" not in cleaned
    assert len(sentences) >= 2


def test_tts_text_to_speech_with_mock_engine(monkeypatch, tmp_path, artifact_writer):
    """TTS should hand sanitized text to the engine and write an output file."""
    engine = DummyTtsEngine()
    monkeypatch.setattr(tts, "get_tts_engine", lambda: engine)

    output_file = tmp_path / "response.wav"
    start_time = time.perf_counter()
    result_path = tts.text_to_speech("**Hello** there. 1. item", output_file=str(output_file))
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    _write_voice_artifact(
        artifact_writer,
        suite="voice_tts",
        case_id="text_to_speech_engine",
        query="**Hello** there. 1. item",
        answer=result_path,
        passed=Path(result_path).exists() and engine.saved,
        comment="passed" if Path(result_path).exists() and engine.saved else "fail",
        latency_ms=round(latency_ms, 2),
        metrics={"latency_ms": round(latency_ms, 2), "saved_calls": len(engine.saved)},
        visuals={
            "tts_engine_latency": make_bar_chart_svg(
                "TTS Engine Latency",
                {"engine": float(round(latency_ms, 2))},
                units=" ms",
                max_value=max(float(round(latency_ms, 2)), 1.0),
                color="#8d4f72",
                secondary_color="#4f6d8d",
            )
        },
    )

    assert Path(result_path).exists()
    assert engine.saved


def test_voice_pipeline_end_to_end_latency(monkeypatch, tmp_path, artifact_writer):
    """Measure an ASR -> chat -> TTS pipeline end-to-end using local stubs."""
    dummy_model = DummyWhisperModel("Hi, I need paper pricing.")
    engine = DummyTtsEngine()

    monkeypatch.setattr(asr, "MoonshineTranscriber", None)
    monkeypatch.setattr(asr, "load_wav_file", None)
    monkeypatch.setattr(asr, "get_whisper_model", lambda model_name="base": dummy_model)
    monkeypatch.setattr(tts, "get_tts_engine", lambda: engine)

    wav_path = tmp_path / "voice_input.wav"
    wav_path.write_bytes(b"RIFF0000")

    manager = ConversationManager(session_id="voice-e2e-001")
    user_text = asr.transcribe_file(str(wav_path))
    start_time = time.perf_counter()
    assistant_reply = manager.chat(user_text)
    text_to_audio = list(tts.text_to_speech_stream(assistant_reply))
    total_latency_ms = (time.perf_counter() - start_time) * 1000.0

    _write_voice_artifact(
        artifact_writer,
        suite="voice_e2e",
        case_id="voice_pipeline",
        query=user_text,
        answer=assistant_reply,
        passed=bool(assistant_reply) and len(text_to_audio) >= 1,
        comment="passed" if assistant_reply and len(text_to_audio) >= 1 else "fail",
        latency_ms=round(total_latency_ms, 2),
        metrics={"segments": len(text_to_audio), "latency_ms": round(total_latency_ms, 2)},
        extra={"transcript": user_text, "audio_chunks": len(engine.saved)},
        visuals={
            "pipeline_latency": make_bar_chart_svg(
                "Voice Pipeline Latency",
                {"pipeline": float(round(total_latency_ms, 2))},
                units=" ms",
                max_value=max(float(round(total_latency_ms, 2)), 1.0),
                color="#c67d32",
                secondary_color="#2f6f8f",
            )
        },
    )

    assert assistant_reply
    assert text_to_audio
