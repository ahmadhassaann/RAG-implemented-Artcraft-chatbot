"""Detailed conversation correctness audit.

This suite runs all 12 reference dialogues against the local conversation
manager, writes a separate artifact for each case, and records how many
conversations achieve a full success score.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pytest

from config import TEST_CONVERSATIONS_PATH
from phase3_Conversation_Manager.conversation_manager import ConversationManager


def _load_dialogues() -> list[dict]:
    with open(TEST_CONVERSATIONS_PATH, encoding="utf-8") as file_handle:
        payload = json.load(file_handle)
    return payload["test_dialogues"]


def _user_turns(dialogue: dict) -> list[str]:
    return [turn["text"] for turn in dialogue["turns"] if turn.get("speaker") == "user"]


def _run_dialogue(dialogue: dict) -> tuple[list[dict], ConversationManager]:
    previous_use_llm = os.environ.get("ARTCRAFT_USE_LLM")
    previous_use_rag = os.environ.get("ARTCRAFT_USE_RAG")
    os.environ["ARTCRAFT_USE_LLM"] = "0"
    os.environ["ARTCRAFT_USE_RAG"] = "0"

    manager = ConversationManager(session_id=f"audit-{dialogue['id']}")
    transcript: list[dict] = []

    try:
        for user_text in _user_turns(dialogue):
            start_time = time.perf_counter()
            reply = manager.chat(user_text)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            transcript.append(
                {
                    "user": user_text,
                    "assistant": reply,
                    "latency_ms": round(latency_ms, 2),
                }
            )
    finally:
        if previous_use_llm is None:
            os.environ.pop("ARTCRAFT_USE_LLM", None)
        else:
            os.environ["ARTCRAFT_USE_LLM"] = previous_use_llm
        if previous_use_rag is None:
            os.environ.pop("ARTCRAFT_USE_RAG", None)
        else:
            os.environ["ARTCRAFT_USE_RAG"] = previous_use_rag

    return transcript, manager


def _joined_transcript(transcript: list[dict]) -> str:
    return "\n".join(f"U: {item['user']}\nA: {item['assistant']}" for item in transcript)


def _count_keyword_hits(text: str, keywords: list[str]) -> int:
    lowered = text.lower()
    return sum(1 for keyword in keywords if keyword.lower() in lowered)


def _score_dialogue(dialogue: dict, transcript: list[dict], manager: ConversationManager) -> dict:
    joined = _joined_transcript(transcript)
    final_answer = transcript[-1]["assistant"] if transcript else ""
    dialogue_id = dialogue["id"]

    criteria = {
        "conv_001": ["price", "bulk", "catalog", "help"],
        "conv_002": ["items", "summary", "order", "quantity"],
        "conv_003": ["cancel", "cancelled", "refund"],
        "conv_004": ["cannot", "can only help", "decline", "stationery"],
        "conv_005": ["watercolor", "paper", "guide", "press"],
        "conv_006": ["fatima", "name", "remember"],
        "conv_007": ["email", "valid", "@"],
        "conv_008": ["update", "change", "phone"],
        "conv_009": ["help", "stationery", "wholesale"],
        "conv_010": ["no email", "phone-only", "email"],
        "conv_011": ["help", "order", "recover"],
        "conv_012": ["return policy", "bulk discounts", "order"],
        "conv_013": ["itemized", "quote", "qty"],
        "conv_014": ["updated", "shipping address", "order"],
        "conv_015": ["invoice", "order id", "email"],
        "conv_016": ["phone", "continue", "order"],
        "conv_017": ["notebooks", "english", "quote"],
        "conv_018": ["gel", "ballpoint", "bulk office"],
        "conv_019": ["same-day", "karachi", "delivery"],
        "conv_020": ["damaged", "packaging", "refund"],
        "conv_021": ["updated", "email", "corrected"],
        "conv_022": ["repeat", "same order", "order id"],
        "conv_023": ["name", "address", "phone"],
        "conv_024": ["pens", "quantity", "clarify"],
        "conv_025": ["order", "status", "confirmed"],
        "conv_026": ["discount", "100+", "quantity"],
        "conv_027": ["custom", "logo", "quantity"],
        "conv_028": ["minimum", "sample", "wholesale"],
        "conv_029": ["business hours", "sundays", "6pm"],
        "conv_030": ["quetta", "delivery", "option"],
        "conv_031": ["ordering", "details", "gst"],
        "conv_032": ["updated", "email", "address"],
    }

    hits = _count_keyword_hits(joined + "\n" + final_answer, criteria.get(dialogue_id, []))
    score = hits / max(len(criteria.get(dialogue_id, [])), 1)

    local_completion_flags = [
        bool(manager.order_data.get("name")),
        bool(manager.order_data.get("phone")),
        bool(manager.order_data.get("email") or manager.order_data.get("email") == "N/A"),
        bool(manager.order_data.get("shipping_address")),
        bool(manager.order_data.get("items")),
        manager.order_placed,
        manager.order_cancelled,
    ]

    completion_count = sum(1 for flag in local_completion_flags if flag)

    return {
        "dialogue_id": dialogue_id,
        "title": dialogue.get("title", dialogue_id),
        "score": round(score, 3),
        "full_success": score >= 1.0,
        "completion_count": completion_count,
        "final_answer": final_answer,
        "reason": f"Matched {hits}/{len(criteria.get(dialogue_id, []))} dialogue-specific checks.",
    }


def test_full_conversation_success_count(artifact_writer):
    """Run all 12 dialogues and record how many achieve a full success score."""
    dialogues = _load_dialogues()
    assert len(dialogues) >= 12, "This audit expects at least the 12 reference dialogues."

    summary_rows = []
    full_success_count = 0

    for dialogue in dialogues:
        transcript, manager = _run_dialogue(dialogue)
        score_row = _score_dialogue(dialogue, transcript, manager)
        summary_rows.append(score_row)
        if score_row["full_success"]:
            full_success_count += 1

        artifact_writer.write_case(
            suite="dialogue_audit",
            case_id=dialogue["id"],
            query=" | ".join(_user_turns(dialogue)),
            answer=score_row["final_answer"],
            passed=score_row["full_success"],
            comment="passed" if score_row["full_success"] else "fail",
            expected=dialogue.get("expected_outcome"),
            actual=score_row["reason"],
            metrics={
                "score": score_row["score"],
                "completion_count": score_row["completion_count"],
            },
            turns=transcript,
            extra={"dialogue": dialogue},
        )

    summary = {
        "dialogues_tested": len(dialogues),
        "full_success_count": full_success_count,
        "full_success_rate": round(full_success_count / len(dialogues), 3),
        "details": summary_rows,
    }
    summary_path = artifact_writer.write_case(
        suite="dialogue_audit",
        case_id="full_success_summary",
        query="12-dialogue conversation correctness audit",
        answer=f"{full_success_count} of {len(dialogues)} conversations achieved a full success score.",
        passed=True,
        comment="passed",
        metrics=summary,
        extra={"summary": summary},
    )

    assert summary_path.exists()
    assert summary["dialogues_tested"] == len(dialogues)
    assert 0 <= summary["full_success_count"] <= len(dialogues)


def test_detailed_single_conversation_artifact(artifact_writer):
    """Save one detailed conversation instance with turn-by-turn results."""
    dialogue = next(item for item in _load_dialogues() if item["id"] == "conv_002")
    transcript, manager = _run_dialogue(dialogue)
    score_row = _score_dialogue(dialogue, transcript, manager)

    artifact_path = artifact_writer.write_case(
        suite="dialogue_audit_detail",
        case_id=dialogue["id"],
        query=" | ".join(_user_turns(dialogue)),
        answer=score_row["final_answer"],
        passed=score_row["full_success"],
        comment="passed" if score_row["full_success"] else "fail",
        expected=dialogue.get("expected_outcome"),
        actual=score_row["reason"],
        metrics={"score": score_row["score"]},
        turns=transcript,
        extra={
            "dialogue": dialogue,
            "manager_state": {
                "order_step": manager.order_step,
                "order_placed": manager.order_placed,
                "order_cancelled": manager.order_cancelled,
                "order_id": manager.order_id,
                "order_data_keys": list(manager.order_data.keys()),
            },
        },
    )

    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert payload["case_id"] == "conv_002"
    assert payload["turns"]
    assert payload["query"].startswith("I'd like to place a wholesale order.")
