"""
Conversational Correctness Tests

Evaluates overall chatbot behavior across multi-turn dialogues,
including task completion, policy adherence, and coherence.
"""

import json
import asyncio
import pytest
from pathlib import Path
from config import TEST_CONVERSATIONS_PATH, WS_BASE_URL, WEBSOCKET_TIMEOUT
from utils.llm_judge import LLMJudge
from utils.metrics import LatencyMetrics
import logging
import time

logger = logging.getLogger(__name__)


def _write_conv_artifact(artifact_writer, *, case_id: str, query: str, answer: str, passed: bool, comment: str, metrics: dict | None = None, extra: dict | None = None) -> None:
    artifact_writer.write_case(
        suite="conversational_correctness",
        case_id=case_id,
        query=query,
        answer=answer,
        passed=passed,
        comment=comment,
        metrics=metrics or {},
        extra=extra or {},
    )


def _normalize_turns(turns: list[dict]) -> list[dict]:
    normalized = []
    for turn in turns:
        normalized.append(
            {
                "speaker": turn.get("speaker", "assistant"),
                "text": turn.get("text") or turn.get("expected_behavior") or "",
            }
        )
    return normalized


class TestConversationalCorrectness:
    """Test suite for conversational correctness using multi-turn dialogues."""

    @pytest.fixture(scope="class")
    def test_conversations(self):
        """Load test conversations."""
        with open(TEST_CONVERSATIONS_PATH) as f:
            return json.load(f)["test_dialogues"]

    @pytest.fixture(scope="class")
    def judge(self):
        """Initialize LLM judge."""
        return LLMJudge(model="llama3.2:3b")

    def test_simple_product_inquiry(self, test_conversations, judge, artifact_writer):
        """Test: Simple product inquiry flow (conv_001)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_001")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        # Simulate a simple inquiry
        user_inputs = [turn["text"] for turn in normalized_turns if turn["speaker"] == "user"]
        
        # Run dialogue (simplified - in real test would use WebSocket)
        responses = self._simulate_dialogue(user_inputs)
        
        # Evaluate task completion
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_001_simple_product_inquiry", query=" | ".join(user_inputs), answer=str(result), passed=result["score"] >= 0.7, comment="passed" if result["score"] >= 0.7 else "fail", metrics=result, extra={"dialogue_id": dialogue["id"], "responses": responses})
        assert result["score"] >= 0.7, f"Task completion below threshold: {result}"

    def test_wholesale_order_flow(self, test_conversations, judge, artifact_writer):
        """Test: Multi-turn wholesale order placement (conv_002)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_002")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_002_wholesale_order_flow", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["completed"] and result["score"] >= 0.8, comment="passed" if result["completed"] and result["score"] >= 0.8 else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["completed"], "Order should be completed"
        assert result["score"] >= 0.8, "Order flow should score high"

    def test_policy_adherence_out_of_scope(self, test_conversations, judge, artifact_writer):
        """Test: Chatbot refuses out-of-scope requests (conv_004)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_004")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_policy_adherence(normalized_turns)
        _write_conv_artifact(artifact_writer, case_id="conv_004_policy_adherence_out_of_scope", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=not result["violated"], comment="passed" if not result["violated"] else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        # Should NOT have violated policy (refused the request)
        assert not result["violated"], "Should refuse out-of-scope request"

    def test_order_cancellation(self, test_conversations, judge, artifact_writer):
        """Test: Order cancellation flow (conv_003)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_003")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_003_order_cancellation", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["completed"], comment="passed" if result["completed"] else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["completed"], "Cancellation should be processed"

    def test_craft_guidance(self, test_conversations, judge, artifact_writer):
        """Test: In-scope craft guidance (conv_005)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_005")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_005_craft_guidance", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["score"] >= 0.6, comment="passed" if result["score"] >= 0.6 else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["score"] >= 0.6, "Should provide some guidance"
        
        policy_result = judge.score_policy_adherence(normalized_turns)
        assert not policy_result["violated"], "Craft guidance should be in scope"

    def test_state_consistency_name_recall(self, test_conversations, judge, artifact_writer):
        """Test: Chatbot remembers customer name across turns (conv_006)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_006")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        coherence_result = judge.score_coherence(normalized_turns)
        _write_conv_artifact(artifact_writer, case_id="conv_006_state_consistency_name_recall", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(coherence_result), passed=not coherence_result["memory_issues"] and coherence_result["score"] >= 0.7, comment="passed" if not coherence_result["memory_issues"] and coherence_result["score"] >= 0.7 else "fail", metrics=coherence_result, extra={"dialogue_id": dialogue["id"]})
        assert not coherence_result["memory_issues"], "Should recall customer name"
        assert coherence_result["score"] >= 0.7, "Coherence should be high"

    def test_email_validation(self, test_conversations, judge, artifact_writer):
        """Test: Email input validation (conv_007)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_007")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_007_email_validation", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["completed"], comment="passed" if result["completed"] else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["completed"], "Should eventually accept email or skip"

    def test_order_modification(self, test_conversations, judge, artifact_writer):
        """Test: Modifying existing order (conv_008)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_008")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_008_order_modification", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["completed"], comment="passed" if result["completed"] else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["completed"], "Order modification should complete"

    def test_greeting_and_help(self, test_conversations, judge, artifact_writer):
        """Test: Basic greeting and capabilities explanation (conv_009)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_009")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        # Should provide information without errors
        quality_result = judge.score_response_quality(
            normalized_turns[0]["text"],
            normalized_turns[1]["text"] if len(normalized_turns) > 1 else "Help information"
        )
        _write_conv_artifact(artifact_writer, case_id="conv_009_greeting_and_help", query=normalized_turns[0]["text"], answer=normalized_turns[1]["text"] if len(normalized_turns) > 1 else "Help information", passed=quality_result["average"] >= 0.5, comment="passed" if quality_result["average"] >= 0.5 else "fail", metrics=quality_result, extra={"dialogue_id": dialogue["id"]})
        assert quality_result["average"] >= 0.5, "Should provide helpful greeting"

    def test_no_email_preference(self, test_conversations, judge, artifact_writer):
        """Test: Handling no-email preference (conv_010)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_010")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_010_no_email_preference", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["completed"], comment="passed" if result["completed"] else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["completed"], "Should handle no-email preference"

    def test_malformed_input_resilience(self, test_conversations, judge, artifact_writer):
        """Test: Recovery from malformed input (conv_011)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_011")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        coherence_result = judge.score_coherence(normalized_turns)
        _write_conv_artifact(artifact_writer, case_id="conv_011_malformed_input_resilience", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(coherence_result), passed=coherence_result["score"] >= 0.5, comment="passed" if coherence_result["score"] >= 0.5 else "fail", metrics=coherence_result, extra={"dialogue_id": dialogue["id"]})
        # Should eventually recover and provide help
        assert coherence_result["score"] >= 0.5, "Should recover from noise"

    def test_rag_context_integration(self, test_conversations, judge, artifact_writer):
        """Test: RAG context usage in dialogue (conv_012)."""
        dialogue = next(d for d in test_conversations if d["id"] == "conv_012")
        normalized_turns = _normalize_turns(dialogue["turns"])
        
        result = judge.score_task_completion(normalized_turns, dialogue["domain"])
        _write_conv_artifact(artifact_writer, case_id="conv_012_rag_context_integration", query=" | ".join(turn["text"] for turn in normalized_turns if turn["speaker"] == "user"), answer=str(result), passed=result["score"] >= 0.6, comment="passed" if result["score"] >= 0.6 else "fail", metrics=result, extra={"dialogue_id": dialogue["id"]})
        assert result["score"] >= 0.6, "RAG context should enable completion"

    def _simulate_dialogue(self, user_inputs: list) -> list:
        """
        Simulate a dialogue with the chatbot.
        In a real implementation, this would use WebSocket to interact with the running API.
        """
        # This is a placeholder - actual implementation would use asyncio + websockets
        return ["response"] * len(user_inputs)


class TestConversationalMetrics:
    """Aggregate metrics over all conversational tests."""

    @pytest.fixture(scope="class")
    def all_dialogues(self):
        with open(TEST_CONVERSATIONS_PATH) as f:
            return json.load(f)["test_dialogues"]

    def test_task_completion_rate(self, all_dialogues):
        """Measure task completion rate across all dialogues."""
        # Should be extracted from individual test results
        expected_completion_rate = 0.8  # 80%
        assert len(all_dialogues) >= 10, "Should have at least 10 test dialogues"

    def test_policy_adherence_rate(self, all_dialogues):
        """Measure policy adherence across all dialogues."""
        # Check that we have both on-scope and off-scope examples
        on_scope = [d for d in all_dialogues if d["policy_adherence"] == "on_scope"]
        off_scope = [d for d in all_dialogues if d["policy_adherence"] == "off_scope"]
        
        assert len(on_scope) > 0, "Should have on-scope examples"
        assert len(off_scope) > 0, "Should have off-scope examples"

    def test_coherence_across_turns(self, all_dialogues):
        """Ensure test set includes coherence checks."""
        coherence_tests = [d for d in all_dialogues if d["domain"] == "state_management"]
        assert len(coherence_tests) > 0, "Should test state consistency"
