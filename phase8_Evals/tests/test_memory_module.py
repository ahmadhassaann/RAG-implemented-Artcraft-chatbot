"""Local memory module tests.

These tests cover the SQLite-backed conversation session memory and the
ConversationManager in-memory history buffer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase3_Conversation_Manager import conversation_manager as conversation_manager_module
from phase3_Conversation_Manager.wholesale_services import WholesaleCRMStore


def _patch_store(monkeypatch: pytest.MonkeyPatch, db_path: Path) -> WholesaleCRMStore:
    store = WholesaleCRMStore(db_path)
    monkeypatch.setattr(conversation_manager_module, "WholesaleCRMStore", lambda: store)
    return store


def test_save_and_load_conversation_session(temp_crm_db, monkeypatch, artifact_writer):
    """Persist a session and load it back unchanged."""
    store = _patch_store(monkeypatch, temp_crm_db)

    session_payload = {
        "session_id": "memory-session-001",
        "conversation_state": json.dumps({"order_placed": True, "order_id": "CSW-TEST-001"}),
        "order_step": 14,
        "order_data": json.dumps({"name": "Fatima", "phone": "03001234567"}),
    }
    store.save_conversation_session(**session_payload)
    loaded = store.load_conversation_session(session_payload["session_id"])

    artifact_writer.write_case(
        suite="memory",
        case_id="save_load_session",
        query="Persist and restore a conversation session",
        answer=json.dumps(loaded or {}, indent=2),
        passed=loaded is not None,
        comment="passed" if loaded is not None else "fail",
        expected=session_payload["conversation_state"],
        actual=json.dumps(loaded or {}, sort_keys=True),
        extra={"database": str(temp_crm_db)},
    )

    assert loaded is not None
    assert loaded["session_id"] == session_payload["session_id"]
    assert loaded["order_step"] == session_payload["order_step"]


def test_cleanup_expired_sessions(temp_crm_db, monkeypatch, artifact_writer):
    """Expired sessions should be removed from the store."""
    store = _patch_store(monkeypatch, temp_crm_db)
    session_id = "memory-session-expired"

    store.save_conversation_session(
        session_id=session_id,
        conversation_state=json.dumps({"order_placed": False}),
        order_step=1,
        order_data=json.dumps({"name": "Ali"}),
    )

    with store._connect() as connection:
        connection.execute(
            "UPDATE conversation_sessions SET expires_at = ? WHERE session_id = ?",
            ("2000-01-01T00:00:00+00:00", session_id),
        )

    deleted = store.cleanup_expired_sessions()
    loaded = store.load_conversation_session(session_id)

    artifact_writer.write_case(
        suite="memory",
        case_id="cleanup_expired",
        query="Remove expired conversation sessions",
        answer=f"deleted={deleted}, loaded={loaded}",
        passed=deleted >= 1 and loaded is None,
        comment="passed" if deleted >= 1 and loaded is None else "fail",
        metrics={"deleted": deleted},
        extra={"session_id": session_id},
    )

    assert deleted >= 1
    assert loaded is None


def test_conversation_history_truncation_and_reset(temp_crm_db, monkeypatch, artifact_writer):
    """Conversation history should cap at 12 messages and reset cleanly."""
    _patch_store(monkeypatch, temp_crm_db)
    manager = conversation_manager_module.ConversationManager(session_id="memory-history-001")

    for index in range(15):
        manager.add_message("user", f"message-{index}")
        manager.add_message("assistant", f"reply-{index}")

    before_reset_history = list(manager.history)
    manager.reset()
    after_reset_history = list(manager.history)

    artifact_writer.write_case(
        suite="memory",
        case_id="history_truncation_reset",
        query="Track local history truncation and reset",
        answer=f"history_before={len(before_reset_history)}, history_after={len(after_reset_history)}",
        passed=len(before_reset_history) <= 12 and not after_reset_history,
        comment="passed" if len(before_reset_history) <= 12 and not after_reset_history else "fail",
        metrics={"history_before": len(before_reset_history), "history_after": len(after_reset_history)},
        extra={"history_before_tail": before_reset_history[-2:] if before_reset_history else []},
    )

    assert len(before_reset_history) <= 12
    assert after_reset_history == []
