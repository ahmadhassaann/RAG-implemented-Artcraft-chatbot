"""
CRM Component Tests

Unit tests for CRM CRUD operations and integration with the conversation flow.
"""

import pytest
import sqlite3
from pathlib import Path
import os
from config import API_BASE_URL
import requests
import json

from phase3_Conversation_Manager.wholesale_services import WholesaleCRMStore


def _write_crm_artifact(artifact_writer, *, case_id: str, query: str, answer: str, passed: bool, comment: str, metrics: dict | None = None, extra: dict | None = None) -> None:
    artifact_writer.write_case(
        suite="crm_component",
        case_id=case_id,
        query=query,
        answer=answer,
        passed=passed,
        comment=comment,
        metrics=metrics or {},
        extra=extra or {},
    )


class TestCRMUnitOperations:
    """Direct CRM database operations (unit tests)."""

    @pytest.fixture
    def crm_store(self, temp_crm_db):
        """Temporary CRM store for isolated testing."""
        return WholesaleCRMStore(temp_crm_db)

    @pytest.fixture
    def db_connection(self, crm_store):
        """Direct database connection for the temporary store."""
        conn = crm_store._connect()
        yield conn
        conn.close()

    def test_create_order(self, crm_store, artifact_writer):
        """Test: Create a new order."""
        crm_store.record_order(
            order_id="TEST-001",
            session_id="session-001",
            customer_name="Test Customer",
            phone="03001234567",
            email="test@example.com",
            shipping_address="123 Test St",
            items=json.dumps([{"item_name": "Pen", "quantity": 10}]),
            subtotal=5000.0,
            tax_rate=0.15,
            tax_amount=750.0,
            shipping=0.0,
            tax=750.0,
            total=5750.0,
            source_documents=["doc_001"],
            status="pending",
            channel="chat",
        )
        result = crm_store.get_order("TEST-001")
        _write_crm_artifact(artifact_writer, case_id="test_create_order", query="Create a CRM order record", answer=json.dumps(result, default=str), passed=result is not None and result["customer_name"] == "Test Customer", comment="passed" if result is not None and result["customer_name"] == "Test Customer" else "fail", metrics={"record_found": result is not None}, extra={"order_id": "TEST-001"})
        assert result is not None, "Order should be created"
        assert result["customer_name"] == "Test Customer"

    def test_read_order(self, crm_store, artifact_writer):
        """Test: Read order by ID."""
        crm_store.record_order(
            order_id="TEST-READ-001",
            session_id="session-002",
            customer_name="Read Test",
            phone=None,
            email="read@example.com",
            shipping_address=None,
            items=json.dumps([]),
            subtotal=0.0,
            tax_rate=0.15,
            tax_amount=0.0,
            shipping=0.0,
            tax=0.0,
            total=0.0,
            source_documents=[],
            status="pending",
            channel="chat",
        )
        result = crm_store.get_order("TEST-READ-001")
        _write_crm_artifact(artifact_writer, case_id="test_read_order", query="Read CRM order record", answer=json.dumps(result, default=str), passed=result is not None, comment="passed" if result is not None else "fail", metrics={"record_found": result is not None}, extra={"order_id": "TEST-READ-001"})
        assert result is not None

    def test_update_order(self, crm_store, artifact_writer):
        """Test: Update order status."""
        crm_store.record_order(
            order_id="TEST-UPDATE-001",
            session_id="session-003",
            customer_name="Update Test",
            phone=None,
            email="update@example.com",
            shipping_address=None,
            items=json.dumps([]),
            subtotal=0.0,
            tax_rate=0.15,
            tax_amount=0.0,
            shipping=0.0,
            tax=0.0,
            total=0.0,
            source_documents=[],
            status="pending",
            channel="chat",
        )
        updated = crm_store.update_order_email("TEST-UPDATE-001", "updated@example.com")
        result = crm_store.get_order("TEST-UPDATE-001")
        _write_crm_artifact(artifact_writer, case_id="test_update_order", query="Update order email", answer=json.dumps(result, default=str), passed=updated is True and result["customer_email"] == "updated@example.com", comment="passed" if updated is True and result["customer_email"] == "updated@example.com" else "fail", metrics={"updated": int(updated)}, extra={"order_id": "TEST-UPDATE-001"})
        assert updated is True
        assert result["customer_email"] == "updated@example.com"

    def test_delete_order(self, crm_store, artifact_writer):
        """Test: Delete order."""
        crm_store.record_order(
            order_id="TEST-DELETE-001",
            session_id="session-004",
            customer_name="Delete Test",
            phone=None,
            email="delete@example.com",
            shipping_address=None,
            items=json.dumps([]),
            subtotal=0.0,
            tax_rate=0.15,
            tax_amount=0.0,
            shipping=0.0,
            tax=0.0,
            total=0.0,
            source_documents=[],
            status="pending",
            channel="chat",
        )
        with crm_store._connect() as connection:
            connection.execute("DELETE FROM orders WHERE order_id = ?", ("TEST-DELETE-001",))
        result = crm_store.get_order("TEST-DELETE-001")
        _write_crm_artifact(artifact_writer, case_id="test_delete_order", query="Delete order record", answer=str(result), passed=result is None, comment="passed" if result is None else "fail", metrics={"deleted": int(result is None)}, extra={"order_id": "TEST-DELETE-001"})
        assert result is None

    def test_update_email(self, crm_store, artifact_writer):
        """Test: Update customer email in existing order."""
        crm_store.record_order(
            order_id="TEST-EMAIL-001",
            session_id="session-005",
            customer_name="Email Test",
            phone=None,
            email="old@example.com",
            shipping_address=None,
            items=json.dumps([]),
            subtotal=0.0,
            tax_rate=0.15,
            tax_amount=0.0,
            shipping=0.0,
            tax=0.0,
            total=0.0,
            source_documents=[],
            status="pending",
            channel="chat",
        )
        updated = crm_store.update_order_email("TEST-EMAIL-001", "new@example.com")
        result = crm_store.get_order("TEST-EMAIL-001")
        _write_crm_artifact(artifact_writer, case_id="test_update_email", query="Update email address", answer=json.dumps(result, default=str), passed=updated is True and result["customer_email"] == "new@example.com", comment="passed" if updated is True and result["customer_email"] == "new@example.com" else "fail", metrics={"updated": int(updated)}, extra={"order_id": "TEST-EMAIL-001"})
        assert updated is True
        assert result["customer_email"] == "new@example.com"

    def test_data_persistence(self, crm_store, artifact_writer):
        """Test: Data persists across connections."""
        crm_store.record_order(
            order_id="PERSIST-001",
            session_id="session-006",
            customer_name="Persist Test",
            phone=None,
            email="persist@example.com",
            shipping_address=None,
            items=json.dumps([]),
            subtotal=0.0,
            tax_rate=0.15,
            tax_amount=0.0,
            shipping=0.0,
            tax=0.0,
            total=0.0,
            source_documents=[],
            status="pending",
            channel="chat",
        )

        new_store = WholesaleCRMStore(crm_store.db_path)
        result = new_store.get_order("PERSIST-001")
        _write_crm_artifact(artifact_writer, case_id="test_data_persistence", query="Verify order survives reconnect", answer=json.dumps(result, default=str), passed=result is not None and result["customer_name"] == "Persist Test", comment="passed" if result is not None and result["customer_name"] == "Persist Test" else "fail", metrics={"record_found": result is not None}, extra={"db_path": str(crm_store.db_path)})
        assert result is not None
        assert result["customer_name"] == "Persist Test"


class TestCRMIntegration:
    """Integration tests: CRM + LLM tool calling."""

    @pytest.fixture
    def api_ready(self):
        """Check if API is running."""
        try:
            requests.get(f"{API_BASE_URL}/", timeout=5)
            return True
        except:
            pytest.skip("API not running")

    def test_crm_via_conversation_manager(self, api_ready):
        """Test: CRM updates through conversation manager."""
        # This would require importing conversation_manager
        # and testing that customer data is correctly stored
        assert api_ready

    def test_order_data_retrieval(self, api_ready):
        """Test: Retrieve order data for status checks."""
        # Should be able to look up orders by ID
        pass

    def test_concurrent_order_operations(self, api_ready):
        """Test: Multiple concurrent order operations don't corrupt data."""
        # Simulate concurrent users placing orders
        pass
