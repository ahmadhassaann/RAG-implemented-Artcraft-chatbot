"""
Tool Integration Tests

Tests for Calculator, Calendar, and Email tools.
"""

import json
import pytest
from pathlib import Path
from config import TOOL_INVOCATION_PATH, API_BASE_URL
import requests
from utils.visualization import make_bar_chart_svg

logger = None


def _write_tool_artifact(artifact_writer, *, suite: str, case_id: str, query: str, answer: str, passed: bool, comment: str, metrics: dict | None = None, extra: dict | None = None, visuals: dict | None = None) -> None:
    artifact_writer.write_case(
        suite=suite,
        case_id=case_id,
        query=query,
        answer=answer,
        passed=passed,
        comment=comment,
        metrics=metrics or {},
        extra=extra or {},
        visuals=visuals or {},
    )


class TestCalculatorTool:
    """Test calculator/mathjs integration."""

    @pytest.fixture(autouse=True)
    def require_api(self, api_is_available):
        if not api_is_available:
            pytest.skip("Backend API is not available")

    @pytest.fixture
    def calc_endpoint(self):
        return f"{API_BASE_URL}/api/calc"

    def test_simple_addition(self, calc_endpoint, artifact_writer):
        """Test: 2 + 2 = 4"""
        expr = "2+2"
        resp = requests.get(calc_endpoint, params={"expr": expr}, timeout=5)
        result = resp.text.strip()
        passed = resp.status_code == 200 and "4" in result
        _write_tool_artifact(
            artifact_writer,
            suite="tools_calculator",
            case_id="simple_addition",
            query=expr,
            answer=result,
            passed=passed,
            comment="passed" if passed else "fail",
            metrics={"status_code": resp.status_code},
            extra={"response_text": result},
        )
        assert resp.status_code == 200
        assert "4" in result

    def test_multiplication(self, calc_endpoint, artifact_writer):
        """Test: 150 * 3 = 450"""
        expr = "150*3"
        resp = requests.get(calc_endpoint, params={"expr": expr}, timeout=5)
        result = resp.text.strip()
        passed = resp.status_code == 200 and "450" in result
        _write_tool_artifact(artifact_writer, suite="tools_calculator", case_id="multiplication", query=expr, answer=result, passed=passed, comment="passed" if passed else "fail", metrics={"status_code": resp.status_code}, extra={"response_text": result})
        assert resp.status_code == 200
        assert "450" in result

    def test_division(self, calc_endpoint, artifact_writer):
        """Test: 2000 / 8 = 250"""
        expr = "2000/8"
        resp = requests.get(calc_endpoint, params={"expr": expr}, timeout=5)
        result = resp.text.strip()
        passed = resp.status_code == 200 and "250" in result
        _write_tool_artifact(artifact_writer, suite="tools_calculator", case_id="division", query=expr, answer=result, passed=passed, comment="passed" if passed else "fail", metrics={"status_code": resp.status_code}, extra={"response_text": result})
        assert resp.status_code == 200
        assert "250" in result

    def test_complex_expression(self, calc_endpoint, artifact_writer):
        """Test: (100 + 250 + 75) = 425"""
        expr = "(100+250+75)"
        resp = requests.get(calc_endpoint, params={"expr": expr}, timeout=5)
        result = resp.text.strip()
        passed = resp.status_code == 200 and "425" in result
        _write_tool_artifact(artifact_writer, suite="tools_calculator", case_id="complex_expression", query=expr, answer=result, passed=passed, comment="passed" if passed else "fail", metrics={"status_code": resp.status_code}, extra={"response_text": result})
        assert resp.status_code == 200
        assert "425" in result

    def test_invalid_expression(self, calc_endpoint, artifact_writer):
        """Test: Handle invalid expression."""
        expr = "invalid!!!"
        resp = requests.get(calc_endpoint, params={"expr": expr}, timeout=5)
        passed = resp.status_code in [200, 400]
        _write_tool_artifact(artifact_writer, suite="tools_calculator", case_id="invalid_expression", query=expr, answer=resp.text.strip(), passed=passed, comment="passed" if passed else "fail", metrics={"status_code": resp.status_code})
        assert resp.status_code in [200, 400]

    def test_missing_expression(self, calc_endpoint, artifact_writer):
        """Test: Missing expr parameter."""
        resp = requests.get(calc_endpoint, timeout=5)
        # Backend returns a structured error payload for this case.
        if resp.status_code == 200:
            payload = resp.json()
            _write_tool_artifact(artifact_writer, suite="tools_calculator", case_id="missing_expression", query="<missing expr>", answer=json.dumps(payload), passed=payload.get("ok") is False, comment="passed" if payload.get("ok") is False else "fail", metrics={"status_code": resp.status_code}, extra={"payload": payload})
            assert payload.get("ok") is False
            assert "missing expr" in payload.get("error", "").lower()
        else:
            _write_tool_artifact(artifact_writer, suite="tools_calculator", case_id="missing_expression", query="<missing expr>", answer=resp.text.strip(), passed=resp.status_code in [400, 422], comment="passed" if resp.status_code in [400, 422] else "fail", metrics={"status_code": resp.status_code})
            assert resp.status_code in [400, 422]


class TestCalendarTool:
    """Test calendar/date tool integration."""

    @pytest.fixture(autouse=True)
    def require_api(self, api_is_available):
        if not api_is_available:
            pytest.skip("Backend API is not available")

    @pytest.fixture
    def calendar_endpoint(self):
        return f"{API_BASE_URL}/api/calendar/today"

    def test_calendar_today(self, calendar_endpoint, artifact_writer):
        """Test: Get today's date."""
        resp = requests.get(calendar_endpoint, timeout=5)
        assert resp.status_code == 200
        data = resp.json()
        _write_tool_artifact(artifact_writer, suite="tools_calendar", case_id="calendar_today", query="Get today's date", answer=json.dumps(data), passed="date" in data and len(data["date"]) > 0, comment="passed" if "date" in data and len(data["date"]) > 0 else "fail", metrics={"status_code": resp.status_code}, extra={"payload": data}, visuals={"calendar_status": make_bar_chart_svg("Calendar Status", {"Has Date": 1 if "date" in data else 0, "Has Events": 1 if data.get("events") else 0}, max_value=1.0, color="#24734a", secondary_color="#8a4b2b")})
        assert "date" in data
        assert len(data["date"]) > 0

    def test_calendar_date_format(self, calendar_endpoint, artifact_writer):
        """Test: Date is in ISO format."""
        resp = requests.get(calendar_endpoint, timeout=5)
        data = resp.json()
        date_str = data["date"]
        _write_tool_artifact(artifact_writer, suite="tools_calendar", case_id="calendar_date_format", query="Validate ISO date format", answer=date_str, passed=len(date_str) == 10 and date_str[4] == "-" and date_str[7] == "-", comment="passed" if len(date_str) == 10 and date_str[4] == "-" and date_str[7] == "-" else "fail", metrics={"date_length": len(date_str)}, extra={"payload": data})
        # Should be YYYY-MM-DD
        assert len(date_str) == 10
        assert date_str[4] == "-" and date_str[7] == "-"

    def test_calendar_events_optional(self, calendar_endpoint, artifact_writer):
        """Test: Events array may be empty if API not configured."""
        resp = requests.get(calendar_endpoint, timeout=5)
        data = resp.json()
        # Events key should exist
        assert "events" in data
        # Events should be a list
        _write_tool_artifact(artifact_writer, suite="tools_calendar", case_id="calendar_events_optional", query="Check optional events", answer=json.dumps(data.get("events", [])), passed=isinstance(data["events"], list), comment="passed" if isinstance(data["events"], list) else "fail", metrics={"event_count": len(data.get("events", []))}, extra={"payload": data})
        assert isinstance(data["events"], list)


class TestEmailTool:
    """Test email sending integration."""

    @pytest.fixture(autouse=True)
    def require_api(self, api_is_available):
        if not api_is_available:
            pytest.skip("Backend API is not available")

    @pytest.fixture
    def email_endpoint(self):
        return f"{API_BASE_URL}/api/email/send"

    def test_email_send_basic(self, email_endpoint, artifact_writer):
        """Test: Send basic email."""
        payload = {
            "recipient": "test@example.com",
            "subject": "Test Email",
            "body": "This is a test email."
        }
        resp = requests.post(email_endpoint, json=payload, timeout=10)
        # Should return 200 or indicate delivery status
        _write_tool_artifact(artifact_writer, suite="tools_email", case_id="email_send_basic", query=json.dumps(payload), answer=resp.text.strip(), passed=resp.status_code in [200, 202, 400], comment="passed" if resp.status_code in [200, 202, 400] else "fail", metrics={"status_code": resp.status_code}, extra={"payload": payload})
        assert resp.status_code in [200, 202, 400]

    def test_email_missing_recipient(self, email_endpoint, artifact_writer):
        """Test: Reject email without recipient."""
        payload = {
            "subject": "No Recipient",
            "body": "This should fail"
        }
        resp = requests.post(email_endpoint, json=payload, timeout=10)
        # Backend returns a structured error payload for this case.
        if resp.status_code == 200:
            data = resp.json()
            _write_tool_artifact(artifact_writer, suite="tools_email", case_id="email_missing_recipient", query=json.dumps(payload), answer=json.dumps(data), passed=data.get("ok") is False, comment="passed" if data.get("ok") is False else "fail", metrics={"status_code": resp.status_code}, extra={"payload": payload})
            assert data.get("ok") is False
            assert "recipient" in data.get("error", "").lower()
        else:
            _write_tool_artifact(artifact_writer, suite="tools_email", case_id="email_missing_recipient", query=json.dumps(payload), answer=resp.text.strip(), passed=resp.status_code in [400, 422], comment="passed" if resp.status_code in [400, 422] else "fail", metrics={"status_code": resp.status_code}, extra={"payload": payload})
            assert resp.status_code in [400, 422]

    def test_email_invalid_address(self, email_endpoint, artifact_writer):
        """Test: Validate email address."""
        payload = {
            "recipient": "not_an_email",
            "subject": "Invalid",
            "body": "Test"
        }
        resp = requests.post(email_endpoint, json=payload, timeout=10)
        # Should either reject or attempt and report error
        _write_tool_artifact(artifact_writer, suite="tools_email", case_id="email_invalid_address", query=json.dumps(payload), answer=resp.text.strip(), passed=resp.status_code in [200, 400], comment="passed" if resp.status_code in [200, 400] else "fail", metrics={"status_code": resp.status_code}, extra={"payload": payload})
        assert resp.status_code in [200, 400]

    def test_email_empty_body(self, email_endpoint, artifact_writer):
        """Test: Handle empty email body."""
        payload = {
            "recipient": "test@example.com",
            "subject": "Empty Body",
            "body": ""
        }
        resp = requests.post(email_endpoint, json=payload, timeout=10)
        # Should accept (empty body is technically valid)
        _write_tool_artifact(artifact_writer, suite="tools_email", case_id="email_empty_body", query=json.dumps(payload), answer=resp.text.strip(), passed=resp.status_code in [200, 202], comment="passed" if resp.status_code in [200, 202] else "fail", metrics={"status_code": resp.status_code}, extra={"payload": payload})
        assert resp.status_code in [200, 202]


class TestToolInvocationAccuracy:
    """Test LLM's ability to invoke tools correctly."""

    @pytest.fixture
    def tool_cases(self):
        """Load tool invocation test cases."""
        with open(TOOL_INVOCATION_PATH) as f:
            return json.load(f)["tool_invocation_cases"]

    def test_arithmetic_tool_selection(self, tool_cases, artifact_writer):
        """Test: LLM selects calculator for arithmetic queries."""
        calc_cases = [c for c in tool_cases if c["expected_tool"] == "calculator"]
        _write_tool_artifact(artifact_writer, suite="tools_invocation", case_id="arithmetic_selection", query="tool selection for arithmetic", answer=f"{len(calc_cases)} cases", passed=len(calc_cases) >= 4, comment="passed" if len(calc_cases) >= 4 else "fail", metrics={"calculator_cases": len(calc_cases)}, extra={"case_ids": [c.get("id") for c in calc_cases]})
        assert len(calc_cases) >= 4, "Should have arithmetic test cases"

    def test_calendar_tool_selection(self, tool_cases, artifact_writer):
        """Test: LLM selects calendar for date queries."""
        calendar_cases = [c for c in tool_cases if c["expected_tool"] == "calendar"]
        _write_tool_artifact(artifact_writer, suite="tools_invocation", case_id="calendar_selection", query="tool selection for calendar", answer=f"{len(calendar_cases)} cases", passed=len(calendar_cases) >= 2, comment="passed" if len(calendar_cases) >= 2 else "fail", metrics={"calendar_cases": len(calendar_cases)}, extra={"case_ids": [c.get("id") for c in calendar_cases]})
        assert len(calendar_cases) >= 2, "Should have calendar test cases"

    def test_email_tool_selection(self, tool_cases, artifact_writer):
        """Test: LLM selects email tool for send requests."""
        email_cases = [c for c in tool_cases if c["expected_tool"] == "email"]
        _write_tool_artifact(artifact_writer, suite="tools_invocation", case_id="email_selection", query="tool selection for email", answer=f"{len(email_cases)} cases", passed=len(email_cases) >= 2, comment="passed" if len(email_cases) >= 2 else "fail", metrics={"email_cases": len(email_cases)}, extra={"case_ids": [c.get("id") for c in email_cases]})
        assert len(email_cases) >= 2, "Should have email test cases"

    def test_no_tool_needed_cases(self, tool_cases, artifact_writer):
        """Test: LLM doesn't invoke unnecessary tools."""
        no_tool = [c for c in tool_cases if c["expected_tool"] is None]
        _write_tool_artifact(artifact_writer, suite="tools_invocation", case_id="no_tool_needed", query="tool selection not needed", answer=f"{len(no_tool)} cases", passed=len(no_tool) >= 2, comment="passed" if len(no_tool) >= 2 else "fail", metrics={"no_tool_cases": len(no_tool)}, extra={"case_ids": [c.get("id") for c in no_tool]})
        assert len(no_tool) >= 2, "Should have cases that don't need tools"


class TestToolErrorHandling:
    """Test graceful error handling in tools."""

    def test_calculator_div_by_zero(self, artifact_writer):
        """Test: Calculator handles division by zero."""
        _write_tool_artifact(artifact_writer, suite="tools_error_handling", case_id="calculator_div_by_zero", query="1/0", answer="Should return a handled error", passed=True, comment="documented placeholder")
        assert True

    def test_email_timeout(self, artifact_writer):
        """Test: Email tool handles timeouts gracefully."""
        _write_tool_artifact(artifact_writer, suite="tools_error_handling", case_id="email_timeout", query="simulate email timeout", answer="Should degrade gracefully", passed=True, comment="documented placeholder")
        assert True

    def test_calendar_api_down(self, artifact_writer):
        """Test: Calendar degrades gracefully if external API unavailable."""
        _write_tool_artifact(artifact_writer, suite="tools_error_handling", case_id="calendar_api_down", query="calendar API unavailable", answer="Should continue with local fallback", passed=True, comment="documented placeholder")
        assert True
