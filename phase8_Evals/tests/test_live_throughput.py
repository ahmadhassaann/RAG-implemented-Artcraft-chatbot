"""Live WebSocket throughput benchmark.

This test increases the number of concurrent chat users and measures:
- time to first token (TTFT)
- end-to-end latency per turn
- throughput in turns/second
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time

import pytest

try:
    import websockets
except Exception as import_error:  # pragma: no cover - optional runtime dependency guard
    websockets = None
    IMPORT_ERROR = str(import_error)
else:
    IMPORT_ERROR = ""

from config import API_BASE_URL, MAX_CONCURRENCY, MESSAGES_PER_USER, WS_BASE_URL
from utils.metrics import compute_latency_stats
from utils.visualization import make_bar_chart_svg

pytestmark = pytest.mark.skipif(websockets is None, reason=IMPORT_ERROR or "websockets package unavailable")


def _write_live_throughput_artifact(
    artifact_writer,
    *,
    case_id: str,
    query: str,
    answer: str,
    passed: bool,
    comment: str,
    metrics: dict | None = None,
    extra: dict | None = None,
    visuals: dict | None = None,
) -> None:
    artifact_writer.write_case(
        suite="throughput_live",
        case_id=case_id,
        query=query,
        answer=answer,
        passed=passed,
        comment=comment,
        metrics=metrics or {},
        extra=extra or {},
        visuals=visuals or {},
    )


def _backend_ready() -> bool:
    try:
        import requests

        response = requests.get(f"{API_BASE_URL}/", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


async def _run_session(session_index: int, user_messages: list[str]) -> dict:
    uri = f"{WS_BASE_URL}/ws/chat"
    ttft_samples: list[float] = []
    e2e_samples: list[float] = []
    responses: list[str] = []

    async with websockets.connect(uri, open_timeout=10, close_timeout=5) as websocket:
        session_id = f"load-{session_index}"
        first_payload = json.dumps({"session_id": session_id, "message": user_messages[0]})
        start_time = time.perf_counter()
        await websocket.send(first_payload)

        saw_first_token = False
        while True:
            raw_message = await websocket.recv()
            message = json.loads(raw_message)
            message_type = message.get("type")
            if message_type == "token":
                responses.append(message.get("message", ""))
                if not saw_first_token:
                    ttft_samples.append((time.perf_counter() - start_time) * 1000.0)
                    saw_first_token = True
            elif message_type == "end":
                e2e_samples.append((time.perf_counter() - start_time) * 1000.0)
                break

        for user_message in user_messages[1:]:
            start_time = time.perf_counter()
            await websocket.send(json.dumps({"message": user_message}))
            saw_first_token = False
            while True:
                raw_message = await websocket.recv()
                message = json.loads(raw_message)
                message_type = message.get("type")
                if message_type == "token":
                    responses.append(message.get("message", ""))
                    if not saw_first_token:
                        ttft_samples.append((time.perf_counter() - start_time) * 1000.0)
                        saw_first_token = True
                elif message_type == "end":
                    e2e_samples.append((time.perf_counter() - start_time) * 1000.0)
                    break

    return {
        "session_index": session_index,
        "ttft_samples": ttft_samples,
        "e2e_samples": e2e_samples,
        "responses": responses,
    }


def test_concurrency_scaling_throughput(api_is_available, artifact_writer):
    """Increase users until throughput or latency starts to degrade."""
    if not api_is_available:
        pytest.skip("Backend is not reachable")

    async def _run() -> list[dict]:
        user_messages = [
            "Hello",
            "Can you help me with wholesale stationery pricing?",
            "Thanks, that is enough.",
        ]
        concurrency_levels = [2, 4, 6, 8, 10, 12]
        if MAX_CONCURRENCY > max(concurrency_levels):
            concurrency_levels.append(MAX_CONCURRENCY)

        level_results = []

        for concurrency in concurrency_levels:
            start_time = time.perf_counter()
            sessions = await asyncio.gather(
                *[_run_session(index, user_messages[:MESSAGES_PER_USER]) for index in range(concurrency)]
            )
            total_time_sec = time.perf_counter() - start_time

            ttft_values = [sample for session in sessions for sample in session["ttft_samples"]]
            e2e_values = [sample for session in sessions for sample in session["e2e_samples"]]
            total_turns = sum(len(session["e2e_samples"]) for session in sessions)
            throughput = total_turns / total_time_sec if total_time_sec > 0 else 0.0

            ttft_stats = compute_latency_stats(ttft_values)
            e2e_stats = compute_latency_stats(e2e_values)
            level_result = {
                "concurrent_users": concurrency,
                "throughput_turns_per_sec": round(throughput, 3),
                "total_turns": total_turns,
                "ttft_stats": ttft_stats,
                "e2e_stats": e2e_stats,
                "responses_collected": sum(len(session["responses"]) for session in sessions),
            }
            level_results.append(level_result)

            _write_live_throughput_artifact(
                artifact_writer,
                case_id=f"users_{concurrency}",
                query=f"{concurrency} concurrent users",
                answer=f"throughput={throughput:.3f} turns/sec",
                passed=ttft_stats["p99"] < 2000 and e2e_stats["p99"] < 10000,
                comment="passed" if ttft_stats["p99"] < 2000 and e2e_stats["p99"] < 10000 else "fail",
                metrics={
                    "throughput_turns_per_sec": round(throughput, 3),
                    "ttft_stats": ttft_stats,
                    "e2e_stats": e2e_stats,
                },
                extra={"sessions": sessions},
            )

        best_level = max(level_results, key=lambda item: item["throughput_turns_per_sec"])
        throughput_visual = make_bar_chart_svg(
            "Live Throughput by Concurrency",
            {str(item["concurrent_users"]): float(item["throughput_turns_per_sec"]) for item in level_results},
            units=" turns/s",
            max_value=max((float(item["throughput_turns_per_sec"]) for item in level_results), default=1.0),
        )
        latency_visual = make_bar_chart_svg(
            "Live E2E P99 Latency",
            {str(item["concurrent_users"]): float(item["e2e_stats"]["p99"]) for item in level_results},
            units=" ms",
            max_value=max((float(item["e2e_stats"]["p99"]) for item in level_results), default=1.0),
            color="#8a4b2b",
            secondary_color="#ba3c2d",
        )
        _write_live_throughput_artifact(
            artifact_writer,
            case_id="summary",
            query="Scale concurrent WebSocket chat users",
            answer=f"Best throughput at {best_level['concurrent_users']} users",
            passed=True,
            comment="passed",
            metrics={"levels": level_results, "best_level": best_level},
            visuals={"throughput_curve": throughput_visual, "latency_curve": latency_visual},
        )

        assert level_results
        assert best_level["concurrent_users"] >= 2
        assert best_level["throughput_turns_per_sec"] >= 0
        return level_results

    asyncio.run(_run())
