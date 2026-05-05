import os
from pathlib import Path

# API Configuration
API_HOST = os.getenv("ARTCRAFT_API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("ARTCRAFT_API_PORT", "8000"))
API_BASE_URL = f"http://{API_HOST}:{API_PORT}"
WS_BASE_URL = f"ws://{API_HOST}:{API_PORT}"

# Performance thresholds
LATENCY_THRESHOLDS = {
    "time_to_first_token_ms": 2000,  # 2 seconds
    "end_to_end_ms": 10000,  # 10 seconds
    "inter_token_ms": 100,  # 100ms average
}

THROUGHPUT_THRESHOLDS = {
    "max_concurrent_users": 5,
    "acceptable_latency_increase": 1.5,  # 1.5x slowdown acceptable
}

# Benchmark settings
LATENCY_TRIALS = 30
CONCURRENCY_STEP = 2
MAX_CONCURRENCY = 10
MESSAGES_PER_USER = 3

# LLM settings
JUDGE_MODEL = os.getenv("ARTCRAFT_OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://localhost:11434")

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
TESTS_DIR = BASE_DIR / "tests"

# Ensure results directory exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Test data paths
TEST_CONVERSATIONS_PATH = DATA_DIR / "test_conversations.json"
RAG_GROUND_TRUTH_PATH = DATA_DIR / "rag_ground_truth.json"
TOOL_INVOCATION_PATH = DATA_DIR / "tool_invocation_cases.json"

# Timeouts
WEBSOCKET_TIMEOUT = 30
HTTP_TIMEOUT = 30

# Evaluation settings
RAG_EVALUATION_ENABLED = True
CRM_EVALUATION_ENABLED = True
TOOL_EVALUATION_ENABLED = True
PERFORMANCE_EVALUATION_ENABLED = True
