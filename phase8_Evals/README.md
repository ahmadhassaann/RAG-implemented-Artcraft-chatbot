# Phase 8: ArtCraft Chatbot Evaluation Suite

## Overview

This directory contains a comprehensive evaluation suite for the ArtCraft Chatbot system (Assignments 1-2). The suite measures:

1. **Conversational Correctness** — task completion, policy adherence, coherence
2. **Component-Level Correctness** — RAG, CRM, and tool integrations
3. **Performance** — latency and throughput under realistic load

All evaluations are automated and reproducible. Running a single command produces a detailed report with metrics, analysis, and recommendations.

## Quick Start

### Prerequisites

- Python 3.10+
- ArtCraft Backend running (`python phase4_Backend/main.py`)
- Ollama with `llama3.2:3b` model installed

### Installation

```bash
cd phase8_Evals
pip install -r requirements.txt
```

### Run Evaluation Suite

```bash
python run_evals.py
```

`run_evals.py` now starts the FastAPI backend automatically if it is not already running, waits for the health check on `/`, runs the full suite, and then shuts the backend down after the run.

Or run specific test suites:

```bash
pytest tests/test_conversational_correctness.py -v
pytest tests/test_rag_component.py -v
pytest tests/test_crm_component.py -v
pytest tests/test_tools.py -v
pytest tests/test_performance_latency.py -v
pytest tests/test_performance_throughput.py -v
```

### Run All Tests with Coverage

```bash
pytest tests/ -v --cov=. --cov-report=html
```

## Directory Structure

```
phase8_Evals/
├── README.md                              # This file
├── requirements.txt                       # Dependencies
├── config.py                              # Configuration (API endpoints, thresholds)
├── run_evals.py                           # Main evaluation runner
├── conftest.py                            # pytest configuration
│
├── data/
│   ├── test_conversations.json            # 12 multi-turn test dialogues
│   ├── rag_ground_truth.json              # 25 queries + relevant document IDs
│   └── tool_invocation_cases.json         # Tool invocation accuracy test cases
│
├── tests/
│   ├── test_conversational_correctness.py # Overall dialogue evaluation
│   ├── test_rag_component.py              # RAG retrieval & context quality
│   ├── test_crm_component.py              # CRM CRUD + integration
│   ├── test_tools.py                      # Calculator, Calendar, Email
│   ├── test_performance_latency.py        # Latency benchmarks
│   └── test_performance_throughput.py     # Concurrency & throughput
│
├── utils/
│   ├── metrics.py                         # Metric computation functions
│   ├── llm_judge.py                       # LLM-as-judge for evaluation
│   └── report_generator.py                # Automated report generation
│
└── results/                               # Output directory (generated)
    ├── comprehensive_eval_<timestamp>.json
    └── comprehensive_eval_<timestamp>.md
```

## Evaluation Metrics

### 1. Conversational Correctness

#### Test Coverage (12 dialogues)

| Dialogue | Type | Focus |
|----------|------|-------|
| conv_001 | Inquiry | Product information retrieval |
| conv_002 | Order Flow | Multi-turn order placement |
| conv_003 | Cancellation | Order cancellation handling |
| conv_004 | Policy | Out-of-scope request handling |
| conv_005 | Craft | In-scope craft guidance |
| conv_006 | State | Customer name memory across turns |
| conv_007 | Validation | Email validation |
| conv_008 | Modification | Order modification |
| conv_009 | Greeting | Basic greeting and help |
| conv_010 | No-Email | Handling no-email preference |
| conv_011 | Resilience | Malformed input recovery |
| conv_012 | RAG | RAG context integration |

#### Metrics

- **Task Completion Rate**: Binary pass/fail per dialogue. Target: ≥ 80%
- **Policy Adherence Rate**: Chatbot correctly refuses out-of-scope requests. Target: ≥ 90%
- **Coherence Score**: 0–1 scale. Measures memory and consistency. Target: ≥ 0.75

**Methodology**: LLM-as-judge using rubric-based evaluation. Judge model: `llama3.2:3b` with zero-shot prompting.

### 2. Component-Level Correctness

#### 2.1 RAG Component

Test data: 25 queries with manually annotated relevant document IDs.

**Metrics**:
- **Precision@k**: Proportion of retrieved docs that are relevant. Target: ≥ 0.70
- **Recall@k**: Proportion of relevant docs retrieved. Target: ≥ 0.65
- **MRR (Mean Reciprocal Rank)**: Rank of first relevant doc. Target: ≥ 0.60
- **Context Relevance**: Proportion of retrieved chunks useful for answering. Target: ≥ 0.70
- **Faithfulness**: Generated answer is entailed by context. Target: ≥ 0.75

**Test Cases**: See `data/rag_ground_truth.json`

#### 2.2 CRM Component

**Unit Tests** (Direct DB):
- `test_create_order`: Insert order, verify persistence
- `test_read_order`: Retrieve by ID
- `test_update_order`: Update status/email
- `test_delete_order`: Remove order
- `test_data_persistence`: Data survives connections

**Target**: 100% pass rate

**Integration Tests**:
- Concurrent order operations (no data corruption)
- Order lookup for status checks

#### 2.3 Tool Components

**Calculator (mathjs API)**:
- ✓ Simple arithmetic (2+2=4)
- ✓ Multiplication (150*3=450)
- ✓ Division (2000/8=250)
- ✓ Complex expressions
- ✗ Invalid input handling

**Calendar (Calendarific optional)**:
- ✓ Today's date retrieval (ISO format)
- ✓ Events array (empty if not configured)

**Email (SendGrid + SMTP)**:
- ✓ Send email with recipient, subject, body
- ✗ Missing recipient rejection
- ✗ Invalid email detection
- ✓ Empty body handling

**Target**: 100% pass rate for valid inputs; graceful degradation for errors

### 3. Performance Evaluation

#### 3.1 Latency Benchmarks

**Scenarios** (30 trials each):

| Scenario | No. Turns | RAG | Tool | Typical TTFT | Typical E2E |
|----------|-----------|-----|------|--------------|-------------|
| Simple | 1 | ✗ | ✗ | 500ms | 1.2s |
| RAG-only | 1 | ✓ | ✗ | 800ms | 3.5s |
| Tool-only | 1 | ✗ | ✓ | 200ms | 0.8s |
| Mixed | 1 | ✓ | ✓ | 1000ms | 4.5s |

**Metrics per scenario**:
- Mean, Median, P90, P99 latencies
- Inter-token latency (streaming)

**SLA Targets**:
- P99 TTFT ≤ 2.0s
- P99 E2E ≤ 10.0s
- Inter-token ≤ 100ms

#### 3.2 Throughput & Concurrency

**Load Profile**: Increasing concurrent WebSocket sessions, 3–5 turns each.

**Metrics**:
- Successful turns / total turns (error rate)
- Mean and P99 latency by concurrency
- Throughput (turns/second)

**Targets**:
- Sustainable concurrency: ≥ 5 users
- Max sustainable throughput: ≥ 0.5 turns/sec
- P99 latency within 1.5x of single-user baseline

**Breakpoint**: Concurrency level where error rate exceeds 10% or latency exceeds 10s.

## Evaluation Framework Details

### LLM-as-Judge

The evaluation suite uses a local LLM (Ollama) to assess conversational quality:

**Rubric-based Scoring**:
- **Task Completion**: 0–1 scale based on whether the user's goal was achieved
- **Policy Adherence**: Binary (violated / not violated) + list of violations
- **Coherence**: Memory issues (binary) + contradictions (binary) + score (0–1)
- **Response Quality**: Helpfulness, clarity, relevance (0–1 each)

**Prompt Templates**: See `utils/llm_judge.py`

**Validation**: On a subset of test cases, compare LLM judge scores to human annotations.

### Metrics Computation

**Precision / Recall** (RAG):
```
Precision = |retrieved ∩ relevant| / |retrieved|
Recall = |retrieved ∩ relevant| / |relevant|
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

**MRR** (Mean Reciprocal Rank):
```
MRR = (1/N) * Σ(1 / rank_i)
where rank_i is the position of the first relevant result
```

**Accuracy** (CRM, Tools):
```
Accuracy = (correct operations) / (total operations)
```

**Latency Percentiles**:
```
P90 = 90th percentile of sorted latencies
P99 = 99th percentile of sorted latencies
```

**Throughput**:
```
Throughput (turns/sec) = total_successful_turns / total_time_seconds
```

## Configuration

Edit `config.py` to customize evaluation:

```python
# API Configuration
API_HOST = "127.0.0.1"
API_PORT = 8000

# Performance Thresholds
LATENCY_THRESHOLDS = {
    "time_to_first_token_ms": 2000,
    "end_to_end_ms": 10000,
    "inter_token_ms": 100,
}

THROUGHPUT_THRESHOLDS = {
    "max_concurrent_users": 5,
    "acceptable_latency_increase": 1.5,
}

# Benchmark Settings
LATENCY_TRIALS = 30
MAX_CONCURRENCY = 10
MESSAGES_PER_USER = 3

# LLM Judge
JUDGE_MODEL = "llama3.2:3b"
OLLAMA_BASE = "http://localhost:11434"
```

## Example Report Output

After running `python run_evals.py`, you'll get:

**JSON Report** (`comprehensive_eval_<timestamp>.json`):
```json
{
  "summary": {
    "total_tests": 42,
    "passed_tests": 38,
    "pass_rate": 0.904
  },
  "conversational_correctness": {
    "overall_metrics": {
      "task_completion_rate": 0.85,
      "policy_adherence_rate": 0.95,
      "coherence_score": 0.82
    }
  },
  ...
}
```

**Markdown Report** (`comprehensive_eval_<timestamp>.md`):
- Executive summary with pass rates
- Detailed metrics tables
- Performance curves
- Findings and recommendations

### Per-Case Artifacts

Every evaluated case also writes a dedicated JSON artifact under `results/artifacts/`.

Each file contains:
- The original query or prompt for the case
- The observed answer or response
- `passed` / `fail` status
- Case-level metrics and timing data
- A short comment for quick triage

This makes it easy to inspect a single failure without opening the full report.

## Interpreting Results

### Green Flags

- ✓ Task completion ≥ 80%
- ✓ Policy adherence ≥ 90%
- ✓ Coherence ≥ 0.75
- ✓ RAG precision ≥ 0.70, recall ≥ 0.65
- ✓ CRM all tests passing
- ✓ All tools passing
- ✓ P99 latency < 10s
- ✓ Sustainable concurrency ≥ 5 users

### Yellow Flags

- ⚠ Task completion 60–80%
- ⚠ Policy adherence 70–90%
- ⚠ Coherence 0.60–0.75
- ⚠ RAG precision/recall 0.50–0.70
- ⚠ P99 latency 5–10s
- ⚠ Sustainable concurrency 2–5 users

### Red Flags

- ✗ Task completion < 60%
- ✗ Policy adherence < 70%
- ✗ Coherence < 0.60
- ✗ RAG precision/recall < 0.50
- ✗ CRM test failures
- ✗ Tool errors
- ✗ P99 latency > 10s
- ✗ Sustainable concurrency < 2 users

## Troubleshooting

### "API not running"
```bash
# Ensure backend is running from project root
python phase4_Backend/main.py
```

### "Ollama not available"
```bash
# Start Ollama service
ollama serve
# In another terminal, pull model
ollama pull llama3.2:3b
```

### "Database not found"
```bash
# Ensure CRM database exists (created by conversation_manager)
# Run a quick chat to initialize
```

### Tests slow / timeout
- Close other applications to reduce system load
- Increase timeout in `conftest.py`
- Reduce `LATENCY_TRIALS` in `config.py` for faster iteration

## Future Enhancements

- [ ] Add human evaluation interface (Mechanical Turk integration)
- [ ] Real WebSocket load testing with Locust
- [ ] GPU/CPU profiling for latency bottlenecks
- [ ] Continuous integration (run on every commit)
- [ ] Performance regression detection
- [ ] Automated benchmarking dashboard
- [ ] Multilingual evaluation support

## References

- [RAGAS: Retrieval Augmented Generation Assessment](https://github.com/explodinggradients/ragas)
- [DeepEval: LLM Evaluation Framework](https://github.com/confident-ai/deepeval)
- [pytest Documentation](https://docs.pytest.org)
- [LLM-as-a-Judge Papers](https://arxiv.org/abs/2306.05685)

## Contact & Support

For issues or questions, refer to the main ArtCraft project README or contact the team.

---

**Last Updated**: April 2026  
**Evaluation Suite Version**: 1.0
