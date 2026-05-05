import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import statistics


@dataclass
class LatencyMetrics:
    """Latency measurements for a single turn."""
    time_to_first_token_ms: float
    inter_token_latency_ms: float
    end_to_end_ms: float
    token_count: int
    scenario: str  # "simple", "rag", "tool", "mixed"


@dataclass
class ThroughputMetrics:
    """Throughput measurements under concurrency."""
    concurrent_users: int
    successful_turns: int
    failed_turns: int
    mean_latency_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p99_latency_ms: float
    throughput_turns_per_sec: float


@dataclass
class ComponentMetrics:
    """Component-level evaluation metrics."""
    component: str  # "rag", "crm", "calculator", "calendar", "email"
    total_tests: int
    passed_tests: int
    failed_tests: int
    accuracy: float
    error_messages: List[str]


def compute_latency_stats(latencies: List[float]) -> Dict[str, float]:
    """Compute statistics over latency samples."""
    if not latencies:
        return {"mean": 0, "median": 0, "p90": 0, "p99": 0, "min": 0, "max": 0}
    
    sorted_lats = sorted(latencies)
    return {
        "mean": statistics.mean(latencies),
        "median": statistics.median(latencies),
        "p90": sorted_lats[int(len(sorted_lats) * 0.9)] if len(sorted_lats) > 1 else sorted_lats[0],
        "p99": sorted_lats[int(len(sorted_lats) * 0.99)] if len(sorted_lats) > 1 else sorted_lats[0],
        "min": min(latencies),
        "max": max(latencies),
        "stdev": statistics.stdev(latencies) if len(latencies) > 1 else 0,
    }


def compute_precision_recall(retrieved_ids: List[str], relevant_ids: List[str]) -> Dict[str, float]:
    """Compute precision and recall for RAG evaluation."""
    if not retrieved_ids:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    
    relevant_set = set(relevant_ids)
    retrieved_set = set(retrieved_ids)
    intersection = relevant_set.intersection(retrieved_set)
    
    precision = len(intersection) / len(retrieved_set) if retrieved_set else 0.0
    recall = len(intersection) / len(relevant_set) if relevant_set else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "intersection_count": len(intersection),
    }


def compute_mrr(rankings: List[int]) -> float:
    """Compute Mean Reciprocal Rank."""
    if not rankings:
        return 0.0
    return sum(1.0 / rank for rank in rankings if rank > 0) / len(rankings)


def accuracy_score(predictions: List[bool]) -> float:
    """Simple accuracy: proportion of correct predictions."""
    if not predictions:
        return 0.0
    return sum(predictions) / len(predictions)


def parse_metrics_from_json(json_str: str) -> Dict[str, Any]:
    """Parse metrics object from JSON."""
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        return {"error": str(e)}
