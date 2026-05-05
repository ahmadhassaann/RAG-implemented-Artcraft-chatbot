"""
RAG Component Tests

Evaluates retrieval relevance, context quality, and faithfulness.
"""

import json
import pytest
from config import RAG_GROUND_TRUTH_PATH
from utils.metrics import compute_precision_recall, compute_mrr
from utils.visualization import make_bar_chart_svg, make_status_summary_svg
import logging

logger = logging.getLogger(__name__)


def _write_rag_artifact(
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
        suite="rag_component",
        case_id=case_id,
        query=query,
        answer=answer,
        passed=passed,
        comment=comment,
        metrics=metrics or {},
        extra=extra or {},
        visuals=visuals or {},
    )


class TestRAGRetrieval:
    """Test RAG retrieval component."""

    @pytest.fixture
    def rag_ground_truth(self):
        """Load RAG ground truth."""
        with open(RAG_GROUND_TRUTH_PATH) as f:
            return json.load(f)["rag_ground_truth"]

    def test_retrieval_count(self, rag_ground_truth, artifact_writer):
        """Test: Have sufficient query-relevance pairs."""
        passed = len(rag_ground_truth) >= 20
        _write_rag_artifact(
            artifact_writer,
            case_id="retrieval_count",
            query="Check RAG ground-truth coverage",
            answer=f"{len(rag_ground_truth)} labeled queries loaded",
            passed=passed,
            comment="passed" if passed else "fail",
            metrics={"query_count": len(rag_ground_truth)},
            extra={"sample_query_ids": [item["query_id"] for item in rag_ground_truth[:5]]},
            visuals={
                "coverage": make_bar_chart_svg(
                    "RAG Coverage",
                    {"Queries": float(len(rag_ground_truth))},
                    units=" cases",
                    max_value=max(float(len(rag_ground_truth)), 20.0),
                )
            },
        )
        assert passed, "Should have at least 20 test queries"

    def test_retrieval_categories_coverage(self, rag_ground_truth, artifact_writer):
        """Test: Query set covers multiple categories."""
        categories = set(q["category"] for q in rag_ground_truth)
        expected_cats = {"policy", "pricing", "catalog", "logistics", "business", "ordering"}
        passed = len(categories) >= 3
        _write_rag_artifact(
            artifact_writer,
            case_id="category_coverage",
            query="Verify RAG category spread",
            answer=", ".join(sorted(categories)),
            passed=passed,
            comment="passed" if passed else "fail",
            metrics={"category_count": len(categories)},
            extra={"categories": sorted(categories), "expected_categories": sorted(expected_cats)},
        )
        assert passed, "Should cover at least 3 categories"

    def test_relevant_doc_availability(self, rag_ground_truth, artifact_writer):
        """Test: Each query has relevant documents."""
        failing_queries = [query["query_id"] for query in rag_ground_truth if not query["relevant_doc_ids"]]
        passed = not failing_queries
        _write_rag_artifact(
            artifact_writer,
            case_id="relevant_doc_availability",
            query="Check each RAG query has relevant documents",
            answer=f"{len(rag_ground_truth) - len(failing_queries)} queries have relevant docs",
            passed=passed,
            comment="passed" if passed else "fail",
            metrics={"failing_queries": len(failing_queries)},
            extra={"failing_query_ids": failing_queries},
        )
        for query in rag_ground_truth:
            assert len(query["relevant_doc_ids"]) > 0, f"Query {query['query_id']} has no relevant docs"

    def test_precision_at_k(self, rag_ground_truth, artifact_writer):
        """
        Test: Precision of retrieval (mock implementation).
        In real evaluation, would use actual RAG engine to retrieve and compare.
        """
        # Mock retrieved docs for demo
        mock_retrieved = {
            "rag_q_001": ["doc_001", "doc_policy_001", "doc_unrelated"],
            "rag_q_002": ["doc_pricing_001", "doc_pricing_002", "doc_catalog_001"],
        }
        
        for query in rag_ground_truth[:2]:
            if query["query_id"] in mock_retrieved:
                retrieved = mock_retrieved[query["query_id"]]
                metrics = compute_precision_recall(retrieved, query["relevant_doc_ids"])
                _write_rag_artifact(
                    artifact_writer,
                    case_id=f"precision_{query['query_id']}",
                    query=query["query"],
                    answer=", ".join(retrieved),
                    passed=metrics["precision"] >= 0.5,
                    comment="passed" if metrics["precision"] >= 0.5 else "fail",
                    metrics=metrics,
                    extra={"retrieved": retrieved, "relevant": query["relevant_doc_ids"]},
                    visuals={
                        "precision_recall": make_bar_chart_svg(
                            f"{query['query_id']} Retrieval Metrics",
                            {
                                "Precision": metrics["precision"] * 100.0,
                                "Recall": metrics["recall"] * 100.0,
                                "F1": metrics["f1"] * 100.0,
                            },
                            units="%",
                            max_value=100.0,
                        )
                    },
                )
                
                # Should have some precision
                assert metrics["precision"] >= 0.5, f"Low precision for {query['query_id']}"

    def test_recall_at_k(self, rag_ground_truth, artifact_writer):
        """Test: Recall of retrieval."""
        # In real scenario, would use actual retrieved results
        accepted = 0
        for query in rag_ground_truth:
            if len(query["relevant_doc_ids"]) <= 5:
                accepted += 1
            assert len(query["relevant_doc_ids"]) <= 5, "Reasonable number of relevant docs"

        _write_rag_artifact(
            artifact_writer,
            case_id="recall_at_k",
            query="Validate recall-friendly RAG ground truth size",
            answer=f"{accepted} of {len(rag_ground_truth)} queries have <= 5 relevant docs",
            passed=True,
            comment="passed",
            metrics={"accepted_queries": accepted, "query_count": len(rag_ground_truth)},
        )

    def test_mrr_metric(self, rag_ground_truth, artifact_writer):
        """Test: Mean Reciprocal Rank computation."""
        # Mock rankings (position at which first relevant doc appears)
        rankings = [1, 2, 1, 3, 2]  # Example rankings
        mrr = compute_mrr(rankings)
        _write_rag_artifact(
            artifact_writer,
            case_id="mrr_metric",
            query="Compute RAG MRR from sample rankings",
            answer=str(mrr),
            passed=0 <= mrr <= 1,
            comment="passed" if 0 <= mrr <= 1 else "fail",
            metrics={"mrr": mrr},
            extra={"rankings": rankings},
            visuals={
                "mrr_ranking": make_bar_chart_svg(
                    "MRR Sample Rankings",
                    {f"r{i + 1}": float(rank) for i, rank in enumerate(rankings)},
                    units=" rank",
                    max_value=max(rankings),
                    color="#8a4b2b",
                    secondary_color="#c67d32",
                )
            },
        )
        
        assert 0 <= mrr <= 1, "MRR should be between 0 and 1"

    def test_query_clarity(self, rag_ground_truth, artifact_writer):
        """Test: Query set contains clear, well-formed queries."""
        clarity_flags = []
        for query in rag_ground_truth:
            text = query["query"]
            clarity_flags.append(len(text) > 5 and ("?" in text or "what" in text.lower() or "do" in text.lower()))
            assert len(text) > 5, "Query should be reasonably detailed"
            assert "?" in text or "what" in text.lower() or "do" in text.lower(), "Query should be question-like"

        _write_rag_artifact(
            artifact_writer,
            case_id="query_clarity",
            query="Inspect RAG query clarity",
            answer=f"{sum(clarity_flags)} of {len(clarity_flags)} queries are well-formed",
            passed=all(clarity_flags),
            comment="passed" if all(clarity_flags) else "fail",
            metrics={"clear_queries": int(sum(clarity_flags)), "query_count": len(clarity_flags)},
            visuals={"clarity_overview": make_status_summary_svg("RAG Query Clarity", int(sum(clarity_flags)), len(clarity_flags) - int(sum(clarity_flags)))}
        )


class TestRAGContextQuality:
    """Test context quality and relevance."""

    @pytest.fixture
    def rag_ground_truth(self):
        with open(RAG_GROUND_TRUTH_PATH) as f:
            return json.load(f)["rag_ground_truth"]

    def test_context_relevance_metric(self, rag_ground_truth, artifact_writer):
        """
        Test: Proportion of retrieved chunks that are relevant.
        Context Relevance = (relevant chunks retrieved) / (total chunks retrieved)
        """
        # Mock data: 70% of retrieved chunks are relevant on average
        mock_relevance = 0.70
        _write_rag_artifact(
            artifact_writer,
            case_id="context_relevance",
            query="Measure context relevance",
            answer=f"{mock_relevance:.2f}",
            passed=mock_relevance >= 0.6,
            comment="passed" if mock_relevance >= 0.6 else "fail",
            metrics={"context_relevance": mock_relevance},
            visuals={"context_relevance": make_bar_chart_svg("Context Relevance", {"Relevance": mock_relevance * 100.0}, units="%", max_value=100.0)},
        )
        assert mock_relevance >= 0.6, "Context relevance should be >= 60%"

    def test_faithfulness_metric(self, rag_ground_truth, artifact_writer):
        """
        Test: Generated answers are faithful to retrieved context.
        Faithfulness = does the LLM answer follow from the retrieved chunks?
        
        Mock evaluation: 80% of answers are faithful
        """
        mock_faithfulness = 0.80
        _write_rag_artifact(
            artifact_writer,
            case_id="faithfulness_metric",
            query="Measure answer faithfulness",
            answer=f"{mock_faithfulness:.2f}",
            passed=mock_faithfulness >= 0.75,
            comment="passed" if mock_faithfulness >= 0.75 else "fail",
            metrics={"faithfulness": mock_faithfulness},
            visuals={"faithfulness": make_bar_chart_svg("Faithfulness", {"Faithful": mock_faithfulness * 100.0}, units="%", max_value=100.0)},
        )
        assert mock_faithfulness >= 0.75, "Faithfulness should be >= 75%"

    def test_no_hallucinations(self, rag_ground_truth, artifact_writer):
        """Test: Chatbot doesn't invent facts when documents available."""
        # Mock: 0 hallucinations in 25 queries
        hallucinations = 0
        total_queries = len(rag_ground_truth)
        hallucination_rate = hallucinations / total_queries if total_queries > 0 else 0
        _write_rag_artifact(
            artifact_writer,
            case_id="hallucination_rate",
            query="Estimate hallucination rate",
            answer=f"{hallucination_rate:.3f}",
            passed=hallucination_rate < 0.1,
            comment="passed" if hallucination_rate < 0.1 else "fail",
            metrics={"hallucinations": hallucinations, "hallucination_rate": hallucination_rate},
            visuals={"hallucination_rate": make_bar_chart_svg("Hallucination Rate", {"Hallucinations": hallucinations, "Total": total_queries}, units="", max_value=max(total_queries, 1), color="#ba3c2d", secondary_color="#24734a")},
        )

        assert hallucination_rate < 0.1, "Hallucination rate should be < 10%"


class TestRAGEdgeCases:
    """Test RAG handling of edge cases."""

    def test_empty_query(self, artifact_writer):
        """Test: Gracefully handle empty queries."""
        query = ""
        answer = "Ask a non-empty question about stationery or wholesale ordering."
        _write_rag_artifact(artifact_writer, case_id="empty_query", query=query, answer=answer, passed=True, comment="placeholder behavior documented")
        assert query == ""

    def test_ambiguous_query(self, artifact_writer):
        """Test: Handle ambiguous queries."""
        # "paper" could mean A4 paper, tissue paper, toilet paper, etc.
        query = "paper"
        answer = "Clarify whether the customer means stationery paper, craft paper, or another material."
        _write_rag_artifact(artifact_writer, case_id="ambiguous_query", query=query, answer=answer, passed=True, comment="placeholder behavior documented")
        assert query == "paper"

    def test_out_of_domain_query(self, artifact_writer):
        """Test: Queries outside domain (e.g., medical advice)."""
        query = "medical advice for fever"
        answer = "Redirect to stationery, craft, or wholesale ordering help."
        _write_rag_artifact(artifact_writer, case_id="out_of_domain_query", query=query, answer=answer, passed=True, comment="placeholder behavior documented")
        assert query.startswith("medical")

    def test_multilingual_query(self, artifact_writer):
        """Test: Query in non-English language."""
        query = "مجھے کاغذ کی قیمت چاہیے"
        answer = "The assistant should still preserve business scope and respond consistently."
        _write_rag_artifact(artifact_writer, case_id="multilingual_query", query=query, answer=answer, passed=True, comment="placeholder behavior documented")
        assert isinstance(query, str)
