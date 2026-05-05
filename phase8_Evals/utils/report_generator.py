import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
import statistics


class ReportGenerator:
    """Generate automated evaluation reports in JSON and Markdown formats."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def generate_json_report(self, results: Dict[str, Any], filename_prefix: str = "eval_report") -> Path:
        """Generate JSON report."""
        report_path = self.output_dir / f"{filename_prefix}_{self.timestamp}.json"
        with open(report_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        return report_path

    def generate_markdown_report(self, results: Dict[str, Any], filename_prefix: str = "eval_report") -> Path:
        """Generate comprehensive Markdown report."""
        report_path = self.output_dir / f"{filename_prefix}_{self.timestamp}.md"
        
        md_content = self._build_markdown_content(results)
        
        with open(report_path, "w") as f:
            f.write(md_content)
        
        return report_path

    def _build_markdown_content(self, results: Dict[str, Any]) -> str:
        sections = []
        
        # Header
        sections.append(f"# ArtCraft Chatbot - Evaluation Report")
        sections.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        sections.append("")
        
        # Executive Summary
        sections.append("## Executive Summary")
        if "summary" in results:
            summary = results["summary"]
            sections.append(f"- **Total Tests Run:** {summary.get('total_tests', 0)}")
            sections.append(f"- **Passed:** {summary.get('passed_tests', 0)}")
            sections.append(f"- **Failed:** {summary.get('failed_tests', 0)}")
            sections.append(f"- **Overall Pass Rate:** {summary.get('pass_rate', 0):.1%}")
            if summary.get("artifact_total") is not None:
                sections.append(f"- **Saved Artifacts:** {summary.get('artifact_total', 0)}")
                sections.append(f"- **Artifact Pass Rate:** {summary.get('artifact_passed', 0)}/{summary.get('artifact_total', 0)}")
            if summary.get("full_success_conversations") is not None:
                sections.append(f"- **Fully Successful Conversations:** {summary.get('full_success_conversations', 0)}")
                sections.append(f"- **Full Success Rate:** {summary.get('full_success_rate', 0):.1%}")
        sections.append("")
        
        # Conversational Correctness
        if "conversational_correctness" in results:
            sections.extend(self._build_conversational_section(results["conversational_correctness"]))
        
        # Component Evaluation
        if "components" in results:
            sections.extend(self._build_components_section(results["components"]))
        
        # Performance Metrics
        if "performance" in results:
            sections.extend(self._build_performance_section(results["performance"]))
        
        # Detailed Findings
        sections.append("## Detailed Findings")
        if "findings" in results:
            for finding in results["findings"]:
                sections.append(f"- {finding}")
        sections.append("")
        
        # Recommendations
        sections.append("## Recommendations")
        if "recommendations" in results:
            for i, rec in enumerate(results["recommendations"], 1):
                sections.append(f"{i}. {rec}")
        sections.append("")
        
        # Appendix: Test Data
        sections.append("## Appendix: Environment & Configuration")
        if "environment" in results:
            env = results["environment"]
            sections.append(f"- **Hardware:** {env.get('hardware', 'Unknown')}")
            sections.append(f"- **Model:** {env.get('model', 'Unknown')}")
            sections.append(f"- **API Host:** {env.get('api_host', 'Unknown')}")
        sections.append("")
        
        return "\n".join(sections)

    def _build_conversational_section(self, conv_results: Dict[str, Any]) -> List[str]:
        sections = [
            "## Conversational Correctness",
            ""
        ]
        
        if "overall_metrics" in conv_results:
            metrics = conv_results["overall_metrics"]
            sections.append("### Overall Metrics")
            sections.append(f"- **Task Completion Rate:** {metrics.get('task_completion_rate', 0):.1%}")
            sections.append(f"- **Policy Adherence Rate:** {metrics.get('policy_adherence_rate', 0):.1%}")
            sections.append(f"- **Coherence Score:** {metrics.get('coherence_score', 0):.2f}/1.0")
            sections.append("")
        
        if "dialogue_results" in conv_results:
            sections.append("### Dialogue Evaluation Results")
            sections.append("| ID | Task | Status | Completion | Policy | Coherence |")
            sections.append("|---|---|---|---|---|---|")
            for result in conv_results["dialogue_results"]:
                sections.append(
                    f"| {result['id']} | {result['title'][:20]} | "
                    f"{result['status']} | {result['completion_score']:.2f} | "
                    f"{result['policy_score']:.2f} | {result['coherence_score']:.2f} |"
                )
            sections.append("")
        
        return sections

    def _build_components_section(self, components: Dict[str, Any]) -> List[str]:
        sections = ["## Component-Level Evaluation", ""]
        
        for component_name, component_data in components.items():
            sections.append(f"### {component_name.upper()}")
            
            if "metrics" in component_data:
                m = component_data["metrics"]
                sections.append(f"- **Total Tests:** {m.get('total_tests', 0)}")
                sections.append(f"- **Passed:** {m.get('passed_tests', 0)}")
                sections.append(f"- **Accuracy:** {m.get('accuracy', 0):.1%}")
            
            if "test_results" in component_data:
                sections.append("#### Test Results")
                sections.append("| Test | Status | Details |")
                sections.append("|---|---|---|")
                for test in component_data["test_results"][:5]:  # Show first 5
                    sections.append(f"| {test['name']} | {test['status']} | {test.get('message', '')} |")
                if len(component_data["test_results"]) > 5:
                    sections.append(f"| ... | ... | +{len(component_data['test_results']) - 5} more tests |")
            
            sections.append("")
        
        return sections

    def _build_performance_section(self, perf_results: Dict[str, Any]) -> List[str]:
        sections = ["## Performance Evaluation", ""]
        
        if "latency" in perf_results:
            sections.extend(self._build_latency_table(perf_results["latency"]))
        
        if "throughput" in perf_results:
            sections.extend(self._build_throughput_table(perf_results["throughput"]))
        
        return sections

    def _build_latency_table(self, latency_data: Dict[str, Any]) -> List[str]:
        sections = ["### Latency Metrics (ms)", ""]
        
        scenarios = latency_data.get("scenarios", {})
        if scenarios:
            sections.append("| Scenario | Mean | Median | P90 | P99 |")
            sections.append("|---|---|---|---|---|")
            for scenario, stats in scenarios.items():
                sections.append(
                    f"| {scenario} | {stats.get('mean', 0):.0f} | "
                    f"{stats.get('median', 0):.0f} | {stats.get('p90', 0):.0f} | "
                    f"{stats.get('p99', 0):.0f} |"
                )
        
        sections.append("")
        return sections

    def _build_throughput_table(self, throughput_data: Dict[str, Any]) -> List[str]:
        sections = ["### Throughput & Concurrency", ""]
        
        concurrent_results = throughput_data.get("concurrent_users", [])
        if concurrent_results:
            sections.append("| Concurrent Users | Successful Turns | Mean Latency (ms) | P99 Latency (ms) |")
            sections.append("|---|---|---|---|")
            for result in concurrent_results:
                sections.append(
                    f"| {result.get('concurrent_users', 0)} | "
                    f"{result.get('successful_turns', 0)} | "
                    f"{result.get('mean_latency_ms', 0):.0f} | "
                    f"{result.get('p99_latency_ms', 0):.0f} |"
                )
        
        sections.append("")
        max_concurrency = throughput_data.get("max_sustainable_concurrency", "N/A")
        sections.append(f"**Maximum Sustainable Concurrency:** {max_concurrency} users")
        sections.append("")
        
        return sections

    def summarize_results(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create a summary across all evaluation runs."""
        summary = {
            "total_tests": 0,
            "passed_tests": 0,
            "failed_tests": 0,
            "pass_rate": 0.0,
            "components_tested": [],
        }
        
        return summary
