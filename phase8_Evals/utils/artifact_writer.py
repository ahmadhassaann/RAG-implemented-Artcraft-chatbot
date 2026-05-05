"""Helpers for writing per-test evaluation artifacts."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def _safe_name(value: str) -> str:
    value = value.strip().replace(" ", "_")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value or "artifact"


class EvaluationArtifactWriter:
    """Write structured per-case evaluation artifacts to disk."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.cases_dir = self.output_dir / "artifacts"
        self.cases_dir.mkdir(parents=True, exist_ok=True)

    def write_case(
        self,
        *,
        suite: str,
        case_id: str,
        query: str,
        answer: str,
        passed: bool,
        comment: str,
        expected: Optional[str] = None,
        actual: Optional[str] = None,
        latency_ms: Optional[float] = None,
        metrics: Optional[Dict[str, Any]] = None,
        turns: Optional[Iterable[Dict[str, Any]]] = None,
        extra: Optional[Dict[str, Any]] = None,
        visuals: Optional[Dict[str, str]] = None,
    ) -> Path:
        suite_dir = self.cases_dir / _safe_name(suite)
        suite_dir.mkdir(parents=True, exist_ok=True)
        visual_paths: Dict[str, str] = {}
        for visual_name, visual_content in (visuals or {}).items():
            visual_file = suite_dir / f"{_safe_name(case_id)}_{_safe_name(visual_name)}.svg"
            visual_file.write_text(visual_content, encoding="utf-8")
            visual_paths[visual_name] = str(visual_file.relative_to(self.output_dir))

        record = {
            "suite": suite,
            "case_id": case_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "answer": answer,
            "passed": bool(passed),
            "comment": comment,
            "expected": expected,
            "actual": actual,
            "latency_ms": latency_ms,
            "metrics": metrics or {},
            "turns": list(turns or []),
            "extra": extra or {},
            "visuals": visual_paths,
        }
        file_path = suite_dir / f"{_safe_name(case_id)}.json"
        file_path.write_text(json.dumps(record, indent=2, ensure_ascii=True, default=self._json_default), encoding="utf-8")
        return file_path

    @staticmethod
    def _json_default(value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        return str(value)