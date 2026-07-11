"""Benchmark engine — ranks models across speed, accuracy, memory."""

from __future__ import annotations

from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)


class BenchmarkEngine:
    """Computes leaderboard rankings and highlight categories."""

    MEDALS = {1: "gold", 2: "silver", 3: "bronze"}

    def _primary_score(self, run: dict[str, Any], higher_is_better: bool = True) -> float:
        metrics = run.get("metrics") or run.get("metrics_json") or {}
        if run.get("status") == "failed":
            return float("-inf") if higher_is_better else float("inf")
        return float(metrics.get("primary_metric", metrics.get("f1", metrics.get("r2", 0))))

    def rank_runs(self, runs: list[dict[str, Any]], task_type: str) -> list[dict[str, Any]]:
        """Rank completed runs by primary metric."""
        completed = [r for r in runs if r.get("status") == "completed"]
        higher_better = "classification" in task_type or task_type == "regression"

        sorted_runs = sorted(
            completed,
            key=lambda r: self._primary_score(r),
            reverse=higher_better,
        )

        for i, run in enumerate(sorted_runs, 1):
            run["rank"] = i
            run["medal"] = self.MEDALS.get(i)

        return sorted_runs

    def compute_highlights(self, runs: list[dict[str, Any]]) -> dict[str, str]:
        """Identify fastest, most accurate, best balanced, etc."""
        completed = [r for r in runs if r.get("status") == "completed"]
        if not completed:
            return {}

        def metrics(r: dict) -> dict:
            return r.get("metrics") or r.get("metrics_json") or {}

        highlights: dict[str, str] = {}

        by_accuracy = max(completed, key=lambda r: metrics(r).get("primary_metric", 0))
        highlights["most_accurate"] = by_accuracy.get("model_name", "")

        by_speed = min(completed, key=lambda r: r.get("training_time_sec") or float("inf"))
        highlights["fastest"] = by_speed.get("model_name", "")

        by_latency = min(completed, key=lambda r: r.get("inference_time_ms") or float("inf"))
        highlights["best_latency"] = by_latency.get("model_name", "")

        by_size = min(completed, key=lambda r: r.get("model_size_bytes") or float("inf"))
        highlights["smallest_model"] = by_size.get("model_name", "")

        by_memory = min(completed, key=lambda r: metrics(r).get("memory_usage_mb") or float("inf"))
        highlights["best_memory"] = by_memory.get("model_name", "")

        # Balanced score: normalized accuracy + speed
        def balanced_score(r: dict) -> float:
            m = metrics(r)
            acc = m.get("primary_metric", 0)
            speed = 1 / max(r.get("training_time_sec") or 1, 0.001)
            return acc * 0.7 + speed * 0.3

        best_balanced = max(completed, key=balanced_score)
        highlights["best_balanced"] = best_balanced.get("model_name", "")

        return highlights

    def build_leaderboard(self, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build leaderboard rows for visualization."""
        rows = []
        for run in runs:
            m = run.get("metrics") or run.get("metrics_json") or {}
            rows.append({
                "model_name": run.get("model_name"),
                "rank": run.get("rank"),
                "medal": run.get("medal"),
                "primary_metric": m.get("primary_metric"),
                "primary_metric_name": m.get("primary_metric_name"),
                "training_time_sec": run.get("training_time_sec"),
                "inference_time_ms": run.get("inference_time_ms"),
                "model_size_bytes": run.get("model_size_bytes"),
                "memory_usage_mb": m.get("memory_usage_mb"),
                "cv_mean": m.get("cv_mean"),
                "cv_std": m.get("cv_std"),
                "status": run.get("status"),
            })
        return sorted(rows, key=lambda x: x.get("rank") or 999)

    def benchmark(self, runs: list[dict[str, Any]], task_type: str) -> dict[str, Any]:
        """Full benchmark result."""
        ranked = self.rank_runs(runs, task_type)
        highlights = self.compute_highlights(ranked)
        leaderboard = self.build_leaderboard(ranked)

        logger.info("Benchmark complete: %d models ranked", len(ranked))
        return {
            "runs": ranked,
            "highlights": highlights,
            "leaderboard": leaderboard,
        }
