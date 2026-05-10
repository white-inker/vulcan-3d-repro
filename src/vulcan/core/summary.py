from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import TaskSpec
from vulcan.utils.run_logging import RunLogger


class RunSummaryBuilder:
    """Builds the public summary payload without owning orchestration state."""

    def __init__(self, task: TaskSpec, logger: RunLogger | None, grid_annotation_available: bool) -> None:
        self.task = task
        self.logger = logger
        self.grid_annotation_available = bool(grid_annotation_available)

    def build(
        self,
        *,
        final_state: str,
        max_steps: int,
        attempts_per_step: int,
        backtrack_count: int,
        max_depth_reached: int,
        collision_fail_count: int,
        floating_fail_count: int,
        scene_info: dict[str, Any],
        baseline: dict[str, Any],
        history_edits: list[str],
        history_renders: list[str],
        step_records: list[dict[str, Any]],
        initial_high_render: str | None = None,
        final_render: str | None = None,
    ) -> dict[str, Any]:
        total_evals: list[float] = []
        for step_rec in step_records:
            for attempt in step_rec.get("attempts", []):
                val = attempt.get("avg_evaluator_score")
                if isinstance(val, (int, float)) and val > -50:
                    total_evals.append(float(val))

        deviations: list[str] = []
        has_executor_invalid = any(
            any(attempt.get("status") == "executor_invalid" for attempt in step_rec.get("attempts", []))
            for step_rec in step_records
        )
        if has_executor_invalid:
            deviations.append("executor_invalid_output_encountered")

        used_executor_fallback = any(
            any(bool(attempt.get("fallback_constraints_used")) for attempt in step_rec.get("attempts", []))
            for step_rec in step_records
        )
        if used_executor_fallback:
            deviations.append("executor_fallback_constraints_used")

        if not self.grid_annotation_available:
            deviations.append("grid_annotation_disabled_missing_pillow")

        log_dir: str | None = None
        if self.logger and self.logger.enabled:
            log_dir = str(Path(self.logger.log_dir).resolve())

        return {
            "task_id": self.task.task_id,
            "mode": self.task.mode,
            "final_state": final_state,
            "max_steps": max_steps,
            "steps_executed": len(history_edits),
            "step_visit_count": len(step_records),
            "attempts_per_step": attempts_per_step,
            "backtrack_count": backtrack_count,
            "max_depth_reached": max_depth_reached,
            "collision_fail_count": collision_fail_count,
            "floating_fail_count": floating_fail_count,
            "avg_evaluator_score": (sum(total_evals) / len(total_evals)) if total_evals else None,
            "scene_info": scene_info,
            "baseline": baseline,
            "history_edits": history_edits,
            "history_renders": history_renders,
            "initial_high_render": initial_high_render,
            "final_render": final_render,
            "log_dir": log_dir,
            "deviations": deviations,
            "steps": step_records,
        }
