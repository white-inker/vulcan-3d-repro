from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vulcan.agents.agents import ExecutorAgent
from vulcan.utils.run_logging import RunLogger
from vulcan.utils.scene_index import SceneIndex
from .fallback import ExecutorFallbackBuilder
from .tools import ExecutorToolContext, ExecutorToolRunner


@dataclass
class ExecutorSessionResult:
    constraints: list[Any]
    tool_history: list[dict[str, Any]]
    extra_image_paths: list[str]
    raw_rounds: list[str]
    fallback_constraints_used: bool


class ExecutorSessionRunner:
    """Runs the Executor ReAct loop for one attempt."""

    def __init__(
        self,
        *,
        executor: ExecutorAgent,
        tools: ExecutorToolRunner,
        fallback_builder: ExecutorFallbackBuilder,
        scene_index: SceneIndex,
        enable_fallback: bool,
        logger: RunLogger | None = None,
        max_rounds: int = 5,
    ) -> None:
        self.executor = executor
        self.tools = tools
        self.fallback_builder = fallback_builder
        self.scene_index = scene_index
        self.enable_fallback = bool(enable_fallback)
        self.logger = logger
        self.max_rounds = int(max_rounds)

    def run(
        self,
        *,
        step_dir: Path,
        step: int,
        visit: int,
        attempt_idx: int,
        updated_instruction: str,
        coordinate: list[float],
        source_hint: str | None = None,
        source_coordinate: list[float] | None = None,
        target_coordinate: list[float] | None = None,
        before_render: Path,
        attempt_context_text: str = "",
    ) -> ExecutorSessionResult:
        tool_history: list[dict[str, Any]] = []
        extra_image_paths: list[str] = []
        raw_rounds: list[str] = []
        constraints: list[Any] = []

        for round_idx in range(1, self.max_rounds + 1):
            action = self.executor.run(
                updated_instruction=updated_instruction,
                coordinate=coordinate,
                source_hint=source_hint,
                source_coordinate=source_coordinate,
                target_coordinate=target_coordinate,
                current_image_path=str(before_render.resolve()),
                tool_history=tool_history,
                extra_image_paths=extra_image_paths,
                attempt_context_text=attempt_context_text,
            )
            raw_rounds.append(action.raw_text)
            if self.logger is not None:
                self.logger.log_executor_round(
                    step=step,
                    visit=visit,
                    attempt=attempt_idx,
                    round_index=round_idx,
                    raw_model_output=action.raw_text,
                    parsed_phase=action.phase,
                    parsed_tool_calls=action.tool_calls,
                    parsed_constraints=action.constraints,
                    validation_errors=action.validation_errors,
                )
            (step_dir / f"executor_raw_attempt_{attempt_idx:02d}_round_{round_idx:02d}.txt").write_text(
                action.raw_text,
                encoding="utf-8",
            )

            if action.phase == "final_constraints":
                constraints = list(action.constraints or [])
                break
            if action.phase != "tool_call" or not action.tool_calls:
                break

            for call_idx, call in enumerate(action.tool_calls, start=1):
                name = str(call.get("name", ""))
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                result = self.tools.execute(
                    name=name,
                    args=args,
                    ctx=ExecutorToolContext(
                        step_dir=step_dir,
                        step=step,
                        visit=visit,
                        attempt=attempt_idx,
                        round_index=round_idx,
                        call_index=call_idx,
                    ),
                )
                entry = {
                    "round": round_idx,
                    "call_index": call_idx,
                    "name": name,
                    "args": args,
                    "result": result,
                }
                tool_history.append(entry)

                if result.get("ok"):
                    payload = result.get("result")
                    if isinstance(payload, dict):
                        fp = payload.get("filepath")
                        if fp:
                            path = Path(fp)
                            if path.exists():
                                extra_image_paths.append(str(path.resolve()))
            extra_image_paths = extra_image_paths[-6:]

        if constraints:
            return ExecutorSessionResult(
                constraints=constraints,
                tool_history=tool_history,
                extra_image_paths=extra_image_paths,
                raw_rounds=raw_rounds,
                fallback_constraints_used=False,
            )

        if not self.enable_fallback:
            return ExecutorSessionResult([], tool_history, extra_image_paths, raw_rounds, False)

        fallback_constraints = self.fallback_builder.build(
            updated_instruction=updated_instruction,
            coordinate=target_coordinate or coordinate,
            scene_object_names=self.scene_index.object_names,
            tool_history=tool_history,
            scene_object_details=self.scene_index.object_details,
        )
        return ExecutorSessionResult(
            constraints=fallback_constraints,
            tool_history=tool_history,
            extra_image_paths=extra_image_paths,
            raw_rounds=raw_rounds,
            fallback_constraints_used=True,
        )
