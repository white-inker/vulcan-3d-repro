from __future__ import annotations

import json
from dataclasses import dataclass

from .context import compact_tool_history
from vulcan.utils.parsers import (
    EvaluatorResult,
    ExecutorAction,
    PlannerDecision,
    parse_evaluator_output,
    parse_executor_action,
    parse_planner_output,
)
from .prompts import EVALUATOR_SYSTEM_PROMPT, EXECUTOR_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT


@dataclass
class AgentRuntime:
    temperature: float
    max_tokens: int


class PlannerAgent:
    """全局规划 Agent：只看历史文本和渲染图，输出当前单步计划与 2D 目标坐标。"""

    def __init__(self, llm_client, model: str, runtime: AgentRuntime) -> None:
        self.llm_client = llm_client
        self.model = model
        self.runtime = runtime

    def run(
        self,
        *,
        task_mode: str,
        instruction: str,
        per_step_instructions: list[str],
        current_step: int,
        max_steps: int,
        history_edits: list[str],
        history_image_paths: list[str] | None = None,
        current_image_path: str | None = None,
        visit_context_text: str = "",
    ) -> PlannerDecision:
        if task_mode == "per_step":
            current_target = per_step_instructions[current_step - 1] if current_step - 1 < len(per_step_instructions) else ""
            remaining_steps = per_step_instructions[current_step:]
            all_steps = "\n".join([f"{idx+1}. {text}" for idx, text in enumerate(per_step_instructions)])
            remaining_text = "\n".join([f"{current_step + idx + 1}. {text}" for idx, text in enumerate(remaining_steps)]) or "(none)"
            task_text = (
                f"Task Mode: per_step\n"
                f"Current step: {current_step}\n"
                f"All steps:\n{all_steps}\n"
                f"Current target step text: {current_target}\n"
                f"Future step texts:\n{remaining_text}\n"
                "Per-step rule: rewrite only the current target step; do not merge future steps into this action.\n"
            )
        else: # general mode
            task_text = (
                f"Task Mode: general\n"
                f"Current step: {current_step}\n"
                f"Max allowed steps: {max_steps}\n"
                f"Remaining step budget including current step: {max(0, max_steps - current_step + 1)}\n"
                f"User instruction:\n{instruction}\n"
                "General-mode completion rule: if the latest image already satisfies the original user instruction, "
                "return status \"finished\". Do not add cosmetic refinements, centering, spacing, or extra movements "
                "unless the original user instruction explicitly requires them.\n"
                "COMPLETION CHECK: before returning \"finished\", verify EVERY requested edit. For each edit, check "
                "whether the target object is visibly on the named support surface. List each edit and its status. "
                "If ANY edit is not visibly satisfied, return \"edited\" for that edit — do NOT assume it's done.\n"
                "When an edit IS satisfied: the object resting on the correct surface counts as done, even near "
                "furniture/walls/corners. The \"exposed/unobstructed\" preference only applies to NEW targets.\n"
                "If the user instruction contains multiple requested edits, return \"finished\" only when every edit "
                "is visibly satisfied. For status \"edited\", output exactly one unsatisfied edit as updated_instruction; "
                "do not combine two action verbs in one local step.\n"
                "History edits are execution records only; do not treat extra details introduced in prior local "
                "updated_instruction text as new goal requirements.\n"
                "For support-surface placement, choose an exposed, unobstructed visible region of the target support; "
                "avoid coordinates underneath, inside, or touching other furniture unless explicitly requested.\n"
            )
        history_text = "\n".join([f"- {x}" for x in history_edits]) if history_edits else "(none)"
        image_paths = list(history_image_paths or [])
        if not image_paths and current_image_path:
            image_paths = [current_image_path]
        image_manifest_lines = []
        for idx, path in enumerate(image_paths):
            if idx == 0:
                label = "initial scene"
            else:
                label = f"accepted transition visual for step {idx}"
            image_manifest_lines.append(f"{idx + 1}. {label}: {path}")
        image_manifest = "\n".join(image_manifest_lines) or "(none)"
        parts = [
            task_text,
            f"History edits:\n{history_text}",
            "Attached image order:",
            image_manifest,
        ]
        if visit_context_text:
            parts.append(f"\n[Additional Planner Context]\n{visit_context_text}")
        parts.append(
            "Attached images are history only: image 1 is the initial scene, and each later image is an accepted "
            "transition visualization showing one completed edit. Do not expect an extra current-state image; "
            "the final accepted transition visual is the latest accepted state."
        )
        parts.append(
            "When returning edited, separate destination from source: coordinate/target_coordinate are the destination, "
            "while source_hint/source_coordinate describe where the moved object currently is."
        )
        parts.append("Return JSON only.")
        user_text = "\n".join(parts)
        raw = self.llm_client.chat(
            model=self.model,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_text=user_text,
            image_paths=image_paths or None,
            temperature=self.runtime.temperature,
            max_tokens=self.runtime.max_tokens,
            force_json=True,
        )
        return parse_planner_output(raw)


class ExecutorAgent:
    """局部执行 Agent：只处理当前步，通过视觉工具观察生成符号约束，不直接写 Blender 脚本。"""

    def __init__(self, llm_client, model: str, runtime: AgentRuntime) -> None:
        self.llm_client = llm_client
        self.model = model
        self.runtime = runtime

    def run(
        self,
        *,
        updated_instruction: str,
        coordinate: list[float],
        source_hint: str | None = None,
        source_coordinate: list[float] | None = None,
        target_coordinate: list[float] | None = None,
        current_image_path: str | None,
        tool_history: list[dict] | None = None,
        extra_image_paths: list[str] | None = None,
        attempt_context_text: str = "",
    ) -> ExecutorAction:
        history = compact_tool_history(tool_history)
        history_text = json.dumps(history, ensure_ascii=False, indent=2)
        rounds_seen = 0
        tool_call_count = 0
        recent_calls: list[str] = []
        has_plane = False
        has_object_details = False
        source_area_checked = False
        source_area_has_hits = False
        for item in history:
            if not isinstance(item, dict):
                continue
            try:
                rounds_seen = max(rounds_seen, int(item.get("round") or 0))
            except Exception:
                pass
            name = str(item.get("name") or "")
            args = item.get("args") if isinstance(item.get("args"), dict) else {}
            tool_call_count += 1
            if name:
                recent_calls.append(f"{name}({json.dumps(args, ensure_ascii=False, sort_keys=True)})")
            result = item.get("result")
            payload = result.get("result") if isinstance(result, dict) else None
            if isinstance(payload, dict):
                has_plane = has_plane or bool(payload.get("plane_name"))
                has_object_details = has_object_details or isinstance(payload.get("object_details"), dict)
                if name == "list_objects_in_area" and source_coordinate is not None:
                    try:
                        sx, sy = float(source_coordinate[0]), float(source_coordinate[1])
                        x_min = float(args.get("x_min", -1.0))
                        y_min = float(args.get("y_min", -1.0))
                        x_max = float(args.get("x_max", -1.0))
                        y_max = float(args.get("y_max", -1.0))
                    except Exception:
                        sx = sy = x_min = y_min = x_max = y_max = -1.0
                    if x_min <= sx <= x_max and y_min <= sy <= y_max:
                        source_area_checked = True
                        try:
                            source_area_has_hits = source_area_has_hits or int(payload.get("hit_sample_count") or 0) > 0
                        except Exception:
                            source_area_has_hits = source_area_has_hits or bool(payload.get("object_names"))
        recent_calls = recent_calls[-5:]
        if rounds_seen >= 3:
            stop_guidance = (
                "Hard stop: you have already used at least 3 tool-call rounds in this attempt. "
                "Return phase final_constraints now using the best evidence in tool history. "
                "Do not request more tools."
            )
        elif source_area_checked and not source_area_has_hits:
            stop_guidance = (
                "The source-coordinate region was checked but had no direct ray hits. "
                "Do not finalize the moved ObjectName from that missed source area alone. "
                "Use one targeted recovery call: broaden the source search, call list_all_object_in_view, "
                "or render_with_highlight for plausible compact candidates."
            )
        elif has_plane and has_object_details:
            stop_guidance = (
                "You already have object_details and at least one plane_name. "
                "If a plausible moved object and support plane are present, return final_constraints now."
            )
        else:
            stop_guidance = (
                "Use at most one additional targeted tool round only if the moved object or support plane is still missing."
            )
        parts = [
            "Current local instruction:",
            f"{updated_instruction}",
            "",
            f"Planner source hint: {source_hint or '(not provided; infer source from the local instruction and current image)'}",
            f"Planner source coordinate: {source_coordinate if source_coordinate is not None else '(not provided)'}",
            f"Planner target coordinate: {target_coordinate or coordinate}",
            f"Legacy coordinate field (same as target unless older Planner output): {coordinate}",
            f"Executor tool rounds already used in this attempt: {rounds_seen}",
            f"Executor tool calls already used in this attempt: {tool_call_count}",
            "Recent tool calls:",
            "\n".join([f"- {x}" for x in recent_calls]) if recent_calls else "(none)",
            "Stop guidance:",
            stop_guidance,
            "Attached image order:",
            "1. Current scene before this edit.",
            "2..N. Optional highlight renders returned by previous tool calls.",
            (
                "Workflow: resolve the moved object from source evidence first, then resolve the target support plane "
                "from target evidence, then output compact solver constraints."
            ),
        ]
        if attempt_context_text:
            parts.append(f"\n[Previous Attempts Context]\n{attempt_context_text}")
            parts.append(
                "Use this feedback to avoid repeating the same failed constraint/object/coordinate choice. "
                "The current scene is still image 1; failed attempts were restored and are not the current state."
            )
        parts.append(f"\nCompacted tool history (oldest to newest):\n{history_text}")
        parts.append("Return JSON only.")
        user_text = "\n".join(parts)
        image_paths = []
        if current_image_path:
            image_paths.append(current_image_path)
        image_paths.extend(extra_image_paths or [])
        raw = self.llm_client.chat(
            model=self.model,
            system_prompt=EXECUTOR_SYSTEM_PROMPT,
            user_text=user_text,
            image_paths=image_paths or None,
            temperature=self.runtime.temperature,
            max_tokens=self.runtime.max_tokens,
            force_json=True,
        )
        action = parse_executor_action(raw)
        return action


class EvaluatorAgent:
    """局部评估 Agent：只评估当前步 before/after 图像，不负责重新规划。"""

    def __init__(self, llm_client, model: str, runtime: AgentRuntime) -> None:
        self.llm_client = llm_client
        self.model = model
        self.runtime = runtime

    def run(
        self,
        *,
        instruction: str,
        edited_image_path: str | None,
        context_image_paths: list[str] | None = None,
        original_instruction: str | None = None,
    ) -> EvaluatorResult:
        image_paths = []
        image_paths.extend(context_image_paths or [])
        if edited_image_path:
            image_paths.append(edited_image_path)
        image_manifest = "\n".join(
            [
                f"{idx + 1}. edited transition visualization: {path}"
                for idx, path in enumerate(image_paths)
            ]
        ) or "(none)"
        user_text = (
            f"Original user instruction:\n{original_instruction or instruction}\n\n"
            f"Target local instruction:\n{instruction}\n\n"
            "Attached image order:\n"
            f"{image_manifest}\n"
            "Evaluate this transition visualization against the instruction. The image itself shows the current step's before/after movement path and final placement.\n"
            "Treat object identity, direct support/relation, visibility, and physical plausibility as hard requirements. "
            "Approximate region words introduced only by the local plan, such as visible/open/front-left/upper-middle, "
            "are soft preferences unless the original user instruction explicitly required that exact region.\n"
            "Return JSON only."
        )
        raw = self.llm_client.chat(
            model=self.model,
            system_prompt=EVALUATOR_SYSTEM_PROMPT,
            user_text=user_text,
            image_paths=image_paths or None,
            temperature=self.runtime.temperature,
            max_tokens=self.runtime.max_tokens,
            force_json=True,
        )
        return parse_evaluator_output(raw)
