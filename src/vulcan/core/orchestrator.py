from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict
from datetime import datetime
from math import floor
from pathlib import Path
from typing import Any
import yaml
from .models import AppConfig, AttemptContext, AttemptSummary, TaskSpec
from .summary import RunSummaryBuilder
from vulcan.agents.agents import AgentRuntime, EvaluatorAgent, ExecutorAgent, PlannerAgent
from vulcan.agents.openai_compat import OpenAICompatClient
from vulcan.blender.mcp_client import BlenderMCPClient
from vulcan.executor.fallback import ExecutorFallbackBuilder
from vulcan.executor.session import ExecutorSessionRunner
from vulcan.executor.tools import ExecutorToolRunner
from vulcan.utils.constraint_utils import close_to_pix_coordinate, support_object_names_from_constraints
from vulcan.utils.parsers import find_object_name_in_constraints
from vulcan.utils.rendering import RenderManager
from vulcan.utils.run_logging import RunLogger
from vulcan.utils.scene_index import SceneIndex


class M2Orchestrator:
    def __init__(self, config: AppConfig, task: TaskSpec, output_root: str | Path) -> None:
        self.config = config
        self.task = task
        self.output_root = Path(output_root).resolve()

        self.logger: RunLogger | None = None
        self.llm = OpenAICompatClient(
            base_url=self.config.model.base_url,
            api_key=self.config.model.api_key,
            timeout_sec=self.config.model.timeout_sec,
            enable_thinking=self.config.model.enable_thinking,
            thinking_budget=self.config.model.thinking_budget,
        )
        runtime = AgentRuntime(
            temperature=self.config.model.temperature,
            max_tokens=self.config.model.max_tokens,
        )
        self.planner = PlannerAgent(self.llm, self.config.model.planner_model, runtime)
        self.executor = ExecutorAgent(self.llm, self.config.model.executor_model, runtime)
        self.evaluators = [
            EvaluatorAgent(self.llm, self.config.model.evaluator_model, runtime)
            for _ in range(max(1, self.config.search.evaluators_per_step))
        ]
        self.mcp = BlenderMCPClient(
            host=self.config.runtime.mcp_host,
            port=self.config.runtime.mcp_port,
            timeout_sec=self.config.model.timeout_sec,
        )
        self.render_quality = str(self.config.runtime.render_quality or "default")
        self.executor_tools = ExecutorToolRunner(
            self.mcp,
            int(self.config.runtime.agent_image_max_size),
            render_quality=self.render_quality,
        )
        self.executor_fallback = ExecutorFallbackBuilder()
        self.render_max_size = int(self.config.runtime.agent_image_max_size)
        self.scene_index = SceneIndex()
        self.renderer = RenderManager(
            self.mcp,
            render_max_size=self.render_max_size,
            render_quality=self.render_quality,
        )

    @property
    def _scene_object_names(self) -> list[str]:
        return self.scene_index.object_names

    @property
    def _scene_object_name_set(self) -> set[str]:
        return self.scene_index.object_name_set

    @property
    def _scene_object_details(self) -> dict[str, dict[str, Any]]:
        return self.scene_index.object_details

    def _run_dir(self) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.output_root / f"{self.task.task_id}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _write_config_snapshot(self, run_dir: Path) -> None:
        payload = {
            "runtime": asdict(self.config.runtime),
            "model": asdict(self.config.model),
            "search": asdict(self.config.search),
            "solver": asdict(self.config.solver),
            "task": asdict(self.task),
        }
        out = run_dir / "config.snapshot.yaml"
        if yaml is not None:
            out.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        else:
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _clip01(v: float) -> float:
        """目标回归 0 - 1"""
        return max(0.0, min(1.0, float(v)))

    def _ensure_render_file(self, expected_path: Path, render_result: dict[str, Any]) -> Path:
        return self.renderer.ensure_render_file(expected_path, render_result)

    def _annotate_grid(self, image_path: Path, grid_divisions: int = 10) -> None:
        self.renderer.annotate_grid(image_path, grid_divisions=grid_divisions)

    def _render_scene(self, path: Path) -> dict[str, Any]:
        return self.renderer.render_scene(path)

    def _render_transition_visualization(self, path: Path, object_name: str, start_matrix: list[list[float]]) -> dict[str, Any]:
        return self.renderer.render_transition_visualization(
            path,
            object_name=object_name,
            start_matrix=start_matrix,
        )

    def _render_highlight_for_evaluation(self, path: Path, object_name: str) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        res = self.mcp.render_with_highlight(
            [object_name],
            str(path.resolve()),
            max_size=self.renderer.render_max_size,
            render_quality=self.renderer.render_quality,
        )
        self._ensure_render_file(path, res)
        self._annotate_grid(path)
        return res

    @staticmethod
    def _extract_object_matrix_from_state(state: dict[str, Any], object_name: str) -> list[list[float]] | None:
        """
        Return the 4x4 world transform matrix of the specified object from a state snapshot.

        Searches `state["objects"]` for a matching object name and returns its
        `matrix_world` if valid, otherwise returns None.
        """
        items = state.get("objects")
        if not isinstance(items, list):
            return None
        for item in items:
            if not isinstance(item, dict):
                continue
            if str(item.get("name")) != str(object_name):
                continue
            mat = item.get("matrix_world")
            if isinstance(mat, list) and len(mat) == 4:
                return mat
        return None

    def _capture_snapshot(self) -> dict[str, Any]:
        """保存当前场景的 world matrix"""
        snap = self.mcp.capture_scene_state()
        state = snap.get("state")
        if not isinstance(state, dict):
            raise RuntimeError(f"Invalid capture_scene_state payload: {snap}")
        return state

    def _restore_snapshot(self, state: dict[str, Any]) -> dict[str, Any]:
        """恢复保存的场景的 world matrix"""
        return self.mcp.restore_scene_state(state)

    @staticmethod
    def _norm_object_key(value: str) -> str:
        return SceneIndex.norm_object_key(value)

    @staticmethod
    def _support_like_object_name(value: str) -> bool:
        return SceneIndex.support_like_object_name(value)

    def _unique_scene_name_for_key(self, key: str) -> str | None:
        return self.scene_index.unique_scene_name_for_key(key)

    def _infer_requested_scene_object(self, instruction: str) -> str | None:
        return self.scene_index.infer_requested_scene_object(instruction)

    def _canonical_scene_object_name(self, name: str) -> str | None:
        return self.scene_index.canonical_scene_object_name(name)

    def _canonical_plane_name(self, plane_name: str) -> tuple[str, dict[str, str] | None]:
        return self.scene_index.canonical_plane_name(plane_name)

    def _canonicalize_constraints_for_scene(
        self,
        constraints: list[Any],
        updated_instruction: str,
    ) -> tuple[list[Any], list[dict[str, str]]]:
        rewrites: list[dict[str, str]] = []
        requested_object = self._infer_requested_scene_object(updated_instruction)
        requested_support = self._requested_direct_support(updated_instruction)
        out: list[Any] = []
        has_contact = False
        has_no_overhang = False

        for item in constraints:
            if not isinstance(item, list) or not item:
                out.append(item)
                continue
            ctype = str(item[0]).strip()
            key = ctype.lower().replace("_", "")
            args = list(item[1:])

            if key == "objectname" and args:
                original = str(args[0])
                canonical = self._canonical_scene_object_name(original)
                # 仅当 Executor 选的对象名不在场景中时，才用指令推断的对象名替换。
                # 避免把 Executor 明确指定的"Pillow"错误改写为指令中提到的支撑物"Bed"。
                if canonical is None and requested_object is not None:
                    canonical = self._canonical_scene_object_name(requested_object)
                if canonical and canonical != original:
                    args[0] = canonical
                    rewrites.append({"from": original, "to": canonical, "reason": "canonical_object_name"})
                out.append([ctype] + args)
                continue

            if key in {"contact", "nooverhang"} and len(args) >= 2:
                has_contact = has_contact or key == "contact"
                has_no_overhang = has_no_overhang or key == "nooverhang"
                fixed_plane, rewrite = self._canonical_plane_name(str(args[1]))
                if requested_support:
                    desired_plane = f"{requested_support}_up"
                    if fixed_plane != desired_plane:
                        rewrites.append({
                            "from": fixed_plane,
                            "to": desired_plane,
                            "reason": "requested_direct_support",
                        })
                        fixed_plane = desired_plane
                args[1] = fixed_plane
                if rewrite:
                    rewrites.append(rewrite)
                out.append([ctype] + args)
                continue

            out.append(item)

        if requested_support:
            plane = f"{requested_support}_up"
            if not has_contact:
                out.append(["Contact", "down", plane])
                rewrites.append({"from": "", "to": plane, "reason": "added_missing_support_contact"})
            if not has_no_overhang:
                out.append(["NoOverhang", "down", plane, "center"])
                rewrites.append({"from": "", "to": plane, "reason": "added_missing_support_no_overhang"})

        return out, rewrites

    def _constraints_require_fallback(self, constraints: list[Any], updated_instruction: str) -> str | None:
        moved_obj = find_object_name_in_constraints(constraints)
        if not moved_obj:
            return "missing_object_name"
        if moved_obj not in self._scene_object_name_set:
            return f"object_not_mesh_or_unknown:{moved_obj}"
        for item in constraints:
            if not isinstance(item, list) or len(item) < 3:
                continue
            key = str(item[0]).strip().lower().replace("_", "")
            if key not in {"contact", "nooverhang"}:
                continue
            plane_name = str(item[2])
            if self.executor_fallback._is_background_like_plane(plane_name, self._scene_object_details):
                return f"support_plane_is_background:{plane_name}"
        return None

    @staticmethod
    def _history_depth(
        history_edits: list[str],
        history_renders: list[str],
        scene_snapshots: list[dict[str, Any]],
    ) -> int:
        depth = len(history_edits)
        if len(history_renders) != depth + 1:
            raise RuntimeError(
                f"history_renders invariant broken: renders={len(history_renders)}, edits={depth}"
            )
        if len(scene_snapshots) != depth + 1:
            raise RuntimeError(
                f"scene_snapshots invariant broken: snapshots={len(scene_snapshots)}, edits={depth}"
            )
        return depth

    @classmethod
    def _restore_history_depth(
        cls,
        *,
        restore_depth: int,
        history_edits: list[str],
        history_renders: list[str],
        scene_snapshots: list[dict[str, Any]],
    ) -> tuple[list[str], list[str], list[dict[str, Any]], int]:
        depth = cls._history_depth(history_edits, history_renders, scene_snapshots)
        restore_depth = max(0, min(int(restore_depth), depth))
        keep_states = restore_depth + 1
        next_step = restore_depth + 1
        return (
            history_edits[:restore_depth],
            history_renders[:keep_states],
            scene_snapshots[:keep_states],
            next_step,
        )

    @staticmethod
    def _close_to_pix_coordinate(constraints: list[Any]) -> list[float] | None:
        return close_to_pix_coordinate(constraints)

    @staticmethod
    def _support_object_names_from_constraints(constraints: list[Any]) -> list[str]:
        return support_object_names_from_constraints(constraints)

    def _requested_direct_support(self, updated_instruction: str) -> str | None:
        instruction_l = str(updated_instruction or "").lower()
        # 通用 "on/onto/upon <surface>" 模式，不仅限 rug/floor
        m = re.search(r"\b(?:on|onto|upon)\s+(?:the\s+)?([a-z0-9_]+(?:\s+[a-z0-9_]+)?)\b", instruction_l)
        if m:
            surface_word = m.group(1).strip()
            # 排除部分非支撑面词语
            if surface_word in {"top", "side", "bottom", "edge", "corner", "front", "back", "center"}:
                return None
            canonical = self._canonical_scene_object_name(surface_word)
            if canonical:
                return canonical
            # 模糊匹配场景中的对象名
            for name in self._scene_object_names:
                key = self._norm_object_key(name)
                surface_key = self._norm_object_key(surface_word)
                if surface_key and (surface_key == key or surface_key in key or key in surface_key):
                    return name
        return None

    @staticmethod
    def _is_target_exposure_background_name(name: str) -> bool:
        n = re.sub(r"[^a-z0-9]+", " ", str(name).lower())
        return any(token in f" {n} " for token in (" window", " wall", " curtain", " frame", " rod"))

    @staticmethod
    def _detail_bbox(detail: Any) -> tuple[list[float], list[float]] | None:
        if not isinstance(detail, dict):
            return None
        mn = detail.get("world_bbox_min")
        mx = detail.get("world_bbox_max")
        if isinstance(mn, list) and isinstance(mx, list) and len(mn) >= 3 and len(mx) >= 3:
            try:
                return [float(v) for v in mn[:3]], [float(v) for v in mx[:3]]
            except Exception:
                return None
        return None

    @classmethod
    def _is_projected_cover_obstacle(
        cls,
        *,
        detail: Any,
        support_detail: Any,
        overlap: float,
        area_size: float,
    ) -> tuple[bool, str | None]:
        bbox = cls._detail_bbox(detail)
        support_bbox = cls._detail_bbox(support_detail)
        if bbox is None or support_bbox is None:
            return False, None
        mn, mx = bbox
        support_mn, support_mx = support_bbox
        height = max(0.0, mx[2] - mn[2])
        support_top = max(support_mn[2], support_mx[2])
        cover_ratio = float(overlap) / max(float(area_size), 1e-6)
        # A pure projection is a blocker only when it substantially covers the
        # target patch and belongs to a real raised object over the support.
        if cover_ratio < 0.35:
            return False, None
        if height < 0.12:
            return False, None
        if mx[2] <= support_top + 0.06:
            return False, None
        return True, f"projected_cover:ratio={cover_ratio:.2f},height={height:.2f},support_top={support_top:.2f}"

    def _check_target_exposure(
        self,
        *,
        constraints: list[Any],
        updated_instruction: str,
        moved_obj: str | None,
    ) -> dict[str, Any]:
        support = self._requested_direct_support(updated_instruction)
        coord = self._close_to_pix_coordinate(constraints)
        if not support or not coord:
            return {"checked": False, "ok": True}
        cx, cy = float(coord[0]), float(coord[1])
        radius = 0.055
        probe = self.mcp.list_objects_in_area(
            self._clip01(cx - radius),
            self._clip01(cy - radius),
            self._clip01(cx + radius),
            self._clip01(cy + radius),
            samples=24,
            max_distance=1000.0,
        )
        overlaps = probe.get("projected_overlap", {})
        hit_frequency = probe.get("hit_frequency", {})
        details = probe.get("object_details", {})
        support_detail = details.get(support) if isinstance(details, dict) else None
        area = probe.get("area")
        if isinstance(area, list) and len(area) >= 4:
            try:
                area_size = max(0.0, float(area[2]) - float(area[0])) * max(0.0, float(area[3]) - float(area[1]))
            except Exception:
                area_size = (radius * 2.0) ** 2
        else:
            area_size = (radius * 2.0) ** 2
        ignored = {support}
        if moved_obj:
            ignored.add(moved_obj)
        obstacles: list[dict[str, Any]] = []
        projected_warnings: list[dict[str, Any]] = []
        if isinstance(overlaps, dict):
            for name, value in overlaps.items():
                obj_name = str(name)
                if obj_name in ignored or self._is_target_exposure_background_name(obj_name):
                    continue
                if obj_name != support and self._support_like_object_name(obj_name):
                    detail = details.get(obj_name) if isinstance(details, dict) else None
                    dims = detail.get("world_dimensions") if isinstance(detail, dict) else None
                    if isinstance(dims, list) and len(dims) >= 3:
                        try:
                            dx, dy, dz = [float(v) for v in dims[:3]]
                        except Exception:
                            dx = dy = dz = 0.0
                        if dz <= 0.2 and max(dx, dy) >= 4.0:
                            continue
                try:
                    overlap = float(value or 0.0)
                except Exception:
                    overlap = 0.0
                if overlap < 0.0006:
                    continue
                detail = details.get(obj_name) if isinstance(details, dict) else None
                item = {
                    "name": obj_name,
                    "projected_overlap": overlap,
                    "projected_bbox": detail.get("projected_bbox") if isinstance(detail, dict) else None,
                }
                try:
                    hits = int(hit_frequency.get(obj_name, 0)) if isinstance(hit_frequency, dict) else 0
                except Exception:
                    hits = 0
                item["hit_frequency"] = hits
                if hits > 0:
                    item["reason"] = "ray_hit"
                    obstacles.append(item)
                else:
                    is_cover, reason = self._is_projected_cover_obstacle(
                        detail=detail,
                        support_detail=support_detail,
                        overlap=overlap,
                        area_size=area_size,
                    )
                    if is_cover:
                        item["reason"] = reason
                        obstacles.append(item)
                    else:
                        projected_warnings.append(item)
        obstacles.sort(key=lambda x: float(x.get("projected_overlap", 0.0)), reverse=True)
        projected_warnings.sort(key=lambda x: float(x.get("projected_overlap", 0.0)), reverse=True)
        return {
            "checked": True,
            "ok": not obstacles,
            "support": support,
            "coordinate": [cx, cy],
            "obstacles": obstacles[:8],
            "projected_warnings": projected_warnings[:8],
            "probe": probe,
        }

    @staticmethod
    def _soft_region_evaluator_rescue(
        evaluator_results: list[Any],
        *,
        target_exposure_ok: bool,
        visibility_ok: bool,
        constraints: list[Any],
    ) -> bool:
        """Allow a geometry-valid step through when evaluators only object to soft region wording."""
        if not evaluator_results or not target_exposure_ok or not visibility_ok:
            return False
        if not any(getattr(res, "score", 0) > 0 for res in evaluator_results):
            return False
        if any(getattr(res, "score", 0) <= -2 for res in evaluator_results):
            return False
        has_contact = any(
            isinstance(item, list)
            and item
            and str(item[0]).lower() == "contact"
            and len(item) >= 3
            for item in constraints
        )
        if not has_contact:
            return False
        text = " ".join(str(getattr(res, "rationale", "") or "").lower() for res in evaluator_results)
        hard_failure_terms = (
            "not visible",
            "not identifiable",
            "missing",
            "wrong object",
            "wrong support",
            "wrong direct relation",
            "not on",
            "still on",
            "remains on",
            "not performed",
            "floating",
            "collision",
            "colliding",
            "clipping",
            "penetrat",
            "severe occlusion",
        )
        return not any(term in text for term in hard_failure_terms)

    @staticmethod
    def _first_local_action(instruction: str) -> tuple[str, bool]:
        text = str(instruction or "").strip()
        if not text:
            return text, False
        splitter = re.compile(
            r"\s+(?:and\s+then|then|and|,)\s+"
            r"(?=(?:move|put|place|set|rotate|turn|shift|slide|bring|push|pull)\b)",
            flags=re.IGNORECASE,
        )
        parts = [part.strip(" .;") for part in splitter.split(text) if part.strip(" .;")]
        if len(parts) <= 1:
            return text, False
        first = parts[0]
        if not re.match(
            r"^(?:move|put|place|set|rotate|turn|shift|slide|bring|push|pull)\b",
            first,
            flags=re.IGNORECASE,
        ):
            first = "Move " + first
        if text.endswith("."):
            first += "."
        return first, True

    @staticmethod
    def _needs_initial_finish_guard(instruction: str, history_edits: list[str]) -> bool:
        if history_edits:
            return False
        return bool(
            re.search(
                r"\b(?:move|put|place|set|rotate|turn|shift|slide|bring|push|pull)\b",
                str(instruction or ""),
                flags=re.IGNORECASE,
            )
        )

    def _run_executor_interactive(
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
    ) -> tuple[list[Any], list[dict[str, Any]], list[str], list[str], bool]:
        """
        Executor 的 ReAct 式局部执行循环。

        论文流程是"视觉选择 -> 约束构造 -> 求解器优化"。这里让 Executor 多轮调用
        视觉工具收集证据；一旦输出 final_constraints，Orchestrator 再把约束交给
        Blender 侧 solver，避免模型直接修改 3D 位姿。
        """
        result = ExecutorSessionRunner(
            executor=self.executor,
            tools=self.executor_tools,
            fallback_builder=self.executor_fallback,
            scene_index=self.scene_index,
            enable_fallback=bool(self.config.search.enable_executor_fallback),
            logger=self.logger,
            max_rounds=5,
        ).run(
            step_dir=step_dir,
            step=step,
            visit=visit,
            attempt_idx=attempt_idx,
            updated_instruction=updated_instruction,
            coordinate=coordinate,
            source_hint=source_hint,
            source_coordinate=source_coordinate,
            target_coordinate=target_coordinate,
            before_render=before_render,
            attempt_context_text=attempt_context_text,
        )
        return (
            result.constraints,
            result.tool_history,
            result.extra_image_paths,
            result.raw_rounds,
            result.fallback_constraints_used,
        )

        # 工程兜底：避免模型持续 tool_call 导致 executor_invalid。
        # 该分支会写入 summary.deviations，便于区分论文主流程和容错路径。

    def _accumulate_attempt_context(
        self,
        *,
        attempt_ctx: AttemptContext,
        attempt_idx: int,
        constraints: list[Any],
        tool_history: list[dict[str, Any]],
        solve: dict[str, Any],
        evaluator_results: list[Any],
        avg_score: float,
        collision: dict[str, Any],
        floating: dict[str, Any],
        newly_floating: list[str],
        visibility: dict[str, Any],
        validations_ok: bool,
        floating_check_ok: bool,
        semantic_ok: bool,
        solve_error: str | None,
        target_exposure: dict[str, Any] | None = None,
    ) -> None:
        """从失败的 attempt 中提取关键发现，供后续 attempt 参考避免重复错误。"""
        # 确定失败原因
        failure_reasons: list[str] = []
        if solve_error or not solve.get("success"):
            failure_reasons.append("solver_failed")
        elif not validations_ok:
            failure_reasons.append("validation_failed")
        if collision.get("collided", False):
            failure_reasons.append("collision")
        if newly_floating or not floating_check_ok:
            failure_reasons.append("floating")
        if not semantic_ok:
            failure_reasons.append("evaluator_rejected")
        if not visibility.get("visible", True):
            failure_reasons.append("object_not_visible")

        verdicts = [str(getattr(r, 'verdict', '')) for r in evaluator_results] if evaluator_results else []

        summary = AttemptSummary(
            attempt_idx=attempt_idx,
            constraints=list(constraints),
            solve_success=bool(solve.get("success")),
            solve_error=solve_error,
            failure_reason=", ".join(failure_reasons) if failure_reasons else "unknown",
            evaluator_verdicts=verdicts,
            avg_score=float(avg_score),
        )
        attempt_ctx.previous_attempts.append(summary)

        # 记录被遮挡的目标坐标，让 Executor 在后续 attempt 中主动调整 CloseToPix
        if isinstance(target_exposure, dict) and target_exposure.get("checked") and not target_exposure.get("ok"):
            obstacles = target_exposure.get("obstacles") or []
            coord = target_exposure.get("coordinate")
            support = target_exposure.get("support", "")
            obstruction_names = [
                str(item.get("name"))
                for item in obstacles
                if isinstance(item, dict) and item.get("name")
            ]
            if coord is not None and obstruction_names:
                entry = {
                    "coordinate": [round(float(coord[0]), 3), round(float(coord[1]), 3)],
                    "obstructions": obstruction_names,
                    "support": str(support),
                }
                # 避免重复
                seen = False
                for existing in attempt_ctx.obstructed_coordinates:
                    if existing.get("coordinate") == entry["coordinate"]:
                        seen = True
                        break
                if not seen:
                    attempt_ctx.obstructed_coordinates.append(entry)

        # 从 tool_history 中提取关键发现
        for item in tool_history:
            name = str(item.get("name", ""))
            result = item.get("result") or {}
            payload = result.get("result") if isinstance(result, dict) else None
            if not isinstance(payload, dict):
                continue

            # 确认物体
            obj_name = payload.get("object_name")
            if isinstance(obj_name, str) and obj_name.strip():
                norm = self._norm_object_key(obj_name)
                if obj_name not in attempt_ctx.confirmed_objects.values():
                    attempt_ctx.confirmed_objects.setdefault(f"object_{norm}", obj_name)

            # 记录平面
            plane_name = payload.get("plane_name")
            if isinstance(plane_name, str) and plane_name.strip():
                if plane_name not in attempt_ctx.found_planes:
                    attempt_ctx.found_planes.append(plane_name)

            # 记录 ray_probe miss
            if name == "ray_probe" and payload.get("hit") is False:
                coord = item.get("args", {})
                cx = coord.get("x", "?")
                cy = coord.get("y", "?")
                coord_str = f"[{cx:.2f}, {cy:.2f}]" if isinstance(cx, (int, float)) and isinstance(cy, (int, float)) else f"({cx},{cy})"
                if coord_str not in attempt_ctx.probe_miss_coords:
                    attempt_ctx.probe_miss_coords.append(coord_str)

            # 从 list_objects_in_area 提取物体
            obj_names = payload.get("object_names")
            if isinstance(obj_names, list):
                for on in obj_names:
                    if isinstance(on, str) and on.strip():
                        norm = self._norm_object_key(on)
                        if on not in attempt_ctx.confirmed_objects.values():
                            attempt_ctx.confirmed_objects.setdefault(f"found_in_area_{norm}", on)

    def run(self) -> dict:
        run_dir = self._run_dir()
        self.logger = RunLogger(run_dir, enabled=bool(self.config.runtime.enable_run_logs))
        self.llm.set_logger(self.logger)
        self.executor_tools = ExecutorToolRunner(
            self.mcp,
            self.render_max_size,
            render_quality=self.render_quality,
            logger=self.logger,
        )
        self._write_config_snapshot(run_dir)

        step_records: list[dict] = []
        history_edits: list[str] = []

        max_steps = int(self.task.max_steps or self.config.search.max_steps)
        attempts_per_step = max(1, int(self.config.search.attempts_per_step))
        scene_info = self.mcp.get_scene_info()
        self.scene_index = SceneIndex.from_scene_info(scene_info if isinstance(scene_info, dict) else {})
        baseline = self.mcp.set_grounded_baseline()

        final_state = "failed"
        backtrack_count = 0
        collision_fail_count = 0
        floating_fail_count = 0
        step_visit_count: dict[int, int] = {}
        step_visit_context: dict[int, str] = {}  # step → 前次 visit 失败摘要

        step_planner_context: dict[int, str] = {}
        step_planner_decisions: dict[int, Any] = {}
        visit_sequence = 0

        initial_render = run_dir / "initial_render.png"
        self._render_scene(initial_render)
        history_renders: list[str] = [str(initial_render.resolve())]
        initial_high_render_path: Path | None = run_dir / "initial_high_render.png"
        try:
            initial_high_render_result = self.renderer.render_scene(
                initial_high_render_path,
                quality="high",
                annotate=False,
            )
            (run_dir / "initial_high_render_info.json").write_text(
                json.dumps(initial_high_render_result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            import traceback

            traceback.print_exc()
            initial_high_render_path = None

        scene_snapshots: list[dict[str, Any]] = [self._capture_snapshot()]
        max_depth_reached = 0
        anchor_depth = 0

        step = 1
        max_iterations = max(8, max_steps * max(2, attempts_per_step) * 4)
        iterations = 0

        while step <= max_steps and iterations < max_iterations:
            iterations += 1
            current_depth = self._history_depth(history_edits, history_renders, scene_snapshots)
            expected_step = current_depth + 1
            if step != expected_step:
                raise RuntimeError(f"Search state invariant broken: step={step}, expected_step={expected_step}")

            step_visit_count[step] = step_visit_count.get(step, 0) + 1
            visit_idx = step_visit_count[step]
            visit_sequence += 1
            step_dir = run_dir / f"{visit_sequence:03d}_step_{step:02d}_visit_{visit_idx:02d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            step_start_state = scene_snapshots[current_depth]

            if current_depth > 0:
                before_render = step_dir / "before_render.png"
                self._render_scene(before_render)
                planner_images = list(history_renders)
            else:
                # Step 1 current scene is exactly S0, already rendered as initial_render.
                before_render = Path(history_renders[0])
                planner_images = list(history_renders)

            # Planner 接收全局历史上下文：初始图 + 已接受步骤的轨迹图。
            # 不额外提供当前 before_render，避免把当前静态图和历史轨迹图混在一起。
            # Planner receives only global history visuals: initial scene plus
            # accepted transition visualizations. The current before_render is kept
            # for Executor/Evaluator context and is not sent to Planner.
            planner_context_parts: list[str] = []
            if step in step_planner_context:
                planner_context_parts.append(step_planner_context[step])
            if visit_idx > 1 and step in step_visit_context:
                planner_context_parts.append(step_visit_context[step])
            visit_ctx = "\n\n".join(planner_context_parts)
            carried_decision = step_planner_decisions.get(step) if visit_idx == 1 else None
            if carried_decision is not None:
                decision = carried_decision
                (step_dir / "planner_decision_source.txt").write_text(
                    "carried_from_previous_completion_check",
                    encoding="utf-8",
                )
            else:
                decision = self.planner.run(
                    task_mode=self.task.mode,
                    instruction=self.task.instruction,
                    per_step_instructions=self.task.per_step_instructions,
                    current_step=step,
                    max_steps=max_steps,
                    history_edits=history_edits,
                    history_image_paths=planner_images,
                    visit_context_text=visit_ctx,
                )
            (step_dir / "planner_raw.txt").write_text(decision.raw_text, encoding="utf-8")

            if decision.status == "finished":
                if self._needs_initial_finish_guard(self.task.instruction, history_edits):
                    guard_context = (
                        "Initial-finished guard: you returned finished before any edit was executed. "
                        "Re-check the original instruction strictly. If the instruction requests an object on a named "
                        "support, the object must be directly on that support, not on an intermediate object above it. "
                        "If any requested move is not visibly satisfied, return status edited for exactly one remaining move."
                    )
                    guard_decision = self.planner.run(
                        task_mode=self.task.mode,
                        instruction=self.task.instruction,
                        per_step_instructions=self.task.per_step_instructions,
                        current_step=step,
                        max_steps=max_steps,
                        history_edits=history_edits,
                        history_image_paths=planner_images,
                        visit_context_text=guard_context,
                    )
                    (step_dir / "planner_finish_guard_raw.txt").write_text(
                        guard_decision.raw_text,
                        encoding="utf-8",
                    )
                    if guard_decision.status != "finished":
                        decision = guard_decision
                        (step_dir / "planner_raw.txt").write_text(decision.raw_text, encoding="utf-8")
                    else:
                        final_state = "complete"
                        step_records.append({"step": step, "visit": visit_idx, "status": "finished"})
                        break
                else:
                    final_state = "complete"
                    step_records.append({"step": step, "visit": visit_idx, "status": "finished"})
                    break

            if decision.status == "finished":
                final_state = "complete"
                step_records.append({"step": step, "visit": visit_idx, "status": "finished"})
                break
            if decision.status == "impossible":
                final_state = "impossible"
                step_records.append({"step": step, "visit": visit_idx, "status": "impossible"})
                break
            if decision.status != "edited" or not decision.updated_instruction or decision.coordinate is None:
                step_records.append(
                    {
                        "step": step,
                        "visit": visit_idx,
                        "status": "planner_invalid",
                        "planner_raw": decision.raw_text,
                    }
                )
                if step <= 1:
                    final_state = "failed"
                    break
                anchor_depth = floor(anchor_depth / 2)
                restore_depth = max(0, min(anchor_depth, len(history_edits)))
                self._restore_snapshot(scene_snapshots[restore_depth])
                history_edits, history_renders, scene_snapshots, step = self._restore_history_depth(
                    restore_depth=restore_depth,
                    history_edits=history_edits,
                    history_renders=history_renders,
                    scene_snapshots=scene_snapshots,
                )
                backtrack_count += 1
                continue

            if self.task.mode == "general":
                local_instruction, was_split = self._first_local_action(decision.updated_instruction)
                if was_split:
                    rewrite = {
                        "from": decision.updated_instruction,
                        "to": local_instruction,
                        "reason": "split_multi_action_general_step",
                    }
                    (step_dir / "planner_instruction_rewrite.json").write_text(
                        json.dumps(rewrite, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    decision.updated_instruction = local_instruction

            attempt_records: list[dict[str, Any]] = []
            accepted_attempt: dict[str, Any] | None = None
            attempt_ctx = AttemptContext()
            seen_constraint_keys: set[str] = set()
            for attempt_idx in range(1, attempts_per_step + 1):
                attempt_context_text = attempt_ctx.format_for_prompt()
                constraints, tool_history, extra_images, executor_raw_rounds, fallback_constraints_used \
                = self._run_executor_interactive(
                    step_dir=step_dir,
                    step=step,
                    visit=visit_idx,
                    attempt_idx=attempt_idx,
                    updated_instruction=decision.updated_instruction,
                    coordinate=decision.coordinate,
                    source_hint=decision.source_hint,
                    source_coordinate=decision.source_coordinate,
                    target_coordinate=decision.target_coordinate,
                    before_render=before_render,
                    attempt_context_text=attempt_context_text,
                )
                constraint_rewrites: list[dict[str, str]] = []
                if constraints:
                    constraints, constraint_rewrites = self._canonicalize_constraints_for_scene(
                        constraints,
                        decision.updated_instruction,
                    )
                    fallback_reason = self._constraints_require_fallback(constraints, decision.updated_instruction)
                    if fallback_reason and bool(self.config.search.enable_executor_fallback):
                        fallback_constraints_used = True
                        preserve_object_name = find_object_name_in_constraints(constraints)
                        preserve_coordinate = self._close_to_pix_coordinate(constraints)
                        preserve_clear_constraints = (
                            bool(preserve_object_name)
                            and preserve_object_name in self._scene_object_name_set
                            and preserve_coordinate is not None
                        )
                        constraint_rewrites.append({
                            "from": str(constraints),
                            "to": "",
                            "reason": (
                                f"fallback_repair_support_preserve_object_coordinate:{fallback_reason}"
                                if preserve_clear_constraints
                                else f"fallback_rebuild:{fallback_reason}"
                            ),
                        })
                        constraints = self.executor_fallback.build(
                            updated_instruction=decision.updated_instruction,
                            coordinate=decision.coordinate,
                            scene_object_names=self._scene_object_names,
                            tool_history=tool_history,
                            scene_object_details=self._scene_object_details,
                            preserve_object_name=preserve_object_name if preserve_clear_constraints else None,
                            preserve_coordinate=preserve_coordinate if preserve_clear_constraints else None,
                        )
                        constraints, fallback_rewrites = self._canonicalize_constraints_for_scene(
                            constraints,
                            decision.updated_instruction,
                        )
                        constraint_rewrites.extend(fallback_rewrites)
                (step_dir / f"executor_raw_attempt_{attempt_idx:02d}.txt").write_text(
                    "\n\n".join(executor_raw_rounds),
                    encoding="utf-8",
                )
                (step_dir / f"constraints_attempt_{attempt_idx:02d}.json").write_text(
                    json.dumps(constraints, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                constraint_key = json.dumps(constraints, ensure_ascii=False, sort_keys=True)
                if constraints and constraint_key in seen_constraint_keys:
                    attempt_record = {
                        "attempt": attempt_idx,
                        "status": "duplicate_constraints",
                        "fallback_constraints_used": bool(fallback_constraints_used),
                        "tool_history": tool_history,
                        "executor_raw_rounds": executor_raw_rounds,
                        "constraint_rewrites": constraint_rewrites,
                        "constraints": constraints,
                        "solve": {"success": False, "message": "duplicate_constraints_skipped"},
                        "solve_error": "duplicate_constraints_skipped",
                        "avg_evaluator_score": -99.0,
                        "evaluator_results": [],
                        "collision": {},
                        "floating": {},
                        "visibility": {"checked": False, "visible": True},
                        "attempt_context": attempt_context_text,
                    }
                    attempt_records.append(attempt_record)
                    self._accumulate_attempt_context(
                        attempt_ctx=attempt_ctx,
                        attempt_idx=attempt_idx,
                        constraints=constraints,
                        tool_history=tool_history,
                        solve={"success": False, "message": "duplicate_constraints_skipped"},
                        evaluator_results=[],
                        avg_score=-99.0,
                        collision={},
                        floating={},
                        newly_floating=[],
                        visibility={"visible": True},
                        validations_ok=False,
                        floating_check_ok=True,
                        semantic_ok=False,
                        solve_error="duplicate_constraints_skipped",
                    )
                    continue
                if constraints:
                    seen_constraint_keys.add(constraint_key)
                if not constraints:
                    attempt_record = {
                        "attempt": attempt_idx,
                        "status": "executor_invalid",
                        "fallback_constraints_used": bool(fallback_constraints_used),
                        "tool_history": tool_history,
                        "executor_raw_rounds": executor_raw_rounds,
                        "attempt_context": attempt_context_text,
                    }
                    attempt_records.append(attempt_record)
                    self._accumulate_attempt_context(
                        attempt_ctx=attempt_ctx,
                        attempt_idx=attempt_idx,
                        constraints=[],
                        tool_history=tool_history,
                        solve={"success": False, "message": "executor_invalid"},
                        evaluator_results=[],
                        avg_score=-99.0,
                        collision={},
                        floating={},
                        newly_floating=[],
                        visibility={"visible": True},
                        validations_ok=False,
                        floating_check_ok=True,
                        semantic_ok=False,
                        solve_error="executor_invalid",
                    )
                    continue

                moved_obj = find_object_name_in_constraints(constraints)
                try:
                    target_exposure = self._check_target_exposure(
                        constraints=constraints,
                        updated_instruction=decision.updated_instruction,
                        moved_obj=moved_obj,
                    )
                except Exception as exc:
                    target_exposure = {
                        "checked": True,
                        "ok": False,
                        "error": f"target_exposure_check_exception: {exc}",
                    }
                if target_exposure.get("checked") and not target_exposure.get("ok"):
                    obstacle_names = [
                        str(item.get("name"))
                        for item in target_exposure.get("obstacles", [])
                        if isinstance(item, dict) and item.get("name")
                    ]
                    solve_error = "target_area_obstructed"
                    if obstacle_names:
                        solve_error += ":" + ",".join(obstacle_names[:4])
                    attempt_record = {
                        "attempt": attempt_idx,
                        "status": "rejected",
                        "fallback_constraints_used": bool(fallback_constraints_used),
                        "tool_history": tool_history,
                        "executor_raw_rounds": executor_raw_rounds,
                        "constraint_rewrites": constraint_rewrites,
                        "constraints": constraints,
                        "solve": {"success": False, "message": "target_area_obstructed"},
                        "solve_error": solve_error,
                        "avg_evaluator_score": -99.0,
                        "evaluator_results": [],
                        "collision": {},
                        "floating": {},
                        "visibility": {"checked": False, "visible": False},
                        "target_exposure": target_exposure,
                        "attempt_context": attempt_context_text,
                    }
                    attempt_records.append(attempt_record)
                    self._accumulate_attempt_context(
                        attempt_ctx=attempt_ctx,
                        attempt_idx=attempt_idx,
                        constraints=constraints,
                        tool_history=tool_history,
                        solve={"success": False, "message": "target_area_obstructed"},
                        evaluator_results=[],
                        avg_score=-99.0,
                        collision={},
                        floating={},
                        newly_floating=[],
                        visibility={"visible": False},
                        validations_ok=False,
                        floating_check_ok=True,
                        semantic_ok=False,
                        solve_error=solve_error,
                        target_exposure=target_exposure,
                    )
                    continue

                solve_error: str | None = None
                try:
                    solve = self.mcp.solve_constraints(
                        constraints=constraints,
                        coordinate=None,
                        sigma_pix=self.config.solver.sigma_pix,
                        samples=self.config.solver.samples,
                        tau=self.config.solver.tau,
                        collision_margin=self.config.solver.collision_margin,
                    )
                except Exception as exc:
                    solve_error = str(exc)
                    solve = {
                        "success": False,
                        "message": "solve_constraints_exception",
                        "error": solve_error,
                    }

                start_matrix = (
                    self._extract_object_matrix_from_state(step_start_state, moved_obj)
                    if moved_obj
                    else None
                )

                after_render = step_dir / f"attempt_{attempt_idx:02d}_after_render.png"
                eval_render = after_render
                transition_render: Path | None = None
                eval_highlight_render: Path | None = None
                if solve.get("success"):
                    self._render_scene(after_render)
                    if moved_obj:
                        eval_highlight_render = step_dir / f"attempt_{attempt_idx:02d}_eval_highlight.png"
                        try:
                            hl_res = self._render_highlight_for_evaluation(eval_highlight_render, moved_obj)
                            if hl_res.get("success"):
                                eval_render = eval_highlight_render
                            else:
                                eval_highlight_render = None
                        except Exception:
                            eval_highlight_render = None
                    if moved_obj and start_matrix:
                        transition_render = step_dir / f"attempt_{attempt_idx:02d}_transition.png"
                        vis_res = self._render_transition_visualization(
                            transition_render,
                            object_name=moved_obj,
                            start_matrix=start_matrix,
                        )
                        if vis_res.get("success"):
                            # Paper-aligned visual annotation: Evaluators judge the
                            # single-step edit from the transition visualization.
                            eval_render = transition_render
                        else:
                            transition_render = None

                evaluator_results = []
                avg_score = -99.0
                if solve.get("success"):
                    for idx, evaluator in enumerate(self.evaluators):
                        res = evaluator.run(
                            instruction=decision.updated_instruction,
                            original_instruction=self.task.instruction,
                            edited_image_path=str(eval_render.resolve()),
                            context_image_paths=[],
                        )
                        evaluator_results.append(res)
                        (step_dir / f"evaluator_{idx+1}_attempt_{attempt_idx:02d}.txt").write_text(
                            res.raw_text,
                            encoding="utf-8",
                        )
                    avg_score = sum(x.score for x in evaluator_results) / len(evaluator_results)
                (step_dir / f"attempt_{attempt_idx:02d}_eval.json").write_text(
                    json.dumps([asdict(x) for x in evaluator_results], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                # collision detect
                try:
                    collision_ignore_names = self._support_object_names_from_constraints(constraints)
                    collision = (
                        self.mcp.detect_collision(
                            moved_obj,
                            intersection_threshold=0.01,
                            ignore_object_names=collision_ignore_names,
                            ignore_structural=True,
                        )
                        if moved_obj
                        else self.mcp.detect_collision(intersection_threshold=0.01, ignore_structural=True)
                    )
                except Exception as exc:
                    collision = {"collided": True, "error": f"detect_collision_exception: {exc}"}

                # floating detect
                try:
                    floating = self.mcp.detect_floating(
                        compare_to_baseline=True,
                        auto_init_baseline=False,
                        ignore_ground_objects=True,
                    )
                except Exception as exc:
                    floating = {"floating": True, "error": f"detect_floating_exception: {exc}"}

                newly_floating = floating.get("newly_floating_objects", []) if isinstance(floating, dict) else []
                if not isinstance(newly_floating, list):
                    newly_floating = []

                floating_check_ok = isinstance(floating, dict) and not floating.get("error")
                validations = solve.get("validations") if isinstance(solve, dict) else {}
                validations_ok = bool(validations) and all(bool(v) for v in validations.values())

                visibility = {"checked": False, "visible": True}
                visibility_coord = self._close_to_pix_coordinate(constraints) or decision.coordinate
                if solve.get("success") and moved_obj and visibility_coord:
                    cx, cy = float(visibility_coord[0]), float(visibility_coord[1])
                    radius = 0.08
                    try:
                        visibility_probe = self.mcp.list_objects_in_area(
                            self._clip01(cx - radius),
                            self._clip01(cy - radius),
                            self._clip01(cx + radius),
                            self._clip01(cy + radius),
                            samples=32,
                            max_distance=1000.0,
                        )
                        hit_frequency = visibility_probe.get("hit_frequency", {})
                        visible_hits = 0
                        if isinstance(hit_frequency, dict):
                            visible_hits = int(hit_frequency.get(moved_obj, 0) or 0)
                        projected_overlap = visibility_probe.get("projected_overlap", {})
                        overlap = 0.0
                        if isinstance(projected_overlap, dict):
                            try:
                                overlap = float(projected_overlap.get(moved_obj, 0.0) or 0.0)
                            except Exception:
                                overlap = 0.0
                        object_details = visibility_probe.get("object_details", {})
                        moved_detail = object_details.get(moved_obj) if isinstance(object_details, dict) else None
                        bbox = moved_detail.get("projected_bbox") if isinstance(moved_detail, dict) else None
                        center_probe: dict[str, Any] = {}
                        center_probe_name = None
                        center_probe_blocks = False
                        if isinstance(bbox, list) and len(bbox) >= 4:
                            try:
                                bx0, by0, bx1, by1 = [float(v) for v in bbox[:4]]
                                pcx = self._clip01((bx0 + bx1) * 0.5)
                                pcy = self._clip01((by0 + by1) * 0.5)
                                center_probe = self.mcp.ray_probe(pcx, pcy, include_plane=False, max_distance=1000.0)
                                center_probe_name = center_probe.get("object_name")
                                center_probe_blocks = bool(center_probe_name and center_probe_name != moved_obj)
                            except Exception as exc:
                                center_probe = {"error": f"center_visibility_probe_exception: {exc}"}
                        direct_visible = visible_hits > 0 or center_probe_name == moved_obj
                        projected_visible = overlap >= 0.0002 and not center_probe_blocks
                        visibility = {
                            "checked": True,
                            "visible": direct_visible or projected_visible,
                            "object_name": moved_obj,
                            "coordinate": [cx, cy],
                            "visible_hit_count": visible_hits,
                            "projected_overlap": overlap,
                            "direct_visible": direct_visible,
                            "projected_visible": projected_visible,
                            "center_probe_object": center_probe_name,
                            "center_probe_blocks": center_probe_blocks,
                            "center_probe": center_probe,
                            "probe": visibility_probe,
                        }
                    except Exception as exc:
                        visibility = {
                            "checked": True,
                            "visible": False,
                            "object_name": moved_obj,
                            "coordinate": [cx, cy],
                            "error": f"visibility_check_exception: {exc}",
                        }

                semantic_ok = avg_score > float(self.config.search.evaluator_accept_threshold)
                all_good_or_excellent = bool(evaluator_results) and all(
                    x.verdict in {"good", "excellent"} for x in evaluator_results
                )
                # 论文中的共识过滤：离散评分映射到 [-2, 2] 后平均值需为正；
                # 若所有 Evaluator 都给 good/excellent，则等价于 early-accept 当前 attempt。
                target_exposure_ok = not (
                    isinstance(target_exposure, dict)
                    and target_exposure.get("checked")
                    and not target_exposure.get("ok")
                )
                visibility_ok = bool(visibility.get("visible", True)) or (
                    all_good_or_excellent and target_exposure_ok
                )
                semantic_ok = (
                    semantic_ok
                    or all_good_or_excellent
                    or self._soft_region_evaluator_rescue(
                        evaluator_results,
                        target_exposure_ok=target_exposure_ok,
                        visibility_ok=visibility_ok,
                        constraints=constraints,
                    )
                )

                accepted = bool(
                    solve.get("success")
                    and validations_ok
                    and semantic_ok
                    and not collision.get("collided", False)
                    and floating_check_ok
                    and visibility_ok
                    # 与论文一致：只拒绝"新增浮空"，不惩罚初始状态已经浮空的对象。
                    and len(newly_floating) == 0
                )

                if collision.get("collided", False):
                    collision_fail_count += 1
                if newly_floating or not floating_check_ok:
                    floating_fail_count += 1

                attempt_record = {
                    "attempt": attempt_idx,
                    "status": "accepted" if accepted else "rejected",
                    "planner_decision": asdict(decision),
                    "fallback_constraints_used": bool(fallback_constraints_used),
                    "tool_history": tool_history,
                    "executor_raw_rounds": executor_raw_rounds,
                    "constraint_rewrites": constraint_rewrites,
                    "constraints": constraints,
                    "solve": solve,
                    "solve_error": solve_error,
                    "avg_evaluator_score": avg_score,
                    "evaluator_results": [asdict(x) for x in evaluator_results],
                    "collision": collision,
                    "floating": floating,
                    "visibility": visibility,
                    "target_exposure": target_exposure,
                    "before_render": str(before_render.resolve()),
                    "after_render": str(after_render.resolve()) if solve.get("success") else None,
                    "transition_render": str(transition_render.resolve()) if transition_render else None,
                    "eval_highlight_render": str(eval_highlight_render.resolve()) if eval_highlight_render else None,
                    "evaluator_render": str(eval_render.resolve()) if solve.get("success") else None,
                    "attempt_context": attempt_context_text,
                }
                attempt_records.append(attempt_record)

                # 从失败 attempt 中提取关键发现，供后续 attempt 学习
                if not accepted:
                    self._accumulate_attempt_context(
                        attempt_ctx=attempt_ctx,
                        attempt_idx=attempt_idx,
                        constraints=constraints,
                        tool_history=tool_history,
                        solve=solve,
                        evaluator_results=evaluator_results,
                        avg_score=avg_score,
                        collision=collision,
                        floating=floating,
                        newly_floating=newly_floating,
                        visibility=visibility,
                        validations_ok=validations_ok,
                        floating_check_ok=floating_check_ok,
                        semantic_ok=semantic_ok,
                        solve_error=solve_error,
                        target_exposure=target_exposure,
                    )

                if accepted:
                    accepted_attempt = attempt_record
                    # Store the accepted step history as a transition visual so
                    # future Planner calls see what moved, not only the final state.
                    visual_fp = None
                    if transition_render is not None and transition_render.exists():
                        visual_fp = str(transition_render.resolve())
                    elif eval_render.exists():
                        visual_fp = str(eval_render.resolve())
                    if visual_fp and Path(visual_fp).exists():
                        accepted_png = step_dir / "accepted.png"
                        shutil.copyfile(visual_fp, str(accepted_png.resolve()))
                        if transition_render is None:
                            self._annotate_grid(accepted_png)
                        accepted_attempt["accepted_visualization"] = str(accepted_png.resolve())
                    break
                if solve.get("success"):
                    self._restore_snapshot(step_start_state)

            step_record = {
                "step": step,
                "visit": visit_idx,
                "status": "accepted" if accepted_attempt else "rejected",
                "planner_decision": asdict(decision),
                "attempts": attempt_records,
            }
            step_records.append(step_record)

            if accepted_attempt:
                history_edits.append(decision.updated_instruction)
                accepted_after = accepted_attempt.get("accepted_visualization") or accepted_attempt.get("after_render")
                if not accepted_after:
                    raise RuntimeError("Accepted attempt is missing accepted_visualization/after_render")
                history_renders.append(str(accepted_after))
                snapshot = self._capture_snapshot()
                scene_snapshots = scene_snapshots[:step] + [snapshot]

                if step > max_depth_reached:
                    max_depth_reached = step
                    anchor_depth = step

                if self.task.mode == "per_step" and step >= len(self.task.per_step_instructions):
                    final_state = "complete"
                    break
                if self.task.mode == "general":
                    completion_check = self.planner.run(
                        task_mode=self.task.mode,
                        instruction=self.task.instruction,
                        per_step_instructions=self.task.per_step_instructions,
                        current_step=step + 1,
                        max_steps=max_steps,
                        history_edits=history_edits,
                        history_image_paths=history_renders,
                    )
                    (step_dir / "planner_completion_check_raw.txt").write_text(
                        completion_check.raw_text,
                        encoding="utf-8",
                    )
                    accepted_attempt["planner_completion_check"] = asdict(completion_check)
                    if completion_check.status == "finished":
                        final_state = "complete"
                        break
                    if completion_check.status == "impossible":
                        final_state = "impossible"
                        break
                    if completion_check.status == "edited":
                        step_planner_decisions[step + 1] = completion_check
                        remaining_hint = [
                            f"Planner completion check after accepted step {step} says the original instruction is not finished.",
                            f"Use this as the expected next remaining edit for step {step + 1}.",
                            f"updated_instruction: {completion_check.updated_instruction}",
                            f"coordinate: {completion_check.coordinate}",
                        ]
                        if completion_check.source_hint:
                            remaining_hint.append(f"source_hint: {completion_check.source_hint}")
                        if completion_check.source_coordinate:
                            remaining_hint.append(f"source_coordinate: {completion_check.source_coordinate}")
                        if completion_check.target_coordinate:
                            remaining_hint.append(f"target_coordinate: {completion_check.target_coordinate}")
                        step_planner_context[step + 1] = "\n".join(remaining_hint)
                        (step_dir / "planner_next_step_context.txt").write_text(
                            step_planner_context[step + 1],
                            encoding="utf-8",
                        )
                if step >= max_steps:
                    if self.task.mode == "general":
                        final_decision = self.planner.run(
                            task_mode=self.task.mode,
                            instruction=self.task.instruction,
                            per_step_instructions=self.task.per_step_instructions,
                            current_step=step + 1,
                            max_steps=max_steps,
                            history_edits=history_edits,
                            history_image_paths=history_renders,
                        )
                        (step_dir / "planner_final_check_raw.txt").write_text(
                            final_decision.raw_text,
                            encoding="utf-8",
                        )
                        accepted_attempt["planner_final_check"] = asdict(final_decision)
                        final_state = "complete" if final_decision.status == "finished" else "failed"
                        break
                    # 论文语义：只有 Planner 显式 finished 才 complete；步数耗尽但未 finished 记为 failed。
                    final_state = "failed"
                    break
                step += 1
                continue

            # visit 失败：构建摘要供下一 visit 的 Planner 参考
            failure_lines: list[str] = []
            failure_lines.append(f"Previous visit for step {step} failed with {len(attempt_records)} attempt(s).")
            for arec in attempt_records:
                aidx = arec.get("attempt", "?")
                status = arec.get("status", "?")
                if status == "executor_invalid":
                    failure_lines.append(f"  Attempt {aidx}: Executor produced no valid constraints.")
                    continue
                constraints = arec.get("constraints", [])
                failure_lines.append(f"  Attempt {aidx}: constraints={constraints}")
                solve_info = arec.get("solve", {})
                if isinstance(solve_info, dict):
                    failure_lines.append(f"    solver success={solve_info.get('success')}, validations={solve_info.get('validations')}")
                exposure = arec.get("target_exposure", {})
                if isinstance(exposure, dict) and exposure.get("checked") and not exposure.get("ok"):
                    names = [
                        str(item.get("name"))
                        for item in exposure.get("obstacles", [])
                        if isinstance(item, dict) and item.get("name")
                    ]
                    if names:
                        failure_lines.append(f"    target area obstructed by: {', '.join(names[:4])}")
                coll = arec.get("collision", {})
                if isinstance(coll, dict) and coll.get("collided"):
                    failure_lines.append(f"    collision detected")
                fl = arec.get("floating", {})
                newly = fl.get("newly_floating_objects", []) if isinstance(fl, dict) else []
                if newly:
                    failure_lines.append(f"    newly floating: {newly}")
                avg = arec.get("avg_evaluator_score")
                if isinstance(avg, (int, float)):
                    evals = arec.get("evaluator_results", [])
                    verdicts = [e.get("verdict", "?") for e in evals] if isinstance(evals, list) else []
                    failure_lines.append(f"    evaluator scores: {verdicts} (avg={avg:.2f})")
                vis = arec.get("visibility", {})
                if isinstance(vis, dict) and vis.get("checked") and not vis.get("visible"):
                    blocker = vis.get("center_probe_object") if vis.get("center_probe_blocks") else None
                    if blocker:
                        failure_lines.append(f"    object not visible at target; center ray is blocked by {blocker}")
                    else:
                        failure_lines.append(f"    object not visible at target")
            failure_lines.append("Adjust the plan: change the target coordinate, or re-assess which object to move.")
            step_visit_context[step] = "\n".join(failure_lines)

            if step <= 1:
                if visit_idx < attempts_per_step:
                    self._restore_snapshot(scene_snapshots[0])
                    history_edits, history_renders, scene_snapshots, step = self._restore_history_depth(
                        restore_depth=0,
                        history_edits=history_edits,
                        history_renders=history_renders,
                        scene_snapshots=scene_snapshots,
                    )
                    backtrack_count += 1
                    continue
                final_state = "failed"
                break

            if visit_idx < attempts_per_step:
                restore_depth = max(0, min(step - 1, len(history_edits)))
                self._restore_snapshot(scene_snapshots[restore_depth])
                history_edits, history_renders, scene_snapshots, step = self._restore_history_depth(
                    restore_depth=restore_depth,
                    history_edits=history_edits,
                    history_renders=history_renders,
                    scene_snapshots=scene_snapshots,
                )
                backtrack_count += 1
                continue

            final_state = "failed"
            break

        if iterations >= max_iterations and final_state not in {"complete", "impossible"}:
            final_state = "failed"

        # 任务成功时用高质量渲染一张最终结果图，放在 initial_render.png 同级目录
        final_render_path: Path | None = None
        if final_state == "complete":
            final_render_path = run_dir / "final_render.png"
            try:
                final_render_result = self.renderer.render_scene(final_render_path, quality="high", annotate=False)
                (run_dir / "final_render_info.json").write_text(
                    json.dumps(final_render_result, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                final_render_path = None

        summary = RunSummaryBuilder(
            self.task,
            self.logger,
            grid_annotation_available=self.renderer.grid_annotation_available,
        ).build(
            final_state=final_state,
            max_steps=max_steps,
            attempts_per_step=attempts_per_step,
            backtrack_count=backtrack_count,
            max_depth_reached=max_depth_reached,
            collision_fail_count=collision_fail_count,
            floating_fail_count=floating_fail_count,
            scene_info=scene_info,
            baseline=baseline,
            history_edits=history_edits,
            history_renders=history_renders,
            step_records=step_records,
            initial_high_render=str(initial_high_render_path.resolve()) if initial_high_render_path else None,
            final_render=str(final_render_path.resolve()) if final_render_path else None,
        )
        (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
