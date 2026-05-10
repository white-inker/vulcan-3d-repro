from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vulcan.blender.mcp_client import BlenderMCPClient
from vulcan.utils.run_logging import RunLogger


SUPPORTED_EXECUTOR_TOOLS = {
    "list_all_object_in_view",
    "list_objects_in_area",
    "ray_probe",
    "ray_probe_for_plane",
    "render_with_highlight",
}


@dataclass
class ExecutorToolContext:
    step_dir: Path
    step: int
    visit: int
    attempt: int
    round_index: int
    call_index: int


class ExecutorToolRunner:
    """
    Executor 视觉工具调度器。

    Orchestrator 只负责"模型要调用哪个工具"的流程编排；具体参数规整、MCP 调用、
    高亮图落盘和工具日志都集中在这里，避免主流程被工具分发细节淹没。
    """

    def __init__(
        self,
        mcp: BlenderMCPClient,
        render_max_size: int,
        render_quality: str = "default",
        logger: RunLogger | None = None,
    ) -> None:
        self.mcp = mcp
        self.render_max_size = int(render_max_size)
        self.render_quality = str(render_quality or "default")
        self.logger = logger

    @staticmethod
    def _safe_call(fn, *args, **kwargs) -> dict[str, Any]:
        try:
            return {"ok": True, "result": fn(*args, **kwargs)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @staticmethod
    def _probe_max_distance(params: dict[str, Any]) -> float:
        # LLMs often pick small distances such as 2m, but the camera in the
        # benchmark scenes is much farther from the target. Treat this as a
        # minimum ray length for visual probing, not as a semantic constraint.
        try:
            requested = float(params.get("max_distance", 1000.0))
        except Exception:
            requested = 1000.0
        return max(100.0, requested)

    def execute(self, name: str, args: dict[str, Any] | None, ctx: ExecutorToolContext) -> dict[str, Any]:
        tool = str(name).strip()
        params = dict(args or {})

        # Executor 只暴露论文 Multi-Tool Library 的视觉探测能力。
        # list_all_object_in_view / ray_probe_for_plane 是 ListObjectsInArea / RayProbe 的便捷封装，
        # 不向模型开放 get_scene_info/get_object_info 这类 Blender-MCP 元数据捷径。
        if tool == "list_all_object_in_view":
            result = self._safe_call(
                self.mcp.list_all_object_in_view,
                int(params.get("samples", 12)),
                self._probe_max_distance(params),
            )
        elif tool == "list_objects_in_area":
            result = self._safe_call(
                self.mcp.list_objects_in_area,
                float(params.get("x_min", 0.0)),
                float(params.get("y_min", 0.0)),
                float(params.get("x_max", 1.0)),
                float(params.get("y_max", 1.0)),
                int(params.get("samples", 12)),
                self._probe_max_distance(params),
            )
        elif tool == "ray_probe":
            result = self._safe_call(
                self.mcp.ray_probe,
                float(params.get("x", 0.5)),
                float(params.get("y", 0.5)),
                bool(params.get("include_plane", True)),
                self._probe_max_distance(params),
                float(params.get("plane_cosine_threshold", 0.95)),
            )
        elif tool == "ray_probe_for_plane":
            result = self._safe_call(
                self.mcp.ray_probe_for_plane,
                float(params.get("x", 0.5)),
                float(params.get("y", 0.5)),
                self._probe_max_distance(params),
                float(params.get("plane_cosine_threshold", 0.95)),
            )
        elif tool == "render_with_highlight":
            obj_names = params.get("object_names") or []
            if not isinstance(obj_names, list):
                obj_names = [str(obj_names)]
            hl_path = ctx.step_dir / (
                f"attempt_{ctx.attempt:02d}_tool_{ctx.round_index:02d}_{ctx.call_index:02d}_highlight.png"
            )
            result = self._safe_call(
                self.mcp.render_with_highlight,
                [str(x) for x in obj_names],
                str(hl_path.resolve()),
                self.render_max_size,
                self.render_quality,
            )
        else:
            result = {"ok": False, "error": f"Unsupported tool call: {tool}"}

        if self.logger is not None:
            self.logger.log_executor_tool_result(
                step=ctx.step,
                visit=ctx.visit,
                attempt=ctx.attempt,
                round_index=ctx.round_index,
                call_index=ctx.call_index,
                tool_name=tool,
                tool_args=params,
                tool_result=result,
            )
        return result
