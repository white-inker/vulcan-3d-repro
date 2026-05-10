from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RuntimeConfig:
    """运行时基础设施配置：MCP 地址、渲染尺寸和日志开关。"""

    mcp_host: str = "127.0.0.1"
    mcp_port: int = 9876
    python_path: str | None = None
    blender_path: str | None = None
    blender_file: str | None = None
    task_path: str | None = None
    output_root: str | None = None
    startup_timeout_sec: int = 30
    screenshot_max_size: int = 1024
    render_max_size: int | None = None
    render_quality: str = "default"
    enable_run_logs: bool = True

    @property
    def agent_image_max_size(self) -> int:
        """Agent 看到的图片尺寸；默认沿用 screenshot_max_size，避免配置重复。"""
        v = self.render_max_size if self.render_max_size is not None else self.screenshot_max_size
        return int(v)


@dataclass
class ModelConfig:
    """三类 Agent 的模型配置；论文角色分工通过不同字段显式表达。"""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    planner_model: str = "gpt-4.1"
    executor_model: str = "gpt-4.1"
    evaluator_model: str = "gpt-4.1"
    timeout_sec: int = 120
    temperature: float = 0.2
    max_tokens: int = 1200
    enable_thinking: bool = False
    thinking_budget: int | None = None


@dataclass
class SearchConfig:
    """多步搜索和多 Evaluator 共识过滤参数。"""

    max_steps: int = 6
    evaluators_per_step: int = 3
    attempts_per_step: int = 4
    evaluator_accept_threshold: float = 0.0
    enable_executor_fallback: bool = False


@dataclass
class SolverConfig:
    """论文 collision-free solver 的采样、误差阈值和碰撞边界参数。"""

    sigma_pix: float = 0.2
    tau: float = 0.1
    samples: int = 16
    collision_margin: float = 0.0


@dataclass
class AppConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "AppConfig":
        """从配置对象构建强类型配置，便于在运行日志中完整快照。"""
        runtime = RuntimeConfig(**(data.get("runtime") or {}))
        model = ModelConfig(**(data.get("model") or {}))
        search = SearchConfig(**(data.get("search") or {}))
        solver = SolverConfig(**(data.get("solver") or {}))
        return AppConfig(runtime=runtime, model=model, search=search, solver=solver)


@dataclass
class TaskSpec:
    task_id: str
    mode: str
    instruction: str = ""
    per_step_instructions: list[str] = field(default_factory=list)
    max_steps: int | None = None
    blender_file: str | None = None

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "TaskSpec":
        return TaskSpec(
            task_id=str(data.get("task_id", "task_unknown")),
            mode=str(data.get("mode", "general")).lower(),
            instruction=str(data.get("instruction", "")),
            per_step_instructions=[str(x) for x in (data.get("per_step_instructions") or [])],
            max_steps=data.get("max_steps"),
            blender_file=str(data.get("blender_file")).strip() if data.get("blender_file") else None,
        )


@dataclass
class AttemptSummary:
    """单个 attempt 的摘要，供后续 attempt 学习使用。"""
    attempt_idx: int
    constraints: list[Any] = field(default_factory=list)
    solve_success: bool = False
    solve_error: str | None = None
    failure_reason: str = ""
    evaluator_verdicts: list[str] = field(default_factory=list)
    avg_score: float = 0.0

    def format_for_prompt(self) -> str:
        parts: list[str] = [f"Attempt {self.attempt_idx}:"]
        if self.constraints:
            parts.append(f"  Constraints: {self.constraints}")
        if self.solve_success:
            if self.evaluator_verdicts:
                parts.append(f"  Evaluator verdicts: {', '.join(self.evaluator_verdicts)} (avg={self.avg_score:.2f})")
            if self.failure_reason:
                parts.append(f"  Rejected because: {self.failure_reason}")
        else:
            parts.append(f"  Solver failed: {self.solve_error or 'unknown error'}")
        return "\n".join(parts)


@dataclass
class AttemptContext:
    """跨 attempt 累积的上下文，让 Executor 能从之前失败中学习。"""
    previous_attempts: list[AttemptSummary] = field(default_factory=list)
    confirmed_objects: dict[str, str] = field(default_factory=dict)
    found_planes: list[str] = field(default_factory=list)
    probe_miss_coords: list[str] = field(default_factory=list)
    # Coordinates rejected by target_exposure check with obstructing object names
    obstructed_coordinates: list[dict[str, Any]] = field(default_factory=list)

    def format_for_prompt(self) -> str:
        """将累积上下文格式化为 Executor prompt 中的 [Previous Attempts] 段落。"""
        sections: list[str] = []
        if self.confirmed_objects:
            items = [f"  {desc} -> {name}" for desc, name in self.confirmed_objects.items()]
            sections.append("Confirmed objects:\n" + "\n".join(items))
        if self.found_planes:
            sections.append("Known valid planes: " + ", ".join(self.found_planes))
        if self.probe_miss_coords:
            sections.append("Coordinates where ray_probe returned no hit (avoid re-probing): " + ", ".join(self.probe_miss_coords))
        if self.obstructed_coordinates:
            lines: list[str] = []
            for entry in self.obstructed_coordinates:
                coord = entry.get("coordinate", "?")
                obstructions = entry.get("obstructions", [])
                support = entry.get("support", "")
                lines.append(f"  Coordinate {coord} was obstructed by: {', '.join(obstructions[:5])}")
            lines.append("  ACTION: choose a DIFFERENT CloseToPix coordinate on the same support surface "
                         "that is visibly empty. Avoid all coordinates mentioned above.")
            sections.append("Rejected coordinates (target area obstructed):\n" + "\n".join(lines))
        if self.previous_attempts:
            summaries = [a.format_for_prompt() for a in self.previous_attempts]
            sections.append("Previous failed attempts:\n" + "\n".join(summaries))
            sections.append("IMPORTANT: Do NOT repeat the same constraints as previous attempts. "
                            "If the Planner's target coordinate was rejected, shift CloseToPix to "
                            "a nearby visibly-empty point on the same support surface.")
        return "\n\n".join(sections) if sections else ""
