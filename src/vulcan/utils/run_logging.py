from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _json_safe(value: Any) -> Any:
    """把日志对象转换为 JSON 可写格式，避免 Path/异常对象导致日志写入失败。"""
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class RunLogger:
    """
    与 Agent 解耦的运行日志器。

    论文复现调试时最重要的是还原"模型输出 -> 工具调用 -> 工具返回 -> 下一轮模型输出"
    这一整段交互链路。该类只接收结构化事件并写入 logs/*.jsonl，不参与 prompt 组装、
    模型解析或工具执行，因此不会污染 Agent 的核心逻辑。
    """

    def __init__(self, run_dir: str | Path, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.run_dir = Path(run_dir).resolve()
        self.log_dir = self.run_dir / "logs"
        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    def append_jsonl(self, filename: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        record = {"time": self._now(), **_json_safe(payload)}
        path = self.log_dir / filename
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def write_json(self, filename: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        path = self.log_dir / filename
        path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")

    def log_llm_call(
        self,
        *,
        model: str,
        system_prompt: str,
        user_text: str,
        image_paths: list[str] | None,
        response_text: str,
        force_json: bool,
    ) -> None:
        """记录一次完整 LLM 调用；调用点在 OpenAI 兼容层，不嵌入任何 Agent。"""
        self.append_jsonl(
            "llm_calls.jsonl",
            {
                "event": "llm_call",
                "model": model,
                "force_json": force_json,
                "image_paths": image_paths or [],
                "system_prompt": system_prompt,
                "user_text": user_text,
                "response_text": response_text,
            },
        )

    def log_executor_round(
        self,
        *,
        step: int,
        visit: int,
        attempt: int,
        round_index: int,
        raw_model_output: str,
        parsed_phase: str,
        parsed_tool_calls: list[dict[str, Any]],
        parsed_constraints: list[Any],
        validation_errors: list[str] | None = None,
    ) -> None:
        """记录 Executor 每轮模型输出，便于和后续工具返回串起来排查。"""
        self.append_jsonl(
            "executor_dialogue.jsonl",
            {
                "event": "executor_model_round",
                "step": step,
                "visit": visit,
                "attempt": attempt,
                "round": round_index,
                "raw_model_output": raw_model_output,
                "parsed_phase": parsed_phase,
                "parsed_tool_calls": parsed_tool_calls,
                "parsed_constraints": parsed_constraints,
                "validation_errors": validation_errors or [],
            },
        )

    def log_executor_tool_result(
        self,
        *,
        step: int,
        visit: int,
        attempt: int,
        round_index: int,
        call_index: int,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_result: dict[str, Any],
    ) -> None:
        """记录 Executor 工具调用及完整返回结果，这是排查工具链问题的主日志。"""
        self.append_jsonl(
            "executor_dialogue.jsonl",
            {
                "event": "executor_tool_result",
                "step": step,
                "visit": visit,
                "attempt": attempt,
                "round": round_index,
                "call_index": call_index,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "tool_result": tool_result,
            },
        )
