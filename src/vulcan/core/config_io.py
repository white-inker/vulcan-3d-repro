from __future__ import annotations

import json
from pathlib import Path
import yaml

from .models import AppConfig, TaskSpec


def load_config(config_path: str | Path) -> AppConfig:
    """
    读取运行配置并转换为强类型 AppConfig。

    配置层只负责"文件 -> dataclass"，不触碰 Agent、MCP 或模型客户端，保证基础设施
    与论文主流程解耦。运行时完整配置会由 Orchestrator 写入 config.snapshot.yaml。
    """
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read yaml config. Please install dependencies from requirements.txt")
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Config must be an object/dict")
    return AppConfig.from_dict(data)


def load_task(task_path: str | Path) -> TaskSpec:
    """
    读取任务描述并做最小合法性校验。

    general 模式对应论文中的抽象任务；
    """
    path = Path(task_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Task file not found: {path}")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Task file must be an object/dict")
    task = TaskSpec.from_dict(data)
    if task.mode not in {"general", "per_step"}:
        raise ValueError(f"Unsupported task mode: {task.mode}")
    if task.mode == "per_step" and not task.per_step_instructions:
        raise ValueError("per_step mode requires non-empty per_step_instructions")
    return task
