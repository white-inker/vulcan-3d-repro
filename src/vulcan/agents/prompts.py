from __future__ import annotations

from pathlib import Path


_PROMPT_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"


def _read_project_prompt(filename: str) -> str:
    """Load the canonical system prompt from config/prompts."""
    path = _PROMPT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt file: {path}")
    return path.read_text(encoding="utf-8", errors="replace").strip()


PLANNER_SYSTEM_PROMPT = _read_project_prompt("planner.txt")
EXECUTOR_SYSTEM_PROMPT = _read_project_prompt("executor.txt")
EVALUATOR_SYSTEM_PROMPT = _read_project_prompt("evaluator.txt")
