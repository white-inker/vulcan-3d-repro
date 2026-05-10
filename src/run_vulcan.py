from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from vulcan.core.config_io import load_config, load_task
from vulcan.core.orchestrator import M2Orchestrator


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_path(value: str | None, *, base_dir: Path, repo_root: Path) -> Path | None:
    if not value:
        return None
    raw = Path(str(value)).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    candidates = [
        (base_dir / raw).resolve(),
        (repo_root / raw).resolve(),
        (Path.cwd() / raw).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[1]


def _wait_mcp_ready(host: str, port: int, timeout_sec: int) -> bool:
    deadline = time.time() + max(1, int(timeout_sec))
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def build_parser() -> argparse.ArgumentParser:
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Run VULCAN from settings.yaml and task.json.")
    parser.add_argument("--config", default=str(root / "config" / "settings.yaml"), help="Path to settings yaml/json.")
    parser.add_argument("--task", default=None, help="Optional task json override. Defaults to runtime.task_path.")
    parser.add_argument("--output-root", default=None, help="Optional output root override. Defaults to runtime.output_root.")
    parser.add_argument("--blender-path", default=None, help="Optional Blender executable override. Defaults to runtime.blender_path.")
    parser.add_argument("--blend-file", default=None, help="Optional .blend override. Defaults to task.blender_file.")
    parser.add_argument("--mcp-host", default=None, help="Optional MCP host override.")
    parser.add_argument("--mcp-port", type=int, default=None, help="Optional MCP port override.")
    parser.add_argument("--startup-timeout-sec", type=int, default=None, help="Optional Blender MCP startup timeout.")
    parser.add_argument("--no-launch-blender", action="store_true", help="Use an already running MCP server.")
    parser.add_argument("--check-entry", action="store_true", help="Validate resolved entry configuration and exit.")
    return parser


def _missing_paths(paths: list[tuple[str, Path | None]]) -> list[str]:
    missing: list[str] = []
    for name, path in paths:
        if path is None or not path.exists():
            missing.append(f"{name}: {path}")
    return missing


def main() -> int:
    args = build_parser().parse_args()
    repo_root = _repo_root()
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)

    task_path = _resolve_path(
        args.task or cfg.runtime.task_path or "tasks/task_sample.json",
        base_dir=config_path.parent,
        repo_root=repo_root,
    )
    if task_path is None or not task_path.exists():
        print(f"[ERROR] Missing task: {task_path}")
        return 2
    task = load_task(task_path)

    output_root = _resolve_path(
        args.output_root or cfg.runtime.output_root or "runs/m2",
        base_dir=config_path.parent,
        repo_root=repo_root,
    )
    assert output_root is not None
    output_root.mkdir(parents=True, exist_ok=True)

    blender_path = _resolve_path(
        args.blender_path or cfg.runtime.blender_path,
        base_dir=config_path.parent,
        repo_root=repo_root,
    )
    blend_file = _resolve_path(
        args.blend_file or task.blender_file or cfg.runtime.blender_file,
        base_dir=task_path.parent,
        repo_root=repo_root,
    )
    mcp_host = str(args.mcp_host or cfg.runtime.mcp_host)
    mcp_port = int(args.mcp_port or cfg.runtime.mcp_port)
    startup_timeout = int(args.startup_timeout_sec or cfg.runtime.startup_timeout_sec)
    cfg.runtime.mcp_host = mcp_host
    cfg.runtime.mcp_port = mcp_port

    launch_blender = not bool(args.no_launch_blender)
    missing = _missing_paths(
        [
            ("config", config_path),
            ("task", task_path),
            ("blender_start_mcp.py", repo_root / "src" / "vulcan" / "blender" / "start_mcp.py"),
        ]
    )
    if launch_blender:
        missing.extend(_missing_paths([("blender_path", blender_path), ("blend_file", blend_file)]))
    if missing:
        for item in missing:
            print(f"[ERROR] Missing {item}")
        return 2

    entry_report = {
        "config": str(config_path),
        "task": str(task_path),
        "task_id": task.task_id,
        "output_root": str(output_root),
        "launch_blender": launch_blender,
        "blender_path": str(blender_path) if blender_path else None,
        "blend_file": str(blend_file) if blend_file else None,
        "mcp_host": mcp_host,
        "mcp_port": mcp_port,
    }
    if args.check_entry:
        print(json.dumps({"entry_ok": True, **entry_report}, ensure_ascii=False, indent=2))
        return 0

    blender_proc: subprocess.Popen | None = None
    try:
        if launch_blender:
            blender_start_script = repo_root / "src" / "vulcan" / "blender" / "start_mcp.py"
            blender_cmd = [
                str(blender_path),
                str(blend_file),
                "--python",
                str(blender_start_script),
                "--",
                "--repo-root",
                str(repo_root),
                "--mcp-port",
                str(mcp_port),
            ]
            print("[INFO] Launch Blender with MCP startup script:")
            print(" ".join(f'"{x}"' if " " in x else x for x in blender_cmd))
            blender_proc = subprocess.Popen(
                blender_cmd,
                cwd=str(repo_root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if not _wait_mcp_ready(mcp_host, mcp_port, startup_timeout):
                print(f"[ERROR] MCP not ready within {startup_timeout}s")
                return 3

        orch = M2Orchestrator(cfg, task, str(output_root))
        summary = orch.run()
        result = {"final_state": summary["final_state"], "steps_executed": summary["steps_executed"]}
        print(json.dumps(result, ensure_ascii=False))
        return 0 if summary["final_state"] == "complete" else 1
    finally:
        if blender_proc is not None and blender_proc.poll() is None:
            blender_proc.terminate()
            try:
                blender_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                blender_proc.kill()


if __name__ == "__main__":
    sys.exit(main())
