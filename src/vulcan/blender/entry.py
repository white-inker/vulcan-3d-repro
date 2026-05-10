from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import bpy


def _load_addon_module(addon_path: Path):
    spec = importlib.util.spec_from_file_location("vulcan_runtime_addon", str(addon_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load addon spec: {addon_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Blender-side bootstrap for M2 auto run.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--python-exe", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--mcp-port", type=int, default=9876)
    parser.add_argument("--report-path", required=True)
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args()
    repo_root = Path(args.repo_root).resolve()
    addon_path = repo_root / "addon.py"
    run_vulcan_path = repo_root / "src" / "run_vulcan.py"
    report_path = Path(args.report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "success": False,
        "repo_root": str(repo_root),
        "mcp_port": args.mcp_port,
    }

    server = None
    addon = None
    try:
        addon = _load_addon_module(addon_path)
        # 注册 addon 属性/类型，避免 handler 访问未定义属性
        try:
            addon.register()
            report["addon_registered"] = True
        except Exception:
            # 已注册场景下可能抛异常，允许继续
            report["addon_registered"] = False

        server = addon.BlenderMCPServer(port=args.mcp_port)
        server.start()
        report["mcp_started"] = True

        cmd = [
            str(Path(args.python_exe).resolve()),
            str(run_vulcan_path),
            "--config",
            str(Path(args.config).resolve()),
            "--task",
            str(Path(args.task).resolve()),
            "--output-root",
            str(Path(args.output_root).resolve()),
            "--no-launch-blender",
            "--mcp-host",
            "127.0.0.1",
            "--mcp-port",
            str(args.mcp_port),
        ]
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        report["run_m2_returncode"] = proc.returncode
        report["run_m2_stdout"] = proc.stdout
        report["run_m2_stderr"] = proc.stderr
        report["success"] = proc.returncode == 0
    except Exception as exc:
        report["success"] = False
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
    finally:
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass
        if addon is not None:
            try:
                addon.unregister()
            except Exception:
                pass
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"success": report["success"], "report_path": str(report_path)}, ensure_ascii=False))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())

