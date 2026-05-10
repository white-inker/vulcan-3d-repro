from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Start Blender MCP server inside Blender process.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--mcp-port", type=int, default=9876)
    return parser.parse_args(argv)


def _load_addon_module(addon_path: Path):
    spec = importlib.util.spec_from_file_location("vulcan_runtime_addon", str(addon_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load addon spec: {addon_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = _parse_args()
    repo_root = Path(args.repo_root).resolve()
    addon = _load_addon_module(repo_root / "addon.py")

    try:
        addon.register()
    except Exception:
        # 可能已注册，允许继续
        pass

    # 如果已有服务，先停掉
    old_server = getattr(bpy.types, "blendermcp_server", None)
    if old_server is not None:
        try:
            old_server.stop()
        except Exception:
            pass
        try:
            delattr(bpy.types, "blendermcp_server")
        except Exception:
            pass

    server = addon.BlenderMCPServer(port=args.mcp_port)
    server.start()
    bpy.types.blendermcp_server = server
    bpy.context.scene.blendermcp_server_running = True
    bpy.context.scene.blendermcp_port = args.mcp_port

    print(json.dumps({"mcp_started": True, "port": args.mcp_port}, ensure_ascii=False))


if __name__ == "__main__":
    main()

