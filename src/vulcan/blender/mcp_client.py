from __future__ import annotations

import json
import socket
import time
from typing import Any


class BlenderMCPClient:
    """
    Blender MCP 的轻量客户端。

    该类只封装 socket 请求和命令参数，不写业务日志、不理解 Agent 语义。
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9876, timeout_sec: int = 30) -> None:
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec

    def call(self, cmd_type: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        发送单条 MCP 命令并等待完整 JSON 响应。

        MCP server 当前以短连接返回一个 JSON 对象；这里只负责传输层重组，
        不把 status=success 的 result 自动展开，便于 _result_or_raise 统一处理错误。
        """
        payload = {"type": cmd_type, "params": params or {}}
        raw = json.dumps(payload).encode("utf-8")
        with socket.create_connection((self.host, self.port), timeout=self.timeout_sec) as sock:
            sock.sendall(raw)
            sock.settimeout(self.timeout_sec)
            buffer = b""
            start = time.time()
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buffer += chunk
                try:
                    data = json.loads(buffer.decode("utf-8"))
                    return data
                except json.JSONDecodeError:
                    if time.time() - start > self.timeout_sec:
                        raise TimeoutError("MCP response parse timeout")
                    continue
        raise RuntimeError("No MCP response received")

    def _result_or_raise(self, data: dict[str, Any], cmd_name: str) -> Any:
        """统一展开 MCP 成功响应；失败时保留原始 payload 便于上层日志定位。"""
        if data.get("status") == "success":
            return data.get("result")
        raise RuntimeError(f"MCP command failed ({cmd_name}): {data}")

    def get_viewport_screenshot(self, filepath: str, max_size: int = 1024) -> dict[str, Any]:
        return self._result_or_raise(
            self.call("get_viewport_screenshot", {"filepath": filepath, "max_size": max_size, "format": "png"}),
            "get_viewport_screenshot",
        )

    def render_image(self, filepath: str, max_size: int = 1024, render_quality: str = "default") -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "render_image",
                {
                    "filepath": filepath,
                    "max_size": max_size,
                    "format": "png",
                    "render_quality": str(render_quality),
                },
            ),
            "render_image",
        )

    def get_scene_info(self) -> dict[str, Any]:
        return self._result_or_raise(self.call("get_scene_info", {}), "get_scene_info")

    def get_object_info(self, name: str) -> dict[str, Any]:
        return self._result_or_raise(self.call("get_object_info", {"name": str(name)}), "get_object_info")

    def set_grounded_baseline(self) -> dict[str, Any]:
        return self._result_or_raise(self.call("set_grounded_baseline", {}), "set_grounded_baseline")

    def list_all_object_in_view(self, samples: int = 12, max_distance: float = 1000.0) -> dict[str, Any]:
        return self._result_or_raise(
            self.call("list_all_object_in_view", {"samples": int(samples), "max_distance": float(max_distance)}),
            "list_all_object_in_view",
        )

    def list_objects_in_area(
        self,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
        samples: int = 12,
        max_distance: float = 1000.0,
    ) -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "list_objects_in_area",
                {
                    "x_min": float(x_min),
                    "y_min": float(y_min),
                    "x_max": float(x_max),
                    "y_max": float(y_max),
                    "samples": int(samples),
                    "max_distance": float(max_distance),
                },
            ),
            "list_objects_in_area",
        )

    def ray_probe(
        self,
        x: float,
        y: float,
        include_plane: bool = False,
        max_distance: float = 1000.0,
        plane_cosine_threshold: float = 0.95,
    ) -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "ray_probe",
                {
                    "x": float(x),
                    "y": float(y),
                    "include_plane": bool(include_plane),
                    "max_distance": float(max_distance),
                    "plane_cosine_threshold": float(plane_cosine_threshold),
                },
            ),
            "ray_probe",
        )

    def ray_probe_for_plane(
        self,
        x: float,
        y: float,
        max_distance: float = 1000.0,
        plane_cosine_threshold: float = 0.95,
    ) -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "ray_probe_for_plane",
                {
                    "x": float(x),
                    "y": float(y),
                    "max_distance": float(max_distance),
                    "plane_cosine_threshold": float(plane_cosine_threshold),
                },
            ),
            "ray_probe_for_plane",
        )

    def render_with_highlight(
        self,
        object_names: list[str],
        filepath: str,
        max_size: int = 1024,
        render_quality: str = "default",
    ) -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "render_with_highlight",
                {
                    "object_names": list(object_names),
                    "filepath": filepath,
                    "image_format": "PNG",
                    "max_size": int(max_size),
                    "render_quality": str(render_quality),
                },
            ),
            "render_with_highlight",
        )

    def render_transition_visualization(
        self,
        object_name: str,
        start_matrix: list[list[float]],
        filepath: str,
        max_size: int = 1024,
        render_quality: str = "default",
    ) -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "render_transition_visualization",
                {
                    "object_name": str(object_name),
                    "start_matrix": start_matrix,
                    "filepath": filepath,
                    "format": "png",
                    "max_size": int(max_size),
                    "render_quality": str(render_quality),
                },
            ),
            "render_transition_visualization",
        )

    def solve_constraints(
        self,
        constraints: list[Any],
        coordinate: list[float] | None,
        sigma_pix: float,
        samples: int,
        tau: float,
        collision_margin: float,
    ) -> dict[str, Any]:
        params = {
            "constraints": constraints,
            "coordinate": coordinate,
            "sigma_pix": sigma_pix,
            "samples": samples,
            "tau": tau,
            "ensure_collision_free": True,
            "collision_margin": collision_margin,
        }
        return self._result_or_raise(self.call("solve_constraints", params), "solve_constraints")

    def detect_collision(
        self,
        object_name: str | None = None,
        intersection_threshold: float | None = None,
        ignore_object_names: list[str] | None = None,
        ignore_structural: bool = True,
    ) -> dict[str, Any]:
        params = {"object_name": object_name} if object_name else {}
        if intersection_threshold is not None:
            params["intersection_threshold"] = float(intersection_threshold)
        if ignore_object_names:
            params["ignore_object_names"] = list(ignore_object_names)
        params["ignore_structural"] = bool(ignore_structural)
        return self._result_or_raise(self.call("detect_collision", params), "detect_collision")

    def detect_floating(
        self,
        compare_to_baseline: bool = True,
        auto_init_baseline: bool = True,
        ignore_ground_objects: bool = True,
    ) -> dict[str, Any]:
        return self._result_or_raise(
            self.call(
                "detect_floating",
                {
                    "compare_to_baseline": bool(compare_to_baseline),
                    "auto_init_baseline": bool(auto_init_baseline),
                    "ignore_ground_objects": bool(ignore_ground_objects),
                },
            ),
            "detect_floating",
        )

    def capture_scene_state(self) -> dict[str, Any]:
        return self._result_or_raise(self.call("capture_scene_state", {}), "capture_scene_state")

    def restore_scene_state(self, state: dict[str, Any]) -> dict[str, Any]:
        return self._result_or_raise(self.call("restore_scene_state", {"state": state}), "restore_scene_state")
