from __future__ import annotations

from typing import Any


def compact_tool_history(tool_history: list[dict] | None) -> list[dict[str, Any]]:
    """
    压缩 Executor 的工具观察历史。

    论文中的 Executor 需要"视觉工具观察"来消除歧义，但不需要完整 mesh 顶点、
    大块平面几何或其它 Blender 元数据。这里仅保留可供模型继续推理的证据：
    物体名、命中点、法线、平面名、区域统计和高亮图路径，从而降低上下文冗余。
    """
    if not tool_history:
        return []

    compact_history: list[dict[str, Any]] = []
    for item in tool_history:
        if not isinstance(item, dict):
            continue
        result = item.get("result")
        compact_result: dict[str, Any] | Any = result
        if isinstance(result, dict):
            compact_result = {
                "ok": result.get("ok", False),
            }
            if result.get("error"):
                compact_result["error"] = result.get("error")
            if "result" in result:
                compact_result["result"] = _keep_tool_payload(result.get("result"))
        compact_history.append(
            {
                "round": item.get("round"),
                "call_index": item.get("call_index"),
                "name": item.get("name"),
                "args": item.get("args"),
                "result": compact_result,
            }
        )
    return compact_history


def _keep_tool_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload

    keep_keys = {
        "area",
        "face_index",
        "grid_size",
        "hit",
        "hit_frequency",
        "hit_location",
        "image_coord",
        "location",
        "message",
        "normal",
        "object_name",
        "object_details",
        "object_names",
        "plane_name",
        "ray_direction",
        "success",
        "filepath",
        "highlighted",
        "missing",
    }
    compact: dict[str, Any] = {}
    for key in keep_keys:
        if key in payload:
            compact[key] = payload[key]

    plane = payload.get("plane")
    if isinstance(plane, dict):
        # 平面顶点列表会很长；Executor 只需要可引用的 plane_name、法线和中心。
        compact["plane"] = {
            k: plane[k]
            for k in ("plane_name", "object_name", "normal", "centroid", "face_count")
            if k in plane
        }
    return compact
