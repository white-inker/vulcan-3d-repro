from __future__ import annotations

from typing import Any


def close_to_pix_coordinate(constraints: list[Any]) -> list[float] | None:
    for item in constraints:
        if not isinstance(item, list) or len(item) < 3:
            continue
        if str(item[0]).strip().lower().replace("_", "") != "closetopix":
            continue
        coord = item[2]
        if (
            isinstance(coord, list)
            and len(coord) >= 2
            and isinstance(coord[0], (int, float))
            and isinstance(coord[1], (int, float))
        ):
            return [float(coord[0]), float(coord[1])]
    return None


def support_object_names_from_constraints(constraints: list[Any]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for item in constraints:
        if not isinstance(item, list) or len(item) < 3:
            continue
        key = str(item[0]).strip().lower().replace("_", "")
        if key not in {"contact", "nooverhang"}:
            continue
        plane_name = str(item[2]).strip()
        base = plane_name.rsplit("_", 1)[0] if plane_name.endswith("_up") else ""
        if base and base not in seen:
            seen.add(base)
            names.append(base)
    return names
