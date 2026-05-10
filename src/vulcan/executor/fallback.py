from __future__ import annotations

import re
from typing import Any


class ExecutorFallbackBuilder:
    """
    Build best-effort constraints when the Executor keeps calling tools without
    producing final constraints. This is recorded as an engineering deviation.
    """

    def build(
        self,
        *,
        updated_instruction: str,
        coordinate: list[float],
        scene_object_names: list[str],
        tool_history: list[dict[str, Any]],
        scene_object_details: dict[str, dict[str, Any]] | None = None,
        preserve_object_name: str | None = None,
        preserve_coordinate: list[float] | None = None,
    ) -> list[Any]:
        candidate_names: list[str] = []
        candidate_names.extend(scene_object_names)
        candidate_names.extend(self._extract_object_candidates_from_tool_history(tool_history))
        dedup_candidates = self._dedup_names(candidate_names)
        object_details = self._extract_object_details_from_tool_history(tool_history)
        if scene_object_details:
            for name, detail in scene_object_details.items():
                if isinstance(name, str) and isinstance(detail, dict):
                    object_details.setdefault(name, detail)

        moved_obj = preserve_object_name or self._infer_target_object_name(updated_instruction, dedup_candidates, object_details)
        plane_name = self._infer_support_plane_name(updated_instruction, tool_history, object_details)
        target_coordinate = (
            preserve_coordinate
            or self._coordinate_for_support_plane(plane_name, object_details)
            or coordinate
        )

        for item in reversed(tool_history):
            result = item.get("result") or {}
            payload = result.get("result") if isinstance(result, dict) else None
            if not isinstance(payload, dict):
                continue
            if moved_obj is None:
                names = payload.get("object_names")
                if isinstance(names, list) and names:
                    non_ground = [str(x) for x in names if isinstance(x, str) and not self._is_ground_like_name(str(x))]
                    moved_obj = non_ground[0] if non_ground else str(names[0])
            if plane_name is None and payload.get("hit") and payload.get("plane_name"):
                candidate_plane = str(payload.get("plane_name"))
                if self._support_plane_score(updated_instruction, candidate_plane, object_details) > 0.0:
                    plane_name = candidate_plane
            if moved_obj and plane_name:
                break

        if moved_obj is None:
            non_ground = [n for n in dedup_candidates if not self._is_ground_like_name(n)]
            moved_obj = non_ground[0] if non_ground else (dedup_candidates[0] if dedup_candidates else "Cube")

        fallback_constraints: list[Any] = [
            ["ObjectName", moved_obj],
            ["CloseToPix", "center", [float(target_coordinate[0]), float(target_coordinate[1])]],
        ]
        if plane_name:
            fallback_constraints.append(["Contact", "down", plane_name])
            fallback_constraints.append(["NoOverhang", "down", plane_name, "full_only"])
        return fallback_constraints

    @staticmethod
    def _dedup_names(names: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for name in names:
            if not isinstance(name, str):
                continue
            value = name.strip()
            if not value or value in seen:
                continue
            seen.add(value)
            out.append(value)
        return out

    @staticmethod
    def _norm_token(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(text).lower())

    @staticmethod
    def _is_ground_like_name(name: str) -> bool:
        n = re.sub(r"[^a-z0-9]+", " ", str(name).lower())
        ground_terms = {"floor", "ground", "table", "desk", "base", "surface", "rug", "carpet"}
        return any(term in n.split() or f" {term} " in f" {n} " for term in ground_terms)

    def _extract_object_candidates_from_tool_history(self, tool_history: list[dict[str, Any]]) -> list[str]:
        names: list[str] = []
        seen: set[str] = set()

        def _add(name: Any) -> None:
            if not isinstance(name, str):
                return
            n = name.strip()
            if not n or n in seen:
                return
            seen.add(n)
            names.append(n)

        for item in tool_history:
            result = item.get("result")
            payload = result.get("result") if isinstance(result, dict) else None
            if not isinstance(payload, dict):
                continue
            _add(payload.get("object_name"))
            _add(payload.get("name"))
            obj_names = payload.get("object_names")
            if isinstance(obj_names, list):
                for n in obj_names:
                    _add(n)
            obj_details = payload.get("object_details")
            if isinstance(obj_details, dict):
                for n in obj_details:
                    _add(n)
        return names

    def _extract_object_details_from_tool_history(self, tool_history: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        details: dict[str, dict[str, Any]] = {}
        for item in tool_history:
            result = item.get("result")
            payload = result.get("result") if isinstance(result, dict) else None
            if not isinstance(payload, dict):
                continue
            obj_details = payload.get("object_details")
            if not isinstance(obj_details, dict):
                continue
            for name, data in obj_details.items():
                if isinstance(name, str) and isinstance(data, dict):
                    details[name] = data
        return details

    @staticmethod
    def _detail_dimensions(detail: dict[str, Any]) -> tuple[float, float, float] | None:
        dims = detail.get("world_dimensions")
        if not isinstance(dims, list) or len(dims) < 3:
            return None
        try:
            return float(dims[0]), float(dims[1]), float(dims[2])
        except Exception:
            return None

    @staticmethod
    def _detail_z(detail: dict[str, Any]) -> float:
        loc = detail.get("world_location")
        if isinstance(loc, list) and len(loc) >= 3:
            try:
                return float(loc[2])
            except Exception:
                return 0.0
        return 0.0

    @staticmethod
    def _detail_material_text(detail: dict[str, Any]) -> str:
        mats = detail.get("materials")
        if not isinstance(mats, list):
            return ""
        return " ".join(str(m).lower() for m in mats)

    def _is_background_like_plane(self, plane_name: str, object_details: dict[str, dict[str, Any]]) -> bool:
        obj_name = str(plane_name).rsplit("_", 1)[0]
        detail = object_details.get(obj_name)
        if not isinstance(detail, dict):
            return False
        mats = self._detail_material_text(detail)
        if "bg" in mats or "background" in mats:
            return True
        dims = self._detail_dimensions(detail)
        if dims is None:
            return False
        dx, dy, dz = dims
        return dz <= 0.15 and max(dx, dy) >= 10.0

    @staticmethod
    def _wants_low_or_ground_support(updated_instruction: str) -> bool:
        text = str(updated_instruction or "").lower()
        return any(token in text for token in ("floor", "ground", "rug", "carpet", "mat"))

    def _support_plane_score(
        self,
        updated_instruction: str,
        plane_name: str,
        object_details: dict[str, dict[str, Any]],
    ) -> float:
        if not plane_name or self._is_background_like_plane(plane_name, object_details):
            return 0.0
        obj_name = str(plane_name).rsplit("_", 1)[0]
        detail = object_details.get(obj_name)
        if not isinstance(detail, dict):
            return 1.0
        dims = self._detail_dimensions(detail)
        if dims is None:
            return 1.0
        dx, dy, dz = dims
        if dz > 0.5 or min(dx, dy) < 0.25 or max(dx, dy) < 0.6:
            return 0.0
        area = dx * dy
        z = self._detail_z(detail)
        wants_ground = self._wants_low_or_ground_support(updated_instruction)
        if not wants_ground and (area > 18.0 or max(dx, dy) > 6.0):
            return 0.0
        score = min(area, 8.0)
        score += max(0.0, (0.5 - dz) * 4.0)
        if wants_ground:
            score += max(0.0, 2.0 - z)
        else:
            if z < 0.5:
                score -= 4.0
            elif z <= 2.6:
                score += max(0.0, 6.0 - abs(z - 1.5) * 1.5)
            else:
                score += max(0.0, 4.0 - (z - 2.6) * 3.0)
        return max(0.0, score)

    def _infer_support_plane_name(
        self,
        updated_instruction: str,
        tool_history: list[dict[str, Any]],
        object_details: dict[str, dict[str, Any]],
    ) -> str | None:
        tool_plane_candidates: list[str] = []
        for item in reversed(tool_history):
            result = item.get("result") or {}
            payload = result.get("result") if isinstance(result, dict) else None
            if not isinstance(payload, dict):
                continue
            plane_name = payload.get("plane_name")
            if isinstance(plane_name, str):
                tool_plane_candidates.append(plane_name)

        scored: list[tuple[float, str]] = []
        for plane_name in tool_plane_candidates:
            score = self._support_plane_score(updated_instruction, plane_name, object_details)
            if score > 0.0:
                scored.append((score + 1.0, plane_name))

        for name, detail in object_details.items():
            plane_name = f"{name}_up"
            score = self._support_plane_score(updated_instruction, plane_name, object_details)
            if score > 0.0:
                scored.append((score, plane_name))
        if not scored:
            return None
        scored.sort(reverse=True)
        return scored[0][1]

    @staticmethod
    def _coordinate_for_support_plane(
        plane_name: str | None,
        object_details: dict[str, dict[str, Any]],
    ) -> list[float] | None:
        if not plane_name:
            return None
        obj_name = str(plane_name).rsplit("_", 1)[0]
        detail = object_details.get(obj_name)
        if not isinstance(detail, dict):
            return None
        bbox = detail.get("projected_bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            return None
        try:
            x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
        except Exception:
            return None
        return [max(0.0, min(1.0, (x0 + x1) * 0.5)), max(0.0, min(1.0, (y0 + y1) * 0.5))]

    def _infer_target_object_name(
        self,
        updated_instruction: str,
        candidate_names: list[str],
        object_details: dict[str, dict[str, Any]] | None = None,
    ) -> str | None:
        ins = str(updated_instruction or "")
        lower_ins = ins.lower()
        names = [n for n in candidate_names if isinstance(n, str) and n.strip()]
        if not names:
            return None

        m_on = re.search(r"(?:put|move)\s+(?:the\s+)?([a-z0-9_]+)\s+(?:on|onto)\s+(?:the\s+)?([a-z0-9_]+)", lower_ins)
        if m_on:
            move_key = self._norm_token(m_on.group(1))
            scored = []
            for name in names:
                nn = self._norm_token(name)
                if move_key and (nn == move_key or move_key in nn):
                    score = 100 if nn == move_key else 80
                    if self._is_ground_like_name(name):
                        score -= 20
                    scored.append((score, name))
            if scored:
                scored.sort(reverse=True)
                return scored[0][1]

        stopwords = {
            "put", "move", "the", "a", "an", "on", "onto", "between", "and", "to", "of",
            "word", "letter", "with", "aligned", "centered", "center", "baseline", "in",
        }
        keywords = [
            self._norm_token(tok)
            for tok in re.findall(r"[A-Za-z0-9_]+", lower_ins)
            if self._norm_token(tok) and self._norm_token(tok) not in stopwords
        ]
        scored = []
        for name in names:
            nn = self._norm_token(name)
            if not nn:
                continue
            score = 0
            for k in keywords:
                if nn == k:
                    score += 40
                elif k in nn:
                    score += 20
            if self._is_ground_like_name(name):
                score -= 15
            if score > 0:
                scored.append((score, name))
        if scored:
            scored.sort(reverse=True)
            return scored[0][1]

        non_ground = [n for n in names if not self._is_ground_like_name(n)]
        return non_ground[0] if non_ground else names[0]
