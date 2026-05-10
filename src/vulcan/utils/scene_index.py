from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SceneIndex:
    """Lightweight lookup table for scene mesh names and object metadata."""

    object_names: list[str] = field(default_factory=list)
    object_name_set: set[str] = field(default_factory=set)
    object_details: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_scene_info(cls, scene_info: dict[str, Any]) -> "SceneIndex":
        index = cls()
        obj_items = scene_info.get("objects") if isinstance(scene_info, dict) else None
        if not isinstance(obj_items, list):
            return index
        for item in obj_items:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            if str(item.get("type")) != "MESH":
                continue
            name = str(item.get("name"))
            index.object_names.append(name)
            index.object_details[name] = {
                "world_location": item.get("location") or [],
                "world_dimensions": item.get("dimensions") or [],
                "materials": item.get("materials") or [],
            }
        index.object_name_set = set(index.object_names)
        return index

    @staticmethod
    def norm_object_key(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())

    @staticmethod
    def support_like_object_name(value: str) -> bool:
        key = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())
        terms = {"floor", "ground", "plane", "table", "desk", "rug", "carpet", "wall", "surface"}
        return bool(set(key.split()) & terms)

    def unique_scene_name_for_key(self, key: str) -> str | None:
        key = self.norm_object_key(key)
        if not key:
            return None
        matches = [name for name in self.object_names if self.norm_object_key(name) == key]
        return matches[0] if len(matches) == 1 else None

    def infer_requested_scene_object(self, instruction: str) -> str | None:
        tokens = {
            self.norm_object_key(tok)
            for tok in re.findall(r"[A-Za-z0-9_.]+", str(instruction or ""))
            if self.norm_object_key(tok)
        }
        if not tokens:
            return None
        scored: list[tuple[int, str]] = []
        for name in self.object_names:
            key = self.norm_object_key(name)
            if not key or self.support_like_object_name(name):
                continue
            score = 0
            if key in tokens:
                score += 100
            else:
                for tok in tokens:
                    if tok and (tok == key or tok in key or key in tok):
                        score += 60 if tok == key else 30
            if score > 0:
                scored.append((score, name))
        if not scored:
            return None
        scored.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        return scored[0][1]

    def canonical_scene_object_name(self, name: str) -> str | None:
        raw = str(name or "").strip()
        if not raw:
            return None
        if raw in self.object_name_set:
            return raw
        return self.unique_scene_name_for_key(raw)

    def canonical_plane_name(self, plane_name: str) -> tuple[str, dict[str, str] | None]:
        raw = str(plane_name or "").strip()
        if raw.endswith("_up"):
            base = raw.rsplit("_", 1)[0]
            canonical_base = self.canonical_scene_object_name(base)
            if canonical_base and canonical_base != base:
                fixed = f"{canonical_base}_up"
                return fixed, {"from": raw, "to": fixed, "reason": "canonical_plane_object_name"}
        return raw, None
