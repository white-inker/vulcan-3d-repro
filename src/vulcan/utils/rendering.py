from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover - optional runtime dependency
    Image = None
    ImageDraw = None

from vulcan.blender.mcp_client import BlenderMCPClient


class RenderManager:
    """Owns render calls, output-file normalization, and grid annotation."""

    def __init__(
        self,
        mcp: BlenderMCPClient,
        *,
        render_max_size: int,
        render_quality: str,
        grid_divisions: int = 10,
    ) -> None:
        self.mcp = mcp
        self.render_max_size = int(render_max_size)
        self.render_quality = str(render_quality or "default")
        self.grid_divisions = int(grid_divisions)

    @property
    def grid_annotation_available(self) -> bool:
        return Image is not None and ImageDraw is not None

    def ensure_render_file(self, expected_path: Path, render_result: dict[str, Any]) -> Path:
        if not isinstance(render_result, dict):
            raise RuntimeError("Invalid render result")
        if render_result.get("error"):
            raise RuntimeError(str(render_result.get("error")))

        candidates: list[Path] = [expected_path]
        fp = render_result.get("filepath")
        if isinstance(fp, str) and fp.strip():
            candidates.append(Path(fp).resolve())

        for _ in range(8):
            for candidate in candidates:
                if candidate.exists():
                    if candidate.resolve() != expected_path.resolve():
                        expected_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(str(candidate.resolve()), str(expected_path.resolve()))
                    return expected_path
            time.sleep(0.2)

        stem = expected_path.stem
        fallback_files = sorted(
            [p for p in expected_path.parent.glob(f"{stem}*") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in fallback_files:
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff"}:
                shutil.copyfile(str(path.resolve()), str(expected_path.resolve()))
                return expected_path

        raise FileNotFoundError(f"Render output not found: {expected_path}")

    def annotate_grid(self, image_path: Path, grid_divisions: int | None = None) -> None:
        if Image is None or ImageDraw is None:
            return
        if not image_path.exists():
            return
        try:
            img = Image.open(str(image_path))
            draw = ImageDraw.Draw(img)
            width, height = img.size
            n = max(2, int(grid_divisions or self.grid_divisions))
            minor_line_color = (80, 150, 185)
            major_line_color = (120, 210, 255)
            text_color = (220, 245, 255)
            label_divisions = min(10, n)
            label_indices = {int(round(j * n / label_divisions)) for j in range(label_divisions + 1)}
            for i in range(n + 1):
                x = int(round(i * width / n))
                y = int(round(i * height / n))
                is_major = i in label_indices
                line_color = major_line_color if is_major else minor_line_color
                draw.line([(x, 0), (x, height)], fill=line_color, width=1)
                draw.line([(0, y), (width, y)], fill=line_color, width=1)
                if not is_major:
                    continue
                label = f"{i / n:.1f}"
                draw.text((min(x + 2, width - 32), 2), label, fill=text_color)
                draw.text((2, min(y + 2, height - 12)), label, fill=text_color)
            img.save(str(image_path))
        except Exception:
            return

    def render_scene(self, path: Path, quality: str | None = None, annotate: bool = True) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        res = self.mcp.render_image(
            str(path.resolve()),
            max_size=self.render_max_size,
            render_quality=quality if quality is not None else self.render_quality,
        )
        self.ensure_render_file(path, res)
        if annotate:
            self.annotate_grid(path)
        return res

    def render_transition_visualization(
        self,
        path: Path,
        *,
        object_name: str,
        start_matrix: list[list[float]],
    ) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        res = self.mcp.render_transition_visualization(
            object_name=object_name,
            start_matrix=start_matrix,
            filepath=str(path.resolve()),
            max_size=self.render_max_size,
            render_quality=self.render_quality,
        )
        self.ensure_render_file(path, res)
        self.annotate_grid(path)
        return res
