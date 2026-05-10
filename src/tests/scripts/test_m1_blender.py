import importlib.util
import json
import os
import random
import traceback

import bpy

THIS_FILE = os.path.abspath(__file__)
DEFAULT_WORKDIR = os.path.abspath(os.path.join(os.path.dirname(THIS_FILE), "..", "..", ".."))
WORKDIR = os.environ.get("VULCAN_WORKDIR", DEFAULT_WORKDIR)

ADDON_PATH = os.path.join(WORKDIR, "addon.py")
OUT_DIR = os.path.join(WORKDIR, "runs", "m1_smoke")
OUT_JSON = os.path.join(OUT_DIR, "m1_test_result.json")
HIGHLIGHT_PNG = os.path.join(OUT_DIR, "highlight_cube.png")


def _load_addon_module(path):
    spec = importlib.util.spec_from_file_location("vulcan_addon", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup_min_scene():
    # 清空默认物体，构建一个最小可控场景
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "Plane"

    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 0.25))
    cube = bpy.context.active_object
    cube.name = "Cube"

    bpy.ops.object.camera_add(location=(0.0, -4.0, 2.2), rotation=(1.22, 0.0, 0.0))
    cam = bpy.context.active_object
    cam.name = "Camera"
    bpy.context.scene.camera = cam

    bpy.ops.object.light_add(type="SUN", location=(0.0, -2.5, 4.0))
    light = bpy.context.active_object
    light.name = "Sun"

    bpy.context.scene.render.resolution_x = 640
    bpy.context.scene.render.resolution_y = 480
    return plane, cube, cam, light


def _find_plane_probe_point(server, plane_name="Plane"):
    # 扫描网格，确保 ray_probe_for_plane 打到 Plane 而不是 Cube
    candidates = []
    for y in [0.85, 0.80, 0.75, 0.70, 0.65]:
        for x in [0.10, 0.20, 0.30, 0.70, 0.80, 0.90]:
            probe = server.ray_probe(x=x, y=y, include_plane=False)
            if probe.get("hit") and probe.get("object_name") == plane_name:
                candidates.append((x, y))
    if candidates:
        return candidates[0]
    # 兜底点：通常位于画面底部，优先命中地面
    return 0.15, 0.85


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(42)
    result = {"success": False, "checks": {}, "details": {}}

    try:
        addon = _load_addon_module(ADDON_PATH)
        server = addon.BlenderMCPServer()
        plane, cube, _cam, _light = _setup_min_scene()

        details = {}

        details["list_objects_in_area"] = server.list_objects_in_area(
            x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0, samples=6
        )
        details["list_objects_in_area_cube_focus"] = server.list_objects_in_area(
            x_min=0.40, y_min=0.60, x_max=0.60, y_max=0.85, samples=12
        )

        details["ray_probe"] = server.ray_probe(
            x=0.5, y=0.7, include_plane=True
        )

        plane_probe_x, plane_probe_y = _find_plane_probe_point(server, plane_name="Plane")
        details["ray_probe_for_plane_probe_coord"] = [plane_probe_x, plane_probe_y]
        details["ray_probe_for_plane"] = server.ray_probe_for_plane(x=plane_probe_x, y=plane_probe_y)

        details["render_with_highlight"] = server.render_with_highlight(
            object_names=["Cube"], filepath=HIGHLIGHT_PNG, image_format="PNG"
        )

        details["set_grounded_baseline"] = server.set_grounded_baseline()
        cube.location.z = 1.2
        details["cube_location_after_lift"] = [float(cube.location.x), float(cube.location.y), float(cube.location.z)]
        details["cube_aabb_after_lift"] = server._get_aabb(cube)
        details["cube_grounded_direct_after_lift"] = bool(server._is_grounded(cube))
        details["detect_floating_after_lift"] = server.detect_floating()
        cube.location.z = 0.25

        constraints = [
            ["ObjectName", "Cube"],
            ["CloseToPix", "center", [0.35, 0.68]],
            ["Contact", "down", "Plane_up"],
            ["NoOverhang", "down", "Plane_up", "full_only"],
        ]
        details["solve_constraints"] = server.solve_constraints(
            constraints=constraints,
            sigma_pix=0.1,
            samples=8,
            tau=2.0,
            ensure_collision_free=True,
        )
        details["detect_collision_after_solve"] = server.detect_collision(object_name="Cube")
        details["detect_floating_after_solve"] = server.detect_floating()

        baseline = details["set_grounded_baseline"]
        grounded_baseline = baseline.get("grounded_baseline", {})
        ground_exempt = set(baseline.get("ground_exempt_objects", []))

        area_objects = set(details["list_objects_in_area"].get("object_names", []))
        cube_focus_objects = set(details["list_objects_in_area_cube_focus"].get("object_names", []))
        floating_after_lift = set(details["detect_floating_after_lift"].get("floating_objects", []))
        floating_after_solve = set(details["detect_floating_after_solve"].get("floating_objects", []))
        collision_after_solve = details["detect_collision_after_solve"]
        solve = details["solve_constraints"]
        plane_probe = details["ray_probe_for_plane"]

        checks = {
            "list_objects_contains_plane": "Plane" in area_objects,
            "cube_visible_in_focus_area": "Cube" in cube_focus_objects,
            "ray_probe_hit": bool(details["ray_probe"].get("hit")) and details["ray_probe"].get("object_name") in {"Cube", "Plane"},
            "ray_probe_for_plane_hits_plane": bool(plane_probe.get("hit")) and plane_probe.get("object_name") == "Plane" and bool(plane_probe.get("plane_name")),
            "render_with_highlight_output_exists": os.path.exists(HIGHLIGHT_PNG),
            "solve_constraints_success": bool(details["solve_constraints"].get("success")),
            "baseline_cube_grounded": grounded_baseline.get("Cube") is True,
            "baseline_plane_ground_exempt_or_grounded": ("Plane" in ground_exempt) or (grounded_baseline.get("Plane") is True),
            "cube_floating_after_lift": "Cube" in floating_after_lift,
            "collision_free_after_solve": collision_after_solve.get("collided") is False and collision_after_solve.get("pair_count", -1) == 0,
            "cube_not_floating_after_solve": "Cube" not in floating_after_solve,
            "plane_not_floating_after_solve": "Plane" not in floating_after_solve,
            "solver_post_validations": solve.get("validations", {}).get("collision_free") is True and solve.get("validations", {}).get("floating_free") is True and solve.get("validations", {}).get("object_not_floating") is True and solve.get("validations", {}).get("contact_satisfied") is True,
            "solver_contact_gap_reasonable": (solve.get("contact_gap") is not None) and (float(solve.get("contact_gap")) <= 0.02),
        }

        result["checks"] = checks
        result["details"] = details
        result["success"] = all(checks.values())

    except Exception as exc:
        result["success"] = False
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps({"success": result["success"], "out_json": OUT_JSON}, ensure_ascii=False))


if __name__ == "__main__":
    main()
