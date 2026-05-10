# Code created by Siddharth Ahuja: www.github.com/ahujasid (c) 2025

import bpy
import bmesh
import mathutils
import math
import random
import json
import copy
import threading
import socket
import time
import tempfile
import traceback
import os
from bpy.props import IntProperty
from contextlib import suppress
from bpy_extras.object_utils import world_to_camera_view

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None

bl_info = {
    "name": "Blender MCP",
    "author": "BlenderMCP",
    "version": (1, 2),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > BlenderMCP",
    "description": "Connect Blender to Claude via MCP",
    "category": "Interface",
}

class BlenderMCPServer:
    def __init__(self, host='localhost', port=9876):
        self.host = host
        self.port = port
        self.running = False
        self.socket = None
        self.server_thread = None
        #
        self._plane_cache = {}
        #
        self._grounded_baseline = None

    def start(self):
        if self.running:
            print("Server is already running")
            return

        self.running = True

        try:
            # Create socket
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)

            # Start server thread
            self.server_thread = threading.Thread(target=self._server_loop)
            self.server_thread.daemon = True
            self.server_thread.start()

            print(f"BlenderMCP server started on {self.host}:{self.port}")
        except Exception as e:
            print(f"Failed to start server: {str(e)}")
            self.stop()

    def stop(self):
        self.running = False

        # Close socket
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
            self.socket = None

        # Wait for thread to finish
        if self.server_thread:
            try:
                if self.server_thread.is_alive():
                    self.server_thread.join(timeout=1.0)
            except:
                pass
            self.server_thread = None

        print("BlenderMCP server stopped")

    def _server_loop(self):
        """Main server loop in a separate thread"""
        print("Server thread started")
        self.socket.settimeout(1.0)  # Timeout to allow for stopping

        while self.running:
            try:
                # Accept new connection
                try:
                    client, address = self.socket.accept()
                    print(f"Connected to client: {address}")

                    # Handle client in a separate thread
                    client_thread = threading.Thread(
                        target=self._handle_client,
                        args=(client,)
                    )
                    client_thread.daemon = True
                    client_thread.start()
                except socket.timeout:
                    # Just check running condition
                    continue
                except Exception as e:
                    print(f"Error accepting connection: {str(e)}")
                    time.sleep(0.5)
            except Exception as e:
                print(f"Error in server loop: {str(e)}")
                if not self.running:
                    break
                time.sleep(0.5)

        print("Server thread stopped")

    def _handle_client(self, client):
        """Handle connected client"""
        print("Client handler started")
        client.settimeout(None)  # No timeout
        buffer = b''

        try:
            while self.running:
                # Receive data
                try:
                    data = client.recv(8192)
                    if not data:
                        print("Client disconnected")
                        break

                    buffer += data
                    try:
                        # Try to parse command
                        command = json.loads(buffer.decode('utf-8'))
                        buffer = b''

                        # Execute command in Blender's main thread
                        def execute_wrapper():
                            try:
                                response = self.execute_command(command)
                                response_json = json.dumps(response)
                                try:
                                    client.sendall(response_json.encode('utf-8'))
                                except:
                                    print("Failed to send response - client disconnected")
                            except Exception as e:
                                print(f"Error executing command: {str(e)}")
                                traceback.print_exc()
                                try:
                                    error_response = {
                                        "status": "error",
                                        "message": str(e)
                                    }
                                    client.sendall(json.dumps(error_response).encode('utf-8'))
                                except:
                                    pass
                            return None

                        # Schedule execution in main thread
                        bpy.app.timers.register(execute_wrapper, first_interval=0.0)
                    except json.JSONDecodeError:
                        # Incomplete data, wait for more
                        pass
                except Exception as e:
                    print(f"Error receiving data: {str(e)}")
                    break
        except Exception as e:
            print(f"Error in client handler: {str(e)}")
        finally:
            try:
                client.close()
            except:
                pass
            print("Client handler stopped")

    def execute_command(self, command):
        """Execute a command in the main Blender thread"""
        try:
            return self._execute_command_internal(command)

        except Exception as e:
            print(f"Error executing command: {str(e)}")
            traceback.print_exc()
            return {"status": "error", "message": str(e)}

    def _execute_command_internal(self, command):
        """Internal command execution with proper context"""
        cmd_type = command.get("type")
        params = command.get("params", {})

        # Base handlers that are always available
        handlers = {
            "get_scene_info": self.get_scene_info,
            "get_object_info": self.get_object_info,
            "get_viewport_screenshot": self.get_viewport_screenshot,
            "render_image": self.render_image,
            "render_transition_visualization": self.render_transition_visualization,
            "capture_scene_state": self.capture_scene_state,
            "restore_scene_state": self.restore_scene_state,
            # visual probing APIs
            "list_objects_in_area": self.list_objects_in_area,
            "list_all_object_in_view": self.list_all_object_in_view,
            "ray_probe": self.ray_probe,
            "ray_probe_for_plane": self.ray_probe_for_plane,
            "render_with_highlight": self.render_with_highlight,
            # solver / collision / floating APIs
            "solve_constraints": self.solve_constraints,
            "constraint_pose_solver": self.solve_constraints,
            "detect_collision": self.detect_collision,
            "check_collision": self.detect_collision,
            "detect_floating": self.detect_floating,
            "check_floating": self.detect_floating,
            "set_grounded_baseline": self.set_grounded_baseline,
        }

        handler = handlers.get(cmd_type)
        if handler:
            try:
                print(f"Executing handler for {cmd_type}")
                result = handler(**params)
                print(f"Handler execution complete")
                return {"status": "success", "result": result}
            except Exception as e:
                print(f"Error in handler: {str(e)}")
                traceback.print_exc()
                return {"status": "error", "message": str(e)}
        else:
            return {"status": "error", "message": f"Unknown command type: {cmd_type}"}



    def get_scene_info(self):
        """Get information about the current Blender scene"""
        try:
            print("Getting scene info...")
            # Simplify the scene info to reduce data size
            scene_info = {
                "name": bpy.context.scene.name,
                "object_count": len(bpy.context.scene.objects),
                "objects": [],
                "materials_count": len(bpy.data.materials),
            }

            # Collect minimal object information for all objects. The orchestrator uses
            # these names to canonicalize Executor constraints before calling the solver.
            for i, obj in enumerate(bpy.context.scene.objects):
                obj_info = {
                    "name": obj.name,
                    "type": obj.type,
                    # Only include basic location data
                    "location": [round(float(obj.location.x), 2),
                                round(float(obj.location.y), 2),
                                round(float(obj.location.z), 2)],
                }
                if obj.type == 'MESH':
                    obj_info["dimensions"] = [
                        round(float(obj.dimensions.x), 4),
                        round(float(obj.dimensions.y), 4),
                        round(float(obj.dimensions.z), 4),
                    ]
                    obj_info["materials"] = [
                        slot.material.name
                        for slot in obj.material_slots
                        if slot.material is not None
                    ]
                scene_info["objects"].append(obj_info)

            print(f"Scene info collected: {len(scene_info['objects'])} objects")
            return scene_info
        except Exception as e:
            print(f"Error in get_scene_info: {str(e)}")
            traceback.print_exc()
            return {"error": str(e)}

    @staticmethod
    def _matrix_to_rows(matrix):
        return [[float(matrix[r][c]) for c in range(4)] for r in range(4)]

    @staticmethod
    def _rows_to_matrix(rows):
        if not isinstance(rows, list) or len(rows) != 4:
            raise ValueError("Invalid matrix rows")
        return mathutils.Matrix(rows)

    @staticmethod
    def _object_parent_depth(obj):
        depth = 0
        cur = obj.parent
        while cur is not None:
            depth += 1
            cur = cur.parent
        return depth

    def capture_scene_state(self):
        """Capture world transforms and visibility flags of current scene objects."""
        objects = []
        for obj in bpy.context.scene.objects:
            objects.append(
                {
                    "name": obj.name,
                    "type": obj.type,
                    "parent": obj.parent.name if obj.parent else None,
                    "matrix_world": self._matrix_to_rows(obj.matrix_world),
                    "hide_viewport": bool(obj.hide_viewport),
                    "hide_render": bool(obj.hide_render),
                }
            )
        state = {
            "scene_name": bpy.context.scene.name,
            "active_camera": bpy.context.scene.camera.name if bpy.context.scene.camera else None,
            "objects": objects,
        }
        return {"success": True, "object_count": len(objects), "state": state}

    def restore_scene_state(self, state):
        """Restore scene state previously returned by capture_scene_state."""
        if not isinstance(state, dict):
            return {"success": False, "message": "state must be a dict"}

        items = state.get("objects") or []
        if not isinstance(items, list):
            return {"success": False, "message": "state.objects must be a list"}

        by_name = {}
        for item in items:
            name = str(item.get("name", ""))
            if name:
                by_name[name] = item

        # Restore parents first, then children to keep world-space transform stable.
        ordered_names = sorted(
            by_name.keys(),
            key=lambda n: self._object_parent_depth(bpy.data.objects[n]) if bpy.data.objects.get(n) else 0,
        )

        restored = 0
        missing = []
        for name in ordered_names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                missing.append(name)
                continue
            item = by_name[name]
            try:
                obj.matrix_world = self._rows_to_matrix(item.get("matrix_world"))
                obj.hide_viewport = bool(item.get("hide_viewport", obj.hide_viewport))
                obj.hide_render = bool(item.get("hide_render", obj.hide_render))
                restored += 1
            except Exception:
                traceback.print_exc()

        camera_name = state.get("active_camera")
        if camera_name:
            camera = bpy.data.objects.get(str(camera_name))
            if camera and camera.type == 'CAMERA':
                bpy.context.scene.camera = camera

        bpy.context.view_layer.update()
        return {
            "success": True,
            "restored_count": restored,
            "missing_objects": missing,
        }

    @staticmethod
    def _get_aabb(obj):
        """ Returns the world-space axis-aligned bounding box (AABB) of an object. """
        if obj.type != 'MESH':
            raise TypeError("Object must be a mesh")

        depsgraph = bpy.context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)

        # Get the bounding box corners in local space
        local_bbox_corners = [mathutils.Vector(corner) for corner in obj_eval.bound_box]

        # Convert to world coordinates
        world_bbox_corners = [obj_eval.matrix_world @ corner for corner in local_bbox_corners]

        # Compute axis-aligned min/max coordinates
        min_corner = mathutils.Vector(map(min, zip(*world_bbox_corners)))
        max_corner = mathutils.Vector(map(max, zip(*world_bbox_corners)))

        return [
            [*min_corner], [*max_corner]
        ]



    def get_object_info(self, name):
        """Get detailed information about a specific object"""
        obj = bpy.data.objects.get(name)
        if not obj:
            raise ValueError(f"Object not found: {name}")

        # Basic object info
        obj_info = {
            "name": obj.name,
            "type": obj.type,
            "location": [obj.location.x, obj.location.y, obj.location.z],
            "rotation": [obj.rotation_euler.x, obj.rotation_euler.y, obj.rotation_euler.z],
            "scale": [obj.scale.x, obj.scale.y, obj.scale.z],
            "visible": obj.visible_get(),
            "materials": [],
        }

        if obj.type == "MESH":
            bounding_box = self._get_aabb(obj)
            obj_info["world_bounding_box"] = bounding_box

        # Add material slots
        for slot in obj.material_slots:
            if slot.material:
                obj_info["materials"].append(slot.material.name)

        # Add mesh data if applicable
        if obj.type == 'MESH' and obj.data:
            mesh = obj.data
            obj_info["mesh"] = {
                "vertices": len(mesh.vertices),
                "edges": len(mesh.edges),
                "polygons": len(mesh.polygons),
            }

        return obj_info

    def get_viewport_screenshot(self, max_size=800, filepath=None, format="png"):
        """
        Capture a screenshot of the current 3D viewport and save it to the specified path.

        Parameters:
        - max_size: Maximum size in pixels for the largest dimension of the image
        - filepath: Path where to save the screenshot file
        - format: Image format (png, jpg, etc.)

        Returns success/error status
        """
        try:
            if not filepath:
                return {"error": "No filepath provided"}

            # Find the active 3D viewport
            area = None
            for a in bpy.context.screen.areas:
                if a.type == 'VIEW_3D':
                    area = a
                    break

            if not area:
                return {"error": "No 3D viewport found"}

            # Take screenshot with proper context override
            with bpy.context.temp_override(area=area):
                bpy.ops.screen.screenshot_area(filepath=filepath)

            # Load and resize if needed
            img = bpy.data.images.load(filepath)
            width, height = img.size

            if max(width, height) > max_size:
                scale = max_size / max(width, height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                img.scale(new_width, new_height)

                # Set format and save
                img.file_format = format.upper()
                img.save()
                width, height = new_width, new_height

            # Cleanup Blender image data
            bpy.data.images.remove(img)

            return {
                "success": True,
                "width": width,
                "height": height,
                "filepath": filepath
            }

        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def _normalize_render_quality(render_quality="default"):
        quality = str(render_quality or "default").strip().lower()
        if quality in {"fast", "preview", "workbench"}:
            return "fast"
        if quality in {"high", "final"}:
            return "high"
        return "default"

    def _render_quality_backup(self):
        scene = bpy.context.scene
        cycles = getattr(scene, "cycles", None)
        return {
            "engine": scene.render.engine,
            "resolution_x": scene.render.resolution_x,
            "resolution_y": scene.render.resolution_y,
            "resolution_percentage": scene.render.resolution_percentage,
            "display_light": getattr(scene.display.shading, "light", None),
            "display_color_type": getattr(scene.display.shading, "color_type", None),
            "display_background_type": getattr(scene.display.shading, "background_type", None),
            "display_show_object_outline": getattr(scene.display.shading, "show_object_outline", None),
            "use_simplify": getattr(scene.render, "use_simplify", None),
            "simplify_subdivision_render": getattr(scene.render, "simplify_subdivision_render", None),
            "eevee_taa_render_samples": getattr(getattr(scene, "eevee", None), "taa_render_samples", None),
            "cycles_device": getattr(cycles, "device", None),
            "cycles_samples": getattr(cycles, "samples", None),
            "cycles_preview_samples": getattr(cycles, "preview_samples", None),
            "cycles_use_denoising": getattr(cycles, "use_denoising", None),
            "cycles_denoiser": getattr(cycles, "denoiser", None),
            "cycles_max_bounces": getattr(cycles, "max_bounces", None),
            "cycles_diffuse_bounces": getattr(cycles, "diffuse_bounces", None),
            "cycles_glossy_bounces": getattr(cycles, "glossy_bounces", None),
            "cycles_transmission_bounces": getattr(cycles, "transmission_bounces", None),
            "cycles_transparent_max_bounces": getattr(cycles, "transparent_max_bounces", None),
            "cycles_use_fast_gi": getattr(cycles, "use_fast_gi", None),
        }

    def _set_render_engine(self, *engine_names):
        scene = bpy.context.scene
        for engine in engine_names:
            try:
                scene.render.engine = engine
                return True
            except Exception:
                continue
        return False

    def _configure_cycles_devices(self, *, prefer_gpu):
        scene = bpy.context.scene
        cycles = getattr(scene, "cycles", None)
        if cycles is None:
            return False
        if not prefer_gpu:
            with suppress(Exception):
                cycles.device = "CPU"
            return True
        prefs = bpy.context.preferences.addons.get("cycles")
        cycles_prefs = getattr(prefs, "preferences", None) if prefs else None
        if cycles_prefs is None:
            return False
        for device_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            enabled_gpu = False
            try:
                cycles_prefs.compute_device_type = device_type
                cycles_prefs.get_devices()
            except Exception:
                continue
            for device in getattr(cycles_prefs, "devices", []):
                dtype = str(getattr(device, "type", "")).upper()
                use_device = dtype != "CPU"
                with suppress(Exception):
                    device.use = use_device
                enabled_gpu = enabled_gpu or use_device
            if enabled_gpu:
                with suppress(Exception):
                    cycles.device = "GPU"
                return True
        return False

    def _apply_cycles_high_quality(self, max_size=None, *, prefer_gpu=True):
        scene = bpy.context.scene
        if not self._set_render_engine("CYCLES"):
            return False
        cycles = getattr(scene, "cycles", None)
        if cycles is None or not self._configure_cycles_devices(prefer_gpu=prefer_gpu):
            return False
        with suppress(Exception):
            cycles.samples = 192 if prefer_gpu else 128
        with suppress(Exception):
            cycles.preview_samples = 32
        with suppress(Exception):
            cycles.use_denoising = True
        with suppress(Exception):
            cycles.denoiser = "OPTIX" if prefer_gpu else "OPENIMAGEDENOISE"
        with suppress(Exception):
            cycles.max_bounces = 8
        with suppress(Exception):
            cycles.diffuse_bounces = 3
        with suppress(Exception):
            cycles.glossy_bounces = 3
        with suppress(Exception):
            cycles.transmission_bounces = 4
        with suppress(Exception):
            cycles.transparent_max_bounces = 8
        with suppress(Exception):
            cycles.use_fast_gi = False
        with suppress(Exception):
            scene.render.use_simplify = False
        with suppress(Exception):
            scene.render.simplify_subdivision_render = 1
        high_max = min(max_size * 2, 2048) if (max_size and max_size > 0) else 2048
        self._fit_render_resolution(high_max, allow_upscale=True)
        return True

    def _apply_eevee_high_quality(self, max_size=None):
        scene = bpy.context.scene
        if not self._set_render_engine("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            return False
        with suppress(Exception):
            scene.eevee.taa_render_samples = 96
        with suppress(Exception):
            scene.eevee.use_gtao = True
        with suppress(Exception):
            scene.eevee.gtao_distance = max(float(scene.eevee.gtao_distance), 5.0)
        with suppress(Exception):
            scene.eevee.gtao_factor = max(float(scene.eevee.gtao_factor), 1.5)
        with suppress(Exception):
            scene.render.use_simplify = False
        with suppress(Exception):
            scene.render.simplify_subdivision_render = 1
        with suppress(Exception):
            scene.eevee.use_ssr = True
        high_max = min(max_size * 2, 2048) if (max_size and max_size > 0) else 2048
        self._fit_render_resolution(high_max, allow_upscale=True)
        return True

    def _apply_render_quality(self, render_quality="default", max_size=None):
        scene = bpy.context.scene
        quality = self._normalize_render_quality(render_quality)
        backup = self._render_quality_backup()
        if quality == "default":
            for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
                try:
                    scene.render.engine = engine
                    break
                except Exception:
                    continue
            with suppress(Exception):
                scene.eevee.taa_render_samples = min(int(scene.eevee.taa_render_samples), 16)
            with suppress(Exception):
                scene.eevee.use_gtao = True
            with suppress(Exception):
                scene.eevee.gtao_distance = max(float(scene.eevee.gtao_distance), 3.0)
            with suppress(Exception):
                scene.eevee.gtao_factor = max(float(scene.eevee.gtao_factor), 1.0)
            with suppress(Exception):
                scene.render.use_simplify = True
            with suppress(Exception):
                scene.render.simplify_subdivision_render = 0
            self._fit_render_resolution(max_size)
            return backup

        if quality == "high":
            (
                self._apply_cycles_high_quality(max_size, prefer_gpu=True)
                or self._apply_cycles_high_quality(max_size, prefer_gpu=False)
                or self._apply_eevee_high_quality(max_size)
            )
            return backup

        if quality != "fast":
            return backup

        scene.render.engine = "BLENDER_WORKBENCH"
        with suppress(Exception):
            scene.display.shading.light = "STUDIO"
        with suppress(Exception):
            scene.display.shading.color_type = "OBJECT"
        with suppress(Exception):
            scene.display.shading.background_type = "WORLD"
        with suppress(Exception):
            scene.display.shading.show_object_outline = True
        self._fit_render_resolution(max_size)
        return backup

    def _fit_render_resolution(self, max_size=None, allow_upscale=False):
        try:
            max_size_i = int(max_size or 0)
        except Exception:
            max_size_i = 0
        if max_size_i <= 0:
            return
        scene = bpy.context.scene
        width = int(scene.render.resolution_x or max_size_i)
        height = int(scene.render.resolution_y or max_size_i)
        max_side = max(width, height)
        if max_side <= max_size_i and not allow_upscale:
            return
        scale = max_size_i / max_side
        scene.render.resolution_x = max(1, int(width * scale))
        scene.render.resolution_y = max(1, int(height * scale))
        scene.render.resolution_percentage = 100

    def _restore_render_quality(self, backup):
        if not isinstance(backup, dict):
            return
        scene = bpy.context.scene
        with suppress(Exception):
            scene.render.engine = backup.get("engine", scene.render.engine)
        for key, attr in [
            ("resolution_x", "resolution_x"),
            ("resolution_y", "resolution_y"),
            ("resolution_percentage", "resolution_percentage"),
        ]:
            value = backup.get(key)
            if value is not None:
                with suppress(Exception):
                    setattr(scene.render, attr, value)
        if backup.get("use_simplify") is not None:
            with suppress(Exception):
                scene.render.use_simplify = backup["use_simplify"]
        if backup.get("simplify_subdivision_render") is not None:
            with suppress(Exception):
                scene.render.simplify_subdivision_render = backup["simplify_subdivision_render"]
        if backup.get("eevee_taa_render_samples") is not None:
            with suppress(Exception):
                scene.eevee.taa_render_samples = backup["eevee_taa_render_samples"]
        cycles = getattr(scene, "cycles", None)
        if cycles is not None:
            for key, attr in [
                ("cycles_device", "device"),
                ("cycles_samples", "samples"),
                ("cycles_preview_samples", "preview_samples"),
                ("cycles_use_denoising", "use_denoising"),
                ("cycles_denoiser", "denoiser"),
                ("cycles_max_bounces", "max_bounces"),
                ("cycles_diffuse_bounces", "diffuse_bounces"),
                ("cycles_glossy_bounces", "glossy_bounces"),
                ("cycles_transmission_bounces", "transmission_bounces"),
                ("cycles_transparent_max_bounces", "transparent_max_bounces"),
                ("cycles_use_fast_gi", "use_fast_gi"),
            ]:
                value = backup.get(key)
                if value is not None:
                    with suppress(Exception):
                        setattr(cycles, attr, value)
        shading = scene.display.shading
        for key, attr in [
            ("display_light", "light"),
            ("display_color_type", "color_type"),
            ("display_background_type", "background_type"),
            ("display_show_object_outline", "show_object_outline"),
        ]:
            value = backup.get(key)
            if value is not None:
                with suppress(Exception):
                    setattr(shading, attr, value)

    def _load_resize_save_image(self, filepath, max_size=1024, format="png"):
        img = None
        try:
            img = bpy.data.images.load(filepath)
            width, height = img.size
            if max_size and int(max_size) > 0 and width and height:
                max_side = max(width, height)
                if max_side > int(max_size):
                    scale = int(max_size) / max_side
                    width = max(1, int(width * scale))
                    height = max(1, int(height * scale))
                    img.scale(width, height)
                    try:
                        img.file_format = str(format).upper()
                    except Exception:
                        img.file_format = "PNG"
                    img.save()
            return width, height
        finally:
            if img is not None:
                with suppress(Exception):
                    bpy.data.images.remove(img)

    def _render_viewport_context_image(self, filepath, max_size=1024, format="png", shading_type="MATERIAL"):
        scene = bpy.context.scene
        if scene.camera is None:
            return {"error": "No active camera in scene"}

        area = None
        region = None
        space = None
        for candidate_area in bpy.context.screen.areas:
            if candidate_area.type != 'VIEW_3D':
                continue
            area = candidate_area
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            space = next((s for s in area.spaces if s.type == 'VIEW_3D'), None)
            if region is not None and space is not None:
                break

        if area is None or region is None or space is None or space.region_3d is None:
            return {"error": "No usable 3D viewport found"}

        old_filepath = scene.render.filepath
        old_format = scene.render.image_settings.file_format
        old_view_perspective = space.region_3d.view_perspective
        old_shading_type = space.shading.type
        old_overlay = getattr(space.overlay, "show_overlays", None)
        requested_shading = str(shading_type or "MATERIAL").upper()
        if requested_shading not in {"MATERIAL", "RENDERED"}:
            requested_shading = "MATERIAL"
        try:
            scene.render.filepath = filepath
            try:
                scene.render.image_settings.file_format = str(format).upper()
            except Exception:
                scene.render.image_settings.file_format = "PNG"

            space.region_3d.view_perspective = 'CAMERA'
            space.shading.type = requested_shading
            with suppress(Exception):
                space.overlay.show_overlays = False
            with bpy.context.temp_override(area=area, region=region, space_data=space):
                bpy.ops.render.opengl(write_still=True, view_context=True)

            if not os.path.exists(filepath):
                return {"error": f"Viewport render did not write output: {filepath}"}
            width, height = self._load_resize_save_image(filepath, max_size=max_size, format=format)
            return {
                "success": True,
                "filepath": filepath,
                "width": width,
                "height": height,
                "camera": scene.camera.name if scene.camera else None,
                "render_type": "viewport_context",
                "viewport_shading": requested_shading,
                "render_engine": scene.render.engine,
            }
        except Exception as exc:
            return {"error": str(exc)}
        finally:
            with suppress(Exception):
                space.region_3d.view_perspective = old_view_perspective
            with suppress(Exception):
                space.shading.type = old_shading_type
            if old_overlay is not None:
                with suppress(Exception):
                    space.overlay.show_overlays = old_overlay
            scene.render.filepath = old_filepath
            scene.render.image_settings.file_format = old_format

    def render_image(self, filepath=None, max_size=1024, format="png", use_transparent_bg=False, render_quality="default"):
        """
        Render current scene from active camera and save image.
        Default uses a bounded-resolution Eevee camera render for a better
        speed/quality balance. Fast uses Workbench.
        """
        scene = bpy.context.scene
        old_filepath = scene.render.filepath
        old_transparent = scene.render.film_transparent
        render_backup = None
        quality = self._normalize_render_quality(render_quality)
        try:
            if not filepath:
                return {"error": "No filepath provided"}

            if scene.camera is None:
                return {"error": "No active camera in scene"}

            render_backup = (
                self._render_quality_backup()
                if quality == "high"
                else self._apply_render_quality(quality, max_size=max_size)
            )
            scene.render.filepath = filepath
            scene.render.film_transparent = bool(use_transparent_bg)

            if quality == "high":
                attempts = [
                    ("cycles_gpu", lambda: self._apply_cycles_high_quality(max_size, prefer_gpu=True)),
                    ("cycles_cpu", lambda: self._apply_cycles_high_quality(max_size, prefer_gpu=False)),
                    ("eevee", lambda: self._apply_eevee_high_quality(max_size)),
                ]
                errors = []
                for backend, apply_backend in attempts:
                    self._restore_render_quality(render_backup)
                    scene.render.filepath = filepath
                    scene.render.film_transparent = bool(use_transparent_bg)
                    if os.path.exists(filepath):
                        with suppress(Exception):
                            os.remove(filepath)
                    try:
                        if not apply_backend():
                            errors.append(f"{backend}: backend unavailable")
                            continue
                        bpy.ops.render.render(write_still=True)
                        if not os.path.exists(filepath):
                            raise RuntimeError(f"render did not write output: {filepath}")
                        width, height = self._load_resize_save_image(filepath, max_size=0, format=format)
                        return {
                            "success": True,
                            "filepath": filepath,
                            "width": width,
                            "height": height,
                            "camera": scene.camera.name,
                            "render_type": "camera_render",
                            "render_quality": quality,
                            "render_backend": backend,
                            "render_engine": scene.render.engine,
                            "denoising": backend.startswith("cycles"),
                        }
                    except Exception as exc:
                        errors.append(f"{backend}: {exc}")
                return {"error": "High quality render failed: " + " | ".join(errors)}

            #
            bpy.ops.render.render(write_still=False)
            render_result = bpy.data.images.get("Render Result")
            if render_result is None:
                return {"error": "Render Result not found"}

            img = None
            width = None
            height = None
            try:
                img = render_result.copy()
                img.filepath_raw = filepath
                try:
                    img.file_format = str(format).upper()
                except Exception:
                    img.file_format = "PNG"

                width, height = img.size
                if not width or not height:
                    width = int(scene.render.resolution_x or 0)
                    height = int(scene.render.resolution_y or 0)
                if max_size and int(max_size) > 0 and width and height:
                    max_side = max(width, height)
                    if max_side > int(max_size):
                        scale = int(max_size) / max_side
                        new_width = max(1, int(width * scale))
                        new_height = max(1, int(height * scale))
                        img.scale(new_width, new_height)
                        width, height = new_width, new_height
                img.save()
            finally:
                if img is not None:
                    with suppress(Exception):
                        bpy.data.images.remove(img)

            return {
                "success": True,
                "filepath": filepath,
                "width": width,
                "height": height,
                "camera": scene.camera.name,
                "render_type": "camera_render",
                "render_quality": quality,
                "render_engine": scene.render.engine,
            }
        except Exception as e:
            return {"error": str(e)}
        finally:
            scene.render.filepath = old_filepath
            scene.render.film_transparent = old_transparent
            self._restore_render_quality(render_backup)

    # region VULCAN M1 - Visual probing / solver / physics checks

    @staticmethod
    def _clamp01(v):
        return max(0.0, min(1.0, float(v)))

    @staticmethod
    def _to_float(v, default=0.0):
        try:
            return float(v)
        except Exception:
            return default

    def _get_active_camera(self):
        scene = bpy.context.scene
        if scene.camera and scene.camera.type == 'CAMERA':
            return scene.camera
        for obj in scene.objects:
            if obj.type == 'CAMERA':
                return obj
        raise RuntimeError("No active camera in scene")

    def _scene_ray_cast(self, origin, direction, max_distance=1000.0):
        """Internal helper."""
        scene = bpy.context.scene
        depsgraph = bpy.context.evaluated_depsgraph_get()

        try:
            result = scene.ray_cast(depsgraph, origin, direction, distance=max_distance)
        except TypeError:
            #
            result = scene.ray_cast(origin, direction)

        #
        if isinstance(result, tuple) and len(result) >= 6:
            hit, location, normal, face_index, hit_obj, matrix = result[:6]
            return hit, location, normal, face_index, hit_obj, matrix

        raise RuntimeError("Unsupported ray_cast return signature")

    def _get_camera_frame_world(self, camera, scene):
        frame_local = camera.data.view_frame(scene=scene)
        frame_world = [camera.matrix_world @ p for p in frame_local]

        #
        annotated = []
        for p in frame_world:
            uv = world_to_camera_view(scene, camera, p)
            annotated.append((p, uv.x, uv.y))

        #
        top_two = sorted(sorted(annotated, key=lambda x: x[2], reverse=True)[:2], key=lambda x: x[1])
        bottom_two = sorted(sorted(annotated, key=lambda x: x[2])[:2], key=lambda x: x[1])

        tl = top_two[0][0]
        tr = top_two[1][0]
        bl = bottom_two[0][0]
        br = bottom_two[1][0]
        return tl, tr, bl, br

    def _camera_ray_from_normalized(self, x, y):
        """


        """
        scene = bpy.context.scene
        camera = self._get_active_camera()
        x = self._clamp01(x)
        y = self._clamp01(y)

        tl, tr, bl, br = self._get_camera_frame_world(camera, scene)
        top = tl.lerp(tr, x)
        bottom = bl.lerp(br, x)
        point_on_frame = top.lerp(bottom, y)

        origin = camera.matrix_world.translation.copy()
        direction = (point_on_frame - origin).normalized()
        return origin, direction, camera

    @staticmethod
    def _vec_to_list(vec):
        return [float(vec.x), float(vec.y), float(vec.z)]

    def _project_to_image_coord(self, point_world, camera=None):
        scene = bpy.context.scene
        camera = camera or self._get_active_camera()
        uv = world_to_camera_view(scene, camera, point_world)
        #
        return [float(uv.x), float(1.0 - uv.y)]

    def _object_bbox_corners_world(self, obj):
        depsgraph = bpy.context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)
        return [obj_eval.matrix_world @ mathutils.Vector(corner) for corner in obj_eval.bound_box]

    def _object_center_world(self, obj):
        corners = self._object_bbox_corners_world(obj)
        center = mathutils.Vector((0.0, 0.0, 0.0))
        for c in corners:
            center += c
        return center / max(len(corners), 1)

    def _object_bottom_center_world(self, obj):
        corners = self._object_bbox_corners_world(obj)
        if not corners:
            return obj.matrix_world.translation.copy()
        min_z = min(c.z for c in corners)
        eps = 1e-5
        bottom = [c for c in corners if abs(c.z - min_z) <= eps]
        if not bottom:
            bottom = [c for c in corners if c.z == min_z]
        center = mathutils.Vector((0.0, 0.0, 0.0))
        for c in bottom:
            center += c
        return center / max(len(bottom), 1)

    def _get_mesh_objects(self, include_hidden=False, object_names=None):
        names = set(object_names) if object_names else None
        objs = []
        for obj in bpy.context.scene.objects:
            if obj.type != 'MESH':
                continue
            if names and obj.name not in names:
                continue
            if not include_hidden and not obj.visible_get():
                continue
            objs.append(obj)
        return objs

    def _extract_coplanar_faces(self, obj, seed_face_index, cosine_threshold=0.95):
        if obj.type != 'MESH' or obj.data is None:
            return [], mathutils.Vector((0.0, 0.0, 1.0)), []

        mesh = obj.data
        if seed_face_index < 0 or seed_face_index >= len(mesh.polygons):
            return [], mathutils.Vector((0.0, 0.0, 1.0)), []

        normal_xform = obj.matrix_world.to_3x3().inverted().transposed()
        seed_normal = (normal_xform @ mesh.polygons[seed_face_index].normal).normalized()

        edge_to_faces = {}
        for poly in mesh.polygons:
            for edge_key in poly.edge_keys:
                edge_to_faces.setdefault(edge_key, []).append(poly.index)

        queue = [seed_face_index]
        visited = {seed_face_index}

        while queue:
            cur = queue.pop(0)
            cur_poly = mesh.polygons[cur]
            for edge_key in cur_poly.edge_keys:
                for nb in edge_to_faces.get(edge_key, []):
                    if nb in visited:
                        continue
                    nb_normal = (normal_xform @ mesh.polygons[nb].normal).normalized()
                    if nb_normal.dot(seed_normal) >= cosine_threshold:
                        visited.add(nb)
                        queue.append(nb)

        vert_indices = set()
        for fi in visited:
            for vid in mesh.polygons[fi].vertices:
                vert_indices.add(vid)

        vertices_world = [obj.matrix_world @ mesh.vertices[vid].co for vid in vert_indices]
        return sorted(list(visited)), seed_normal, vertices_world

    def _register_plane(self, plane_name, object_name, face_indices, normal, vertices):
        centroid = mathutils.Vector((0.0, 0.0, 0.0))
        if vertices:
            for v in vertices:
                centroid += v
            centroid /= len(vertices)
        self._plane_cache[plane_name] = {
            "plane_name": plane_name,
            "object_name": object_name,
            "face_indices": list(face_indices),
            "normal": self._vec_to_list(normal.normalized() if normal.length > 0 else mathutils.Vector((0, 0, 1))),
            "centroid": self._vec_to_list(centroid),
            "vertices": [self._vec_to_list(v) for v in vertices],
        }
        return self._plane_cache[plane_name]

    def _resolve_plane_data(self, plane_name):
        if plane_name in self._plane_cache:
            return self._plane_cache[plane_name]

        #
        if plane_name.endswith("_up"):
            obj_name = plane_name.rsplit("_", 1)[0]
            obj = bpy.data.objects.get(obj_name)
            if obj and obj.type == 'MESH':
                aabb = self._get_aabb(obj)
                mn = aabb[0]
                mx = aabb[1]
                z_top = mx[2]
                vertices = [
                    mathutils.Vector((mn[0], mn[1], z_top)),
                    mathutils.Vector((mn[0], mx[1], z_top)),
                    mathutils.Vector((mx[0], mn[1], z_top)),
                    mathutils.Vector((mx[0], mx[1], z_top)),
                ]
                data = self._register_plane(
                    plane_name=plane_name,
                    object_name=obj.name,
                    face_indices=[],
                    normal=mathutils.Vector((0.0, 0.0, 1.0)),
                    vertices=vertices,
                )
                data["bounds_xy"] = [float(mn[0]), float(mx[0]), float(mn[1]), float(mx[1])]
                return data

        #
        if "_" in plane_name:
            obj_name, suffix = plane_name.rsplit("_", 1)
            if suffix.isdigit():
                obj = bpy.data.objects.get(obj_name)
                if obj and obj.type == 'MESH':
                    faces, normal, vertices = self._extract_coplanar_faces(obj, int(suffix), cosine_threshold=0.95)
                    if vertices:
                        return self._register_plane(
                            plane_name=plane_name,
                            object_name=obj.name,
                            face_indices=faces,
                            normal=normal,
                            vertices=vertices,
                        )

        return None

    def list_objects_in_area(self, x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0, samples=12, max_distance=1000.0):
        """






        """
        x0 = self._clamp01(min(x_min, x_max))
        x1 = self._clamp01(max(x_min, x_max))
        y0 = self._clamp01(min(y_min, y_max))
        y1 = self._clamp01(max(y_min, y_max))
        n = max(2, min(64, int(samples)))

        hit_objects = {}
        hit_samples = 0

        for iy in range(n):
            for ix in range(n):
                x = x0 + (x1 - x0) * ((ix + 0.5) / n)
                y = y0 + (y1 - y0) * ((iy + 0.5) / n)
                origin, direction, _ = self._camera_ray_from_normalized(x, y)
                hit, _, _, _, obj, _ = self._scene_ray_cast(origin, direction, max_distance=max_distance)
                if hit and obj is not None:
                    hit_samples += 1
                    hit_objects[obj.name] = hit_objects.get(obj.name, 0) + 1

        camera = self._get_active_camera()
        projected_overlaps = {}
        projected_bboxes = {}
        for obj in self._get_mesh_objects(include_hidden=False):
            try:
                corners = self._object_bbox_corners_world(obj)
                uv = [self._project_to_image_coord(c, camera=camera) for c in corners]
            except Exception:
                continue
            if not uv:
                continue
            ox0 = max(0.0, min(1.0, min(p[0] for p in uv)))
            ox1 = max(0.0, min(1.0, max(p[0] for p in uv)))
            oy0 = max(0.0, min(1.0, min(p[1] for p in uv)))
            oy1 = max(0.0, min(1.0, max(p[1] for p in uv)))
            iw = max(0.0, min(x1, ox1) - max(x0, ox0))
            ih = max(0.0, min(y1, oy1) - max(y0, oy0))
            overlap = iw * ih
            if overlap > 0.0:
                projected_overlaps[obj.name] = overlap
                projected_bboxes[obj.name] = [ox0, oy0, ox1, oy1]

        for name in projected_overlaps:
            hit_objects.setdefault(name, 0)

        sorted_objects = sorted(
            hit_objects.items(),
            key=lambda kv: (kv[1], projected_overlaps.get(kv[0], 0.0)),
            reverse=True,
        )
        object_details = {}
        for name, count in sorted_objects[:40]:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != 'MESH':
                continue
            try:
                dx, dy, dz = self._object_dimensions_from_aabb(obj)
                bbox_min, bbox_max = self._get_aabb(obj)
                loc = obj.location
                object_details[name] = {
                    "hit_frequency": int(count),
                    "projected_overlap": float(projected_overlaps.get(name, 0.0)),
                    "projected_bbox": projected_bboxes.get(name),
                    "world_location": [float(loc.x), float(loc.y), float(loc.z)],
                    "world_dimensions": [float(dx), float(dy), float(dz)],
                    "world_bbox_min": [float(v) for v in bbox_min],
                    "world_bbox_max": [float(v) for v in bbox_max],
                    "materials": [
                        slot.material.name
                        for slot in obj.material_slots
                        if slot.material is not None
                    ],
                }
            except Exception:
                continue
        return {
            "area": [x0, y0, x1, y1],
            "grid_size": n,
            "sample_count": n * n,
            "hit_sample_count": hit_samples,
            "object_names": [name for name, _ in sorted_objects],
            "hit_frequency": {name: count for name, count in sorted_objects},
            "projected_overlap": {
                name: projected_overlaps[name]
                for name in sorted(projected_overlaps, key=projected_overlaps.get, reverse=True)
            },
            "object_details": object_details,
        }

    def list_all_object_in_view(self, samples=12, max_distance=1000.0):
        """Internal helper."""
        return self.list_objects_in_area(
            x_min=0.0,
            y_min=0.0,
            x_max=1.0,
            y_max=1.0,
            samples=samples,
            max_distance=max_distance,
        )

    def _object_dimensions_from_aabb(self, obj):
        mn, mx = self._get_aabb(obj)
        return (
            float(mx[0] - mn[0]),
            float(mx[1] - mn[1]),
            float(mx[2] - mn[2]),
        )

    def _is_large_background_like_object(self, obj):
        if obj is None or obj.type != 'MESH':
            return False
        try:
            dx, dy, dz = self._object_dimensions_from_aabb(obj)
        except Exception:
            return False
        material_names = {
            str(slot.material.name).lower()
            for slot in obj.material_slots
            if slot.material is not None
        }
        if "bg" in material_names or "background" in material_names:
            return True
        return dz <= 0.15 and max(dx, dy) >= 10.0

    def _support_candidate_from_projected_area(self, x, y, radius=0.06):
        x0 = self._clamp01(float(x) - float(radius))
        y0 = self._clamp01(float(y) - float(radius))
        x1 = self._clamp01(float(x) + float(radius))
        y1 = self._clamp01(float(y) + float(radius))
        area = self.list_objects_in_area(x0, y0, x1, y1, samples=8, max_distance=1000.0)
        overlaps = area.get("projected_overlap", {})
        if not isinstance(overlaps, dict):
            return None

        candidates = []
        for name, overlap in overlaps.items():
            obj = bpy.data.objects.get(str(name))
            if obj is None or obj.type != 'MESH':
                continue
            if self._is_large_background_like_object(obj):
                continue
            try:
                dx, dy, dz = self._object_dimensions_from_aabb(obj)
            except Exception:
                continue
            if dz > 0.35:
                continue
            if min(dx, dy) < 0.35 or max(dx, dy) < 0.8:
                continue
            surface_area = max(0.0, dx * dy)
            if surface_area > 25.0:
                continue
            try:
                overlap_f = float(overlap)
            except Exception:
                overlap_f = 0.0
            candidates.append((overlap_f, surface_area, -dz, obj))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[:3], reverse=True)
        return candidates[0][3]

    def ray_probe(self, x, y, max_distance=1000.0, include_plane=False, plane_cosine_threshold=0.95):
        """





        """
        origin, direction, _ = self._camera_ray_from_normalized(x, y)
        hit, location, normal, face_index, obj, _ = self._scene_ray_cast(origin, direction, max_distance=max_distance)

        result = {
            "hit": bool(hit),
            "image_coord": [self._clamp01(x), self._clamp01(y)],
            "ray_origin": self._vec_to_list(origin),
            "ray_direction": self._vec_to_list(direction),
        }

        if not hit or obj is None:
            return result

        result.update({
            "object_name": obj.name,
            "face_index": int(face_index),
            "location": self._vec_to_list(location),
            "normal": self._vec_to_list(normal.normalized() if normal.length > 0 else normal),
        })

        if include_plane and obj.type == 'MESH' and face_index >= 0:
            faces, plane_normal, vertices = self._extract_coplanar_faces(
                obj=obj,
                seed_face_index=face_index,
                cosine_threshold=float(plane_cosine_threshold),
            )
            if vertices:
                plane_name = f"{obj.name}_{face_index}"
                plane_data = self._register_plane(
                    plane_name=plane_name,
                    object_name=obj.name,
                    face_indices=faces,
                    normal=plane_normal,
                    vertices=vertices,
                )
                result["plane_name"] = plane_name
                result["plane"] = plane_data

        return result

    def ray_probe_for_plane(self, x, y, max_distance=1000.0, plane_cosine_threshold=0.95):
        """




        """
        probe = self.ray_probe(
            x=x,
            y=y,
            max_distance=max_distance,
            include_plane=True,
            plane_cosine_threshold=plane_cosine_threshold,
        )
        if not probe.get("hit"):
            return {"hit": False, "message": "No hit from ray probe", "image_coord": [self._clamp01(x), self._clamp01(y)]}
        if "plane_name" not in probe:
            return {
                "hit": True,
                "object_name": probe.get("object_name"),
                "message": "Hit object is not a mesh plane candidate",
            }
        hit_obj = bpy.data.objects.get(str(probe.get("object_name") or ""))
        if self._is_large_background_like_object(hit_obj):
            candidate = self._support_candidate_from_projected_area(x, y)
            if candidate is not None:
                plane_name = f"{candidate.name}_up"
                plane_data = self._resolve_plane_data(plane_name)
                if plane_data is not None:
                    return {
                        "hit": True,
                        "object_name": candidate.name,
                        "face_index": None,
                        "plane_name": plane_name,
                        "plane": plane_data,
                        "hit_location": probe.get("location"),
                        "fallback_from": probe.get("plane_name"),
                        "message": "Ray hit a large background plane; selected projected support candidate instead.",
                    }
        return {
            "hit": True,
            "object_name": probe.get("object_name"),
            "face_index": probe.get("face_index"),
            "plane_name": probe.get("plane_name"),
            "plane": probe.get("plane"),
            "hit_location": probe.get("location"),
        }

    @staticmethod
    def _highlight_palette():
        return [
            (0.00, 1.00, 1.00),
            (0.04, 0.28, 1.00),
            (1.00, 0.00, 1.00),
            (1.00, 1.00, 0.00),
            (0.00, 1.00, 0.18),
            (1.00, 0.04, 0.04),
            (1.00, 0.46, 0.00),
            (0.56, 0.00, 1.00),
            (1.00, 1.00, 1.00),
        ]

    @staticmethod
    def _color_luma(rgb):
        return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])

    @classmethod
    def _color_distance(cls, a, b):
        dr = float(a[0]) - float(b[0])
        dg = float(a[1]) - float(b[1])
        db = float(a[2]) - float(b[2])
        chroma = math.sqrt(dr * dr + dg * dg + db * db)
        return chroma + 0.45 * abs(cls._color_luma(a) - cls._color_luma(b))

    @staticmethod
    def _rgb_from_value(value):
        try:
            if value is None or len(value) < 3:
                return None
            return (
                max(0.0, min(1.0, float(value[0]))),
                max(0.0, min(1.0, float(value[1]))),
                max(0.0, min(1.0, float(value[2]))),
            )
        except Exception:
            return None

    def _material_rgb_samples(self, obj):
        samples = []
        for slot in getattr(obj, "material_slots", []):
            mat = getattr(slot, "material", None)
            if mat is None:
                continue
            rgb = self._rgb_from_value(getattr(mat, "diffuse_color", None))
            if rgb is not None:
                samples.append(rgb)
            if getattr(mat, "use_nodes", False) and mat.node_tree is not None:
                for node in mat.node_tree.nodes:
                    if node.type != 'BSDF_PRINCIPLED':
                        continue
                    base = node.inputs.get("Base Color")
                    rgb = self._rgb_from_value(getattr(base, "default_value", None))
                    if rgb is not None:
                        samples.append(rgb)
        if not samples:
            rgb = self._rgb_from_value(getattr(obj, "color", None))
            if rgb is not None:
                samples.append(rgb)
        return samples

    def _visible_scene_color_samples(self, focus_object_names=None):
        focus = {str(name) for name in (focus_object_names or [])}
        samples = []
        scene = bpy.context.scene
        world = getattr(scene, "world", None)
        if world is not None:
            rgb = self._rgb_from_value(getattr(world, "color", None))
            if rgb is not None:
                samples.append((rgb, 0.6))
        for obj in self._get_mesh_objects(include_hidden=False):
            if str(obj.name).startswith("_MCP_"):
                continue
            bbox = self._object_projected_bbox(obj)
            if bbox:
                x0, y0, x1, y1 = bbox
                area_weight = max(0.08, min(3.0, (x1 - x0) * (y1 - y0) * 18.0))
            else:
                area_weight = 0.08
            if obj.name in focus:
                area_weight *= 1.75
            for rgb in self._material_rgb_samples(obj):
                samples.append((rgb, area_weight))
        return samples

    def _adaptive_highlight_palette(self, object_names=None, count=8):
        candidates = self._highlight_palette()
        samples = self._visible_scene_color_samples(focus_object_names=object_names)
        if not samples:
            return candidates
        total_weight = sum(max(0.001, float(w)) for _, w in samples)
        avg_scene = tuple(
            sum(float(rgb[i]) * max(0.001, float(w)) for rgb, w in samples) / total_weight
            for i in range(3)
        )
        selected = []
        remaining = list(candidates)
        while remaining and len(selected) < int(count):
            best = None
            best_score = -1.0
            for color in remaining:
                weighted_dist = sum(
                    self._color_distance(color, rgb) * max(0.001, float(w))
                    for rgb, w in samples
                ) / total_weight
                closest_dist = min(self._color_distance(color, rgb) for rgb, _ in samples)
                avg_dist = self._color_distance(color, avg_scene)
                selected_spacing = (
                    min(self._color_distance(color, prev) for prev in selected)
                    if selected
                    else 1.0
                )
                score = weighted_dist + 0.9 * closest_dist + 0.55 * avg_dist + 0.35 * selected_spacing
                if score > best_score:
                    best_score = score
                    best = color
            selected.append(best)
            remaining.remove(best)
        return selected or candidates

    def _create_emission_material(self, mat_name, color_rgb):
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()

        emission = nodes.new(type='ShaderNodeEmission')
        emission.location = (0, 0)
        emission.inputs["Color"].default_value = (float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]), 1.0)
        emission.inputs["Strength"].default_value = 4.0

        output = nodes.new(type='ShaderNodeOutputMaterial')
        output.location = (220, 0)
        links.new(emission.outputs["Emission"], output.inputs["Surface"])
        return mat

    def _object_projected_bbox(self, obj):
        try:
            camera = self._get_active_camera()
            corners = self._object_bbox_corners_world(obj)
            uv = [self._project_to_image_coord(c, camera=camera) for c in corners]
        except Exception:
            return None
        if not uv:
            return None
        x0 = max(0.0, min(1.0, min(p[0] for p in uv)))
        x1 = max(0.0, min(1.0, max(p[0] for p in uv)))
        y0 = max(0.0, min(1.0, min(p[1] for p in uv)))
        y1 = max(0.0, min(1.0, max(p[1] for p in uv)))
        if x1 <= x0 or y1 <= y0:
            return None
        return [x0, y0, x1, y1]

    def _annotate_highlight_overlay(self, filepath, object_names, palette, min_box_frac=0.075):
        if Image is None or ImageDraw is None:
            return False
        try:
            img = Image.open(filepath).convert("RGBA")
            draw = ImageDraw.Draw(img, "RGBA")
            width, height = img.size
            font = ImageFont.load_default() if ImageFont is not None else None
            for idx, name in enumerate(object_names):
                obj = bpy.data.objects.get(name)
                if obj is None or obj.type != 'MESH':
                    continue
                bbox = self._object_projected_bbox(obj)
                if not bbox:
                    continue
                x0, y0, x1, y1 = bbox
                px0, py0 = x0 * width, y0 * height
                px1, py1 = x1 * width, y1 * height
                cx, cy = (px0 + px1) * 0.5, (py0 + py1) * 0.5
                min_side = max(18.0, min(width, height) * float(min_box_frac))
                bw, bh = px1 - px0, py1 - py0
                if bw < min_side:
                    px0 = cx - min_side * 0.5
                    px1 = cx + min_side * 0.5
                if bh < min_side:
                    py0 = cy - min_side * 0.5
                    py1 = cy + min_side * 0.5
                pad = max(6, int(min(width, height) * 0.008))
                px0 = max(0, px0 - pad)
                py0 = max(0, py0 - pad)
                px1 = min(width - 1, px1 + pad)
                py1 = min(height - 1, py1 + pad)
                color = palette[idx % len(palette)]
                rgb = tuple(int(max(0, min(1, c)) * 255) for c in color)
                outline = rgb + (255,)
                fill = rgb + (42,)
                dark = (0, 0, 0, 230)
                draw.rectangle([px0, py0, px1, py1], fill=fill)
                for offset in range(0, 7):
                    draw.rectangle([px0 - offset, py0 - offset, px1 + offset, py1 + offset], outline=outline, width=1)
            img.convert("RGB").save(filepath)
            return True
        except Exception:
            traceback.print_exc()
            return False

    def _create_highlight_marker_objects(self, obj, color_rgb, idx=0):
        dims = self._object_dimensions_from_aabb(obj)
        max_dim = max(float(v) for v in dims)
        mat = self._create_emission_material(f"_MCP_OBJECT_HIGHLIGHT_MAT_{obj.name}_{idx}", color_rgb)
        with suppress(Exception):
            mat.node_tree.nodes["Emission"].inputs["Strength"].default_value = 10.0

        objects = []
        overlay = obj.copy()
        overlay.data = obj.data.copy()
        overlay.animation_data_clear()
        overlay.name = f"_MCP_OBJECT_HIGHLIGHT_{obj.name}_{idx}"
        overlay.data.materials.clear()
        overlay.data.materials.append(mat)
        overlay.matrix_world = obj.matrix_world.copy()
        bpy.context.scene.collection.objects.link(overlay)
        wire = overlay.modifiers.new(name="_MCP_OBJECT_HIGHLIGHT_WIREFRAME", type='WIREFRAME')
        wire.thickness = max(0.012, min(0.05, max_dim * 0.08))
        wire.use_even_offset = True
        wire.use_replace = True
        objects.append(overlay)
        return {"objects": objects, "material": mat}

    def _cleanup_highlight_marker(self, marker):
        for obj in marker.get("objects", []):
            data = getattr(obj, "data", None)
            with suppress(Exception):
                bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None:
                with suppress(Exception):
                    if hasattr(bpy.data, "meshes") and data.name in bpy.data.meshes:
                        bpy.data.meshes.remove(data, do_unlink=True)
                with suppress(Exception):
                    if hasattr(bpy.data, "curves") and data.name in bpy.data.curves:
                        bpy.data.curves.remove(data, do_unlink=True)
        mat = marker.get("material")
        if mat is not None:
            with suppress(Exception):
                bpy.data.materials.remove(mat, do_unlink=True)

    def render_with_highlight(self, object_names, filepath=None, image_format="PNG", max_size=0, render_quality="default"):
        """




        """
        if isinstance(object_names, str):
            object_names = [x.strip() for x in object_names.split(",") if x.strip()]
        object_names = object_names or []

        if not filepath:
            suffix = ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                filepath = f.name

        scene = bpy.context.scene
        old_filepath = scene.render.filepath
        old_format = scene.render.image_settings.file_format

        created_mats = []
        created_markers = []
        backup_slots = {}
        backup_colors = {}
        highlighted = []
        missing = []
        palette = self._adaptive_highlight_palette(object_names, count=max(8, len(object_names)))
        use_material_fallback = False

        try:
            #
            for idx, name in enumerate(object_names):
                obj = bpy.data.objects.get(name)
                if not obj or obj.type != 'MESH':
                    missing.append(name)
                    continue

                backup_slots[obj.name] = [slot.material for slot in obj.material_slots]
                backup_colors[obj.name] = tuple(obj.color)
                color = palette[idx % len(palette)]
                try:
                    created_markers.append(self._create_highlight_marker_objects(obj, color, idx=idx))
                except Exception:
                    traceback.print_exc()
                    use_material_fallback = Image is None or ImageDraw is None
                if use_material_fallback:
                    mat = self._create_emission_material(f"_MCP_HIGHLIGHT_{obj.name}_{idx}", color)
                    created_mats.append(mat)
                    obj.color = (float(color[0]), float(color[1]), float(color[2]), 1.0)

                    if len(obj.material_slots) == 0:
                        obj.data.materials.append(mat)
                    else:
                        for slot in obj.material_slots:
                            slot.material = mat
                highlighted.append(obj.name)

            render_max = int(max_size) if (max_size and int(max_size) > 0) else 1024
            render_res = self.render_image(
                filepath=filepath,
                max_size=render_max,
                format="png",
                use_transparent_bg=False,
                render_quality=render_quality,
            )
            if render_res.get("error"):
                return {"error": render_res.get("error")}
            width = render_res.get("width")
            height = render_res.get("height")
            overlay_highlight = False

            return {
                "success": True,
                "filepath": filepath,
                "highlighted_objects": highlighted,
                "missing_objects": missing,
                "overlay_highlight": bool(overlay_highlight),
                "object_highlight": len(created_markers),
                "width": width,
                "height": height,
            }
        finally:
            #
            for obj_name, materials in backup_slots.items():
                obj = bpy.data.objects.get(obj_name)
                if not obj or obj.type != 'MESH':
                    continue
                if obj_name in backup_colors:
                    obj.color = backup_colors[obj_name]
                if len(materials) == 0:
                    obj.data.materials.clear()
                else:
                    for i, mat in enumerate(materials):
                        if i < len(obj.material_slots):
                            obj.material_slots[i].material = mat

            for mat in created_mats:
                with suppress(Exception):
                    bpy.data.materials.remove(mat)
            for marker in created_markers:
                self._cleanup_highlight_marker(marker)

            scene.render.filepath = old_filepath
            scene.render.image_settings.file_format = old_format

    def _create_ghost_material(self, mat_name, color_rgb=(0.2, 0.8, 1.0), alpha=0.35):
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        mat.blend_method = 'BLEND'
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()

        bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
        bsdf.location = (0, 0)
        bsdf.inputs["Base Color"].default_value = (float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]), 1.0)
        bsdf.inputs["Alpha"].default_value = float(alpha)

        output = nodes.new(type='ShaderNodeOutputMaterial')
        output.location = (220, 0)
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
        return mat

    def render_transition_visualization(
        self,
        object_name,
        start_matrix,
        filepath=None,
        format="png",
        max_size=1024,
        render_quality="default",
    ):
        """
        Render a visual transition from a starting transform to the object's current transform.
        A temporary semi-transparent duplicate is placed at `start_matrix`, a green
        trajectory line is drawn from the start center to the current object center,
        """
        obj = bpy.data.objects.get(str(object_name))
        if obj is None or obj.type != 'MESH':
            return {"error": f"Object not found or not mesh: {object_name}"}
        if not filepath:
            return {"error": "No filepath provided"}

        scene = bpy.context.scene
        if scene.camera is None:
            return {"error": "No active camera in scene"}

        try:
            mat_start = self._rows_to_matrix(start_matrix)
        except Exception:
            return {"error": "Invalid start_matrix"}

        curve_obj = None
        curve_data = None
        line_mat = None
        try:
            start_corners = [mat_start @ mathutils.Vector(corner) for corner in obj.bound_box]
            start_center = mathutils.Vector((0.0, 0.0, 0.0))
            for corner in start_corners:
                start_center += corner
            start_center /= max(len(start_corners), 1)
            end_center = self._object_center_world(obj)
            dims = self._object_dimensions_from_aabb(obj)
            max_dim = max(0.01, max(float(v) for v in dims))
            palette = self._adaptive_highlight_palette([obj.name], count=1)
            line_color = palette[0] if palette else (0.0, 1.0, 1.0)

            curve_data = bpy.data.curves.new(name=f"_MCP_TRAJ_{obj.name}", type='CURVE')
            curve_data.dimensions = '3D'
            spline = curve_data.splines.new(type='POLY')
            spline.points.add(1)
            spline.points[0].co = (float(start_center.x), float(start_center.y), float(start_center.z), 1.0)
            spline.points[1].co = (float(end_center.x), float(end_center.y), float(end_center.z), 1.0)
            curve_data.bevel_depth = max(0.008, min(0.025, max_dim * 0.045))
            curve_data.bevel_resolution = 6
            curve_obj = bpy.data.objects.new(name=f"_MCP_TRAJ_OBJ_{obj.name}", object_data=curve_data)
            bpy.context.scene.collection.objects.link(curve_obj)
            curve_obj.color = (float(line_color[0]), float(line_color[1]), float(line_color[2]), 1.0)
            line_mat = self._create_emission_material(f"_MCP_TRAJ_MAT_{obj.name}", line_color)
            with suppress(Exception):
                line_mat.node_tree.nodes["Emission"].inputs["Strength"].default_value = 8.0
            curve_obj.data.materials.append(line_mat)

            render_res = self.render_image(
                filepath=filepath,
                max_size=max_size,
                format=format,
                use_transparent_bg=False,
                render_quality=render_quality,
            )
            if render_res.get("error"):
                return render_res
            render_res["visualization"] = {
                "object_name": obj.name,
                "start_center": self._vec_to_list(start_center),
                "end_center": self._vec_to_list(end_center),
                "includes": ["trajectory"],
            }
            return render_res
        finally:
            if curve_obj is not None:
                with suppress(Exception):
                    bpy.data.objects.remove(curve_obj, do_unlink=True)
            if curve_data is not None:
                with suppress(Exception):
                    bpy.data.curves.remove(curve_data, do_unlink=True)
            if line_mat is not None:
                with suppress(Exception):
                    bpy.data.materials.remove(line_mat, do_unlink=True)

    @staticmethod
    def _aabb_intersects(aabb_a, aabb_b, margin=0.0):
        a_min, a_max = aabb_a
        b_min, b_max = aabb_b
        m = float(margin)
        for axis in range(3):
            if float(a_max[axis]) <= float(b_min[axis]) + m:
                return False
            if float(b_max[axis]) <= float(a_min[axis]) + m:
                return False
        return True

    def _duplicate_mesh_object(self, obj, name_prefix="_MCP_TMP"):
        dup = obj.copy()
        dup.data = obj.data.copy()
        dup.animation_data_clear()
        dup.name = f"{name_prefix}_{obj.name}_{int(time.time() * 1000) % 100000}"
        bpy.context.scene.collection.objects.link(dup)
        return dup

    def _cleanup_temp_object(self, obj):
        if obj is None:
            return
        mesh_data = obj.data
        with suppress(Exception):
            bpy.data.objects.remove(obj, do_unlink=True)
        if mesh_data is not None:
            with suppress(Exception):
                bpy.data.meshes.remove(mesh_data, do_unlink=True)

    def _to_collision_proxy(self, obj, solidify_thickness=0.0015, remesh_voxel_size=0.02):
        proxy = self._duplicate_mesh_object(obj, name_prefix="_MCP_COLL_PROXY")
        proxy.modifiers.clear()

        solid = proxy.modifiers.new(name="_MCP_SOLIDIFY", type='SOLIDIFY')
        solid.thickness = max(1e-5, float(solidify_thickness))
        solid.offset = 0.0
        solid.use_rim = True
        solid.use_even_offset = True

        remesh = proxy.modifiers.new(name="_MCP_REMESH", type='REMESH')
        remesh.mode = 'VOXEL'
        remesh.voxel_size = max(1e-4, float(remesh_voxel_size))
        remesh.use_smooth_shade = False
        return proxy

    def _mesh_volume(self, mesh):
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            if len(bm.faces) == 0:
                return 0.0
            bm.normal_update()
            return abs(float(bm.calc_volume(signed=True)))
        finally:
            bm.free()

    def _intersection_volume_boolean(
        self,
        obj_a,
        obj_b,
        solidify_thickness=0.0015,
        remesh_voxel_size=0.02,
    ):
        depsgraph = bpy.context.evaluated_depsgraph_get()
        proxy_a = None
        proxy_b = None
        inter = None
        eval_mesh = None
        try:
            proxy_a = self._to_collision_proxy(
                obj_a,
                solidify_thickness=solidify_thickness,
                remesh_voxel_size=remesh_voxel_size,
            )
            proxy_b = self._to_collision_proxy(
                obj_b,
                solidify_thickness=solidify_thickness,
                remesh_voxel_size=remesh_voxel_size,
            )
            inter = self._duplicate_mesh_object(proxy_a, name_prefix="_MCP_COLL_INTER")
            inter.modifiers.clear()
            bool_mod = inter.modifiers.new(name="_MCP_BOOLEAN", type='BOOLEAN')
            bool_mod.operation = 'INTERSECT'
            bool_mod.solver = 'EXACT'
            bool_mod.object = proxy_b

            eval_obj = inter.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
            if eval_mesh is None:
                return 0.0
            return self._mesh_volume(eval_mesh)
        finally:
            with suppress(Exception):
                if inter is not None and eval_mesh is not None:
                    inter.evaluated_get(depsgraph).to_mesh_clear()
            self._cleanup_temp_object(inter)
            self._cleanup_temp_object(proxy_a)
            self._cleanup_temp_object(proxy_b)

    @staticmethod
    def _aabb_xy_overlap(aabb_a, aabb_b, min_overlap=1e-6):
        a_min, a_max = aabb_a
        b_min, b_max = aabb_b
        overlap_x = min(float(a_max[0]), float(b_max[0])) - max(float(a_min[0]), float(b_min[0]))
        overlap_y = min(float(a_max[1]), float(b_max[1])) - max(float(a_min[1]), float(b_min[1]))
        return (overlap_x > float(min_overlap)) and (overlap_y > float(min_overlap))

    @staticmethod
    def _point_in_aabb_xy(point, aabb, margin=0.0):
        p = point
        a_min, a_max = aabb
        m = float(margin)
        return (float(a_min[0]) - m <= float(p.x) <= float(a_max[0]) + m) and (
            float(a_min[1]) - m <= float(p.y) <= float(a_max[1]) + m
        )

    def _is_ground_object(self, obj, scene_min_bottom=None, ground_z_epsilon=0.02):
        """


        """
        if obj.type != 'MESH':
            return False

        name = obj.name.lower()
        if any(k in name for k in ["floor", "ground", "plane"]):
            return True

        aabb = self._get_aabb(obj)
        mn, mx = aabb
        dx = float(mx[0] - mn[0])
        dy = float(mx[1] - mn[1])
        dz = float(mx[2] - mn[2])
        bottom = float(mn[2])

        if scene_min_bottom is None:
            mesh_objs = self._get_mesh_objects(include_hidden=True)
            if not mesh_objs:
                scene_min_bottom = bottom
            else:
                scene_min_bottom = min(float(self._get_aabb(o)[0][2]) for o in mesh_objs)

        near_scene_bottom = bottom <= float(scene_min_bottom) + float(ground_z_epsilon)
        large_flat_surface = (max(dx, dy) >= 1.0) and (dz <= 0.2)
        return near_scene_bottom and large_flat_surface

    def detect_collision(
        self,
        object_name=None,
        object_names=None,
        ignore_object_names=None,
        ignore_structural=True,
        margin=0.0,
        include_hidden=False,
        intersection_threshold=0.01,
        solidify_thickness=0.0015,
        remesh_voxel_size=0.02,
    ):
        candidates = self._get_mesh_objects(include_hidden=include_hidden, object_names=object_names)
        ignore_names = {
            str(name)
            for name in (ignore_object_names or [])
            if isinstance(name, str) and str(name).strip()
        }

        def _material_text(obj):
            parts = []
            for slot in getattr(obj, "material_slots", []):
                mat = getattr(slot, "material", None)
                if mat is not None:
                    parts.append(str(mat.name).lower())
            return " ".join(parts)

        def _is_structural_collision_object(obj):
            if not bool(ignore_structural) or obj.type != 'MESH':
                return False
            mats = _material_text(obj)
            if any(token in mats for token in ("bg", "background", "brick wall")):
                return True
            mn, mx = self._get_aabb(obj)
            dx = float(mx[0] - mn[0])
            dy = float(mx[1] - mn[1])
            dz = float(mx[2] - mn[2])
            if max(dx, dy) >= 5.0 and dz <= 0.9:
                return True
            return False

        def _ignored_other(obj):
            return obj.name in ignore_names or _is_structural_collision_object(obj)

        #
        def _pair_intersection_volume(a, b):
            if not self._aabb_intersects(self._get_aabb(a), self._get_aabb(b), margin=margin):
                return 0.0
            try:
                return float(
                    self._intersection_volume_boolean(
                        a,
                        b,
                        solidify_thickness=solidify_thickness,
                        remesh_voxel_size=remesh_voxel_size,
                    )
                )
            except Exception:
                traceback.print_exc()
                return 1e-6

        if object_name:
            obj = bpy.data.objects.get(object_name)
            if not obj or obj.type != 'MESH':
                return {"collided": False, "collision_pairs": [], "message": f"Object not found or not mesh: {object_name}"}
            others = [o for o in candidates if o.name != object_name and not _ignored_other(o)]
            if not others:
                others = [
                    o for o in self._get_mesh_objects(include_hidden=include_hidden)
                    if o.name != object_name and not _ignored_other(o)
                ]
            pairs = []
            for other in others:
                inter_vol = _pair_intersection_volume(obj, other)
                if inter_vol > float(intersection_threshold):
                    pairs.append([obj.name, other.name, inter_vol])
            return {
                "collided": len(pairs) > 0,
                "object_name": obj.name,
                "ignored_object_names": sorted(ignore_names),
                "ignore_structural": bool(ignore_structural),
                "collision_pairs": pairs,
                "pair_count": len(pairs),
                "intersection_threshold": float(intersection_threshold),
                "method": "solidify+remesh+boolean",
            }

        pairs = []
        for i in range(len(candidates)):
            a = candidates[i]
            for j in range(i + 1, len(candidates)):
                b = candidates[j]
                inter_vol = _pair_intersection_volume(a, b)
                if inter_vol > float(intersection_threshold):
                    pairs.append([a.name, b.name, inter_vol])

        return {
            "collided": len(pairs) > 0,
            "collision_pairs": pairs,
            "pair_count": len(pairs),
            "object_count": len(candidates),
            "intersection_threshold": float(intersection_threshold),
            "method": "solidify+remesh+boolean",
        }

    def _raycast_support_below(self, obj, start_point, max_distance=10.0):
        origin = mathutils.Vector(start_point) + mathutils.Vector((0.0, 0.0, 0.02))
        direction = mathutils.Vector((0.0, 0.0, -1.0))
        prev_hide_viewport = bool(obj.hide_viewport)
        prev_hide_render = bool(obj.hide_render)
        try:
            obj.hide_viewport = True
            obj.hide_render = True
            bpy.context.view_layer.update()
            hit, loc, normal, face_index, hit_obj, _ = self._scene_ray_cast(origin, direction, max_distance=float(max_distance))
            if (not hit) or (hit_obj is None):
                return None
            return {
                "object": hit_obj,
                "location": loc,
                "normal": normal,
                "face_index": face_index,
            }
        finally:
            obj.hide_viewport = prev_hide_viewport
            obj.hide_render = prev_hide_render
            bpy.context.view_layer.update()

    def _is_grounded_raycast(self, obj, tolerance=0.01, support_penetration_tol=0.01):
        if obj.type != 'MESH':
            return True
        mesh_objs = self._get_mesh_objects(include_hidden=True)
        if not mesh_objs:
            return True
        scene_min_bottom = min(float(self._get_aabb(o)[0][2]) for o in mesh_objs)
        if self._is_ground_object(obj, scene_min_bottom=scene_min_bottom):
            return True

        bottom_center = self._object_bottom_center_world(obj)
        support = self._raycast_support_below(obj, bottom_center, max_distance=10.0)
        if support is None:
            return False
        hit_loc = support["location"]
        gap = float(bottom_center.z) - float(hit_loc.z)
        tol = float(tolerance)
        pen_tol = float(support_penetration_tol)
        return (-pen_tol <= gap <= tol)

    def _is_grounded(self, obj, tolerance=0.01, support_penetration_tol=0.01):
        """



        """
        if obj.type != 'MESH':
            return True

        mesh_objs = self._get_mesh_objects(include_hidden=True)
        if not mesh_objs:
            return True

        scene_min_bottom = min(float(self._get_aabb(o)[0][2]) for o in mesh_objs)
        if self._is_ground_object(obj, scene_min_bottom=scene_min_bottom):
            return True

        aabb_obj = self._get_aabb(obj)
        obj_min, _obj_max = aabb_obj
        obj_bottom_z = float(obj_min[2])
        bottom_center = self._object_bottom_center_world(obj)
        tol = float(tolerance)
        pen_tol = float(support_penetration_tol)

        #
        if obj_bottom_z <= scene_min_bottom + tol:
            return True

        for other in mesh_objs:
            if other.name == obj.name:
                continue

            aabb_other = self._get_aabb(other)
            other_min, other_max = aabb_other
            other_top_z = float(other_max[2])
            gap = obj_bottom_z - other_top_z

            #
            if not (-pen_tol <= gap <= tol):
                continue

            overlap = self._aabb_xy_overlap(aabb_obj, aabb_other, min_overlap=1e-6)
            center_supported = self._point_in_aabb_xy(bottom_center, aabb_other, margin=1e-4)
            if overlap or center_supported:
                return True

        return False

    def set_grounded_baseline(self, object_names=None, include_hidden=False, tolerance=0.01):
        objs = self._get_mesh_objects(include_hidden=include_hidden, object_names=object_names)
        scene_min_bottom = None
        if objs:
            scene_min_bottom = min(float(self._get_aabb(o)[0][2]) for o in objs)

        baseline = {}
        ground_exempt_objects = []
        for obj in objs:
            if self._is_ground_object(obj, scene_min_bottom=scene_min_bottom):
                baseline[obj.name] = True
                ground_exempt_objects.append(obj.name)
            else:
                baseline[obj.name] = self._is_grounded_raycast(obj, tolerance=tolerance)
        self._grounded_baseline = baseline
        return {
            "success": True,
            "grounded_baseline": baseline,
            "ground_exempt_objects": sorted(ground_exempt_objects),
            "object_count": len(objs),
        }

    def detect_floating(
        self,
        object_names=None,
        include_hidden=False,
        tolerance=0.01,
        compare_to_baseline=True,
        auto_init_baseline=True,
        ignore_ground_objects=True,
    ):
        """

        """
        objs = self._get_mesh_objects(include_hidden=include_hidden, object_names=object_names)
        if auto_init_baseline and compare_to_baseline and self._grounded_baseline is None:
            self.set_grounded_baseline(object_names=[o.name for o in objs], include_hidden=include_hidden, tolerance=tolerance)

        current = {}
        ground_exempt_objects = []
        scene_min_bottom = None
        if objs:
            scene_min_bottom = min(float(self._get_aabb(o)[0][2]) for o in objs)
        for obj in objs:
            if ignore_ground_objects and self._is_ground_object(obj, scene_min_bottom=scene_min_bottom):
                current[obj.name] = True
                ground_exempt_objects.append(obj.name)
            else:
                current[obj.name] = self._is_grounded_raycast(obj, tolerance=tolerance)

        floating_now = sorted([name for name, grounded in current.items() if not grounded])
        newly_floating = []
        if compare_to_baseline and self._grounded_baseline is not None:
            for name, grounded_now in current.items():
                was_grounded = self._grounded_baseline.get(name, False)
                if was_grounded and not grounded_now:
                    newly_floating.append(name)
            newly_floating = sorted(newly_floating)

        return {
            "floating": len(floating_now) > 0,
            "floating_objects": floating_now,
            "newly_floating_objects": newly_floating,
            "current_grounded": current,
            "ground_exempt_objects": sorted(ground_exempt_objects),
            "baseline_initialized": self._grounded_baseline is not None,
        }

    def _parse_constraints(self, constraints):
        """




        """
        parsed = {
            "object_name": None,
            "close_to_pix": None,      # {"anchor":"center|down", "coord":[x,y]}
            "contact": None,           # {"dir":"down|side|up", "plane":"..."}
            "no_overhang": None,       # {"dir":"down", "plane":"...", "mode":"full_only|center"}
            "distance": None,          # {"other":"name", "value": meters}
            "face_to": None,           # str
            "back_to": None,           # str
            "rotate": None,            # deg
        }

        if not isinstance(constraints, list):
            return parsed

        for item in constraints:
            ctype = None
            args = []
            if isinstance(item, dict):
                if ("type" in item) or ("name" in item):
                    ctype = str(item.get("type", item.get("name", ""))).strip()
                    args = item.get("args", item.get("value", []))
                elif len(item) == 1:
                    k, v = next(iter(item.items()))
                    ctype = str(k).strip()
                    args = v
                else:
                    ctype = str(item.get("type", "")).strip()
                    args = item.get("args", [])
            elif isinstance(item, (list, tuple)) and len(item) > 0:
                ctype = str(item[0]).strip()
                args = list(item[1:])
            else:
                continue

            if not isinstance(args, (list, tuple)):
                args = [args]

            key = ctype.lower()
            if key in ("objectname", "object_name") and args:
                parsed["object_name"] = str(args[0])
            elif key in ("closetopix", "close_to_pix") and len(args) >= 2:
                anchor = str(args[0]).lower()
                coord = args[1]
                if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                    parsed["close_to_pix"] = {
                        "anchor": "down" if anchor == "down" else "center",
                        "coord": [self._clamp01(coord[0]), self._clamp01(coord[1])],
                    }
            elif key == "contact" and len(args) >= 2:
                parsed["contact"] = {"dir": str(args[0]).lower(), "plane": str(args[1])}
            elif key == "nooverhang" and len(args) >= 3:
                parsed["no_overhang"] = {
                    "dir": str(args[0]).lower(),
                    "plane": str(args[1]),
                    "mode": str(args[2]).lower(),
                }
            elif key == "distance" and len(args) >= 2:
                parsed["distance"] = {"other": str(args[0]), "value": self._to_float(args[1], default=0.0)}
            elif key == "faceto" and len(args) >= 1:
                parsed["face_to"] = str(args[0])
            elif key == "backto" and len(args) >= 1:
                parsed["back_to"] = str(args[0])
            elif key == "rotate" and len(args) >= 1:
                parsed["rotate"] = self._to_float(args[0], default=0.0)

        return parsed

    def _move_object_anchor_to(self, obj, target_point, anchor="center"):
        target = mathutils.Vector(target_point)
        if anchor == "down":
            current = self._object_bottom_center_world(obj)
        else:
            current = self._object_center_world(obj)
        delta = target - current
        obj.matrix_world.translation = obj.matrix_world.translation + delta

    def _apply_contact_constraint(self, obj, plane_data, contact_dir="down"):
        normal = mathutils.Vector(plane_data["normal"]).normalized()
        plane_point = mathutils.Vector(plane_data["centroid"])
        target_proj = plane_point.dot(normal)

        contact_points = self._object_contact_points(obj, normal, contact_dir=contact_dir)
        if not contact_points:
            return

        if contact_dir == "up":
            src_proj = max(p.dot(normal) for p in contact_points)
        elif contact_dir == "side":
            src_proj = sum(p.dot(normal) for p in contact_points) / len(contact_points)
        else:
            src_proj = min(p.dot(normal) for p in contact_points)

        delta = (target_proj - src_proj) * normal
        obj.matrix_world.translation = obj.matrix_world.translation + delta

    def _object_contact_points(self, obj, normal, contact_dir="down", eps=1e-5):
        """





        """
        corners = self._object_bbox_corners_world(obj)
        if not corners:
            return []
        n = mathutils.Vector(normal).normalized()
        dots = [c.dot(n) for c in corners]
        if str(contact_dir).lower() == "up":
            target = max(dots)
        elif str(contact_dir).lower() == "side":
            center = sum(dots) / len(dots)
            return [c for c, d in zip(corners, dots) if abs(d - center) <= max(eps, 1e-3)]
        else:
            target = min(dots)
        pts = [c for c, d in zip(corners, dots) if abs(d - target) <= max(eps, 1e-4)]
        return pts or corners

    @staticmethod
    def _cross2(a, b):
        return float(a[0]) * float(b[1]) - float(a[1]) * float(b[0])

    def _plane_basis(self, plane_data):
        """Internal helper."""
        normal = mathutils.Vector(plane_data["normal"]).normalized()
        origin = mathutils.Vector(plane_data["centroid"])
        vertices = [mathutils.Vector(v) for v in plane_data.get("vertices", [])]

        u = None
        for p in vertices:
            cand = p - origin
            cand = cand - cand.dot(normal) * normal
            if cand.length > 1e-6:
                u = cand.normalized()
                break
        if u is None:
            axis = mathutils.Vector((1.0, 0.0, 0.0))
            if abs(axis.dot(normal)) > 0.9:
                axis = mathutils.Vector((0.0, 1.0, 0.0))
            u = (axis - axis.dot(normal) * normal).normalized()
        v = normal.cross(u).normalized()
        return origin, u, v, normal

    @staticmethod
    def _convex_hull_2d(points):
        """Internal helper."""
        pts = sorted(set((round(float(x), 8), round(float(y), 8)) for x, y in points))
        if len(pts) <= 1:
            return pts

        def _cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for p in pts:
            while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return lower[:-1] + upper[:-1]

    def _project_to_plane_2d(self, points, origin, u, v):
        return [((p - origin).dot(u), (p - origin).dot(v)) for p in points]

    @staticmethod
    def _polygon_centroid_2d(points):
        if not points:
            return (0.0, 0.0)
        return (
            sum(float(p[0]) for p in points) / len(points),
            sum(float(p[1]) for p in points) / len(points),
        )

    def _convex_hull_violation(self, points_2d, hull):
        """




        """
        if len(hull) < 3:
            return 0.0
        max_violation = 0.0
        for p in points_2d:
            for i, a in enumerate(hull):
                b = hull[(i + 1) % len(hull)]
                edge = (b[0] - a[0], b[1] - a[1])
                rel = (p[0] - a[0], p[1] - a[1])
                edge_len = max(1e-8, math.sqrt(edge[0] * edge[0] + edge[1] * edge[1]))
                signed_dist = self._cross2(edge, rel) / edge_len
                max_violation = max(max_violation, -signed_dist)
        return float(max(0.0, max_violation))

    def _convex_hull_correction_2d(self, points_2d, hull):
        """Internal helper."""
        if len(hull) < 3 or not points_2d:
            return (0.0, 0.0)
        dx = 0.0
        dy = 0.0
        count = 0
        for p in points_2d:
            best = (0.0, 0.0)
            best_depth = 0.0
            for i, a in enumerate(hull):
                b = hull[(i + 1) % len(hull)]
                edge = (b[0] - a[0], b[1] - a[1])
                rel = (p[0] - a[0], p[1] - a[1])
                edge_len = max(1e-8, math.sqrt(edge[0] * edge[0] + edge[1] * edge[1]))
                signed_dist = self._cross2(edge, rel) / edge_len
                if signed_dist < -best_depth:
                    #
                    best_depth = -signed_dist
                    best = (-edge[1] / edge_len * best_depth, edge[0] / edge_len * best_depth)
            if best_depth > 0.0:
                dx += best[0]
                dy += best[1]
                count += 1
        if count <= 0:
            return (0.0, 0.0)
        return (dx / count, dy / count)

    def _apply_no_overhang_constraint(self, obj, plane_data, mode="full_only"):
        origin, u, v, normal = self._plane_basis(plane_data)
        plane_vertices = [mathutils.Vector(p) for p in plane_data.get("vertices", [])]
        if len(plane_vertices) < 3:
            return

        mode = str(mode).lower()
        plane_2d = self._project_to_plane_2d(plane_vertices, origin, u, v)
        hull = self._convex_hull_2d(plane_2d)
        contact_points = self._object_contact_points(obj, normal, contact_dir="down")
        if not contact_points or len(hull) < 3:
            return

        contact_2d = self._project_to_plane_2d(contact_points, origin, u, v)
        if mode in {"center", "center_only"}:
            points_2d = [self._polygon_centroid_2d(contact_2d)]
        else:
            points_2d = contact_2d

        shift_x, shift_y = self._convex_hull_correction_2d(points_2d, hull)
        if abs(shift_x) > 1e-8 or abs(shift_y) > 1e-8:
            obj.matrix_world.translation = obj.matrix_world.translation + (u * shift_x + v * shift_y)

    def _apply_distance_constraint(self, obj, other_name, target_distance):
        other = bpy.data.objects.get(other_name)
        if not other:
            return
        o_center = self._object_center_world(obj)
        t_center = self._object_center_world(other)
        vec = o_center - t_center
        if vec.length < 1e-6:
            vec = mathutils.Vector((1.0, 0.0, 0.0))
        new_center = t_center + vec.normalized() * float(target_distance)
        delta = new_center - o_center
        obj.matrix_world.translation = obj.matrix_world.translation + delta

    def _orientation_target_vector(self, obj, target):
        t = str(target).strip()
        center = self._object_center_world(obj)

        if t.lower() == "camera":
            cam = self._get_active_camera()
            return cam.matrix_world.translation - center

        plane_data = self._resolve_plane_data(t)
        if plane_data:
            return mathutils.Vector(plane_data["normal"])

        other = bpy.data.objects.get(t)
        if other:
            return self._object_center_world(other) - center

        return None

    def _apply_orientation_constraints(self, obj, face_to=None, back_to=None, rotate_deg=None):
        vec = None
        back = False
        if face_to:
            vec = self._orientation_target_vector(obj, face_to)
        elif back_to:
            vec = self._orientation_target_vector(obj, back_to)
            back = True

        if vec is not None and vec.length > 1e-6:
            yaw = math.atan2(vec.x, vec.y)
            if back:
                yaw += math.pi
            obj.rotation_mode = 'XYZ'
            obj.rotation_euler[2] = yaw
        elif rotate_deg is not None:
            obj.rotation_mode = 'XYZ'
            obj.rotation_euler[2] = math.radians(float(rotate_deg))

    def _sample_coordinates(self, coord, sigma=0.2, samples=16):
        if coord is None:
            return [None]
        n = max(1, min(128, int(samples)))
        out = [coord]
        for _ in range(max(0, n - 1)):
            x = self._clamp01(random.gauss(float(coord[0]), float(sigma)))
            y = self._clamp01(random.gauss(float(coord[1]), float(sigma)))
            out.append([x, y])
        return out

    @staticmethod
    def _replace_no_overhang_mode(constraints, mode):
        out = copy.deepcopy(constraints)
        if not isinstance(out, list):
            return out
        for item in out:
            if isinstance(item, dict):
                if ("type" in item) or ("name" in item):
                    ctype = str(item.get("type", item.get("name", ""))).strip().lower()
                    args = item.get("args", item.get("value", []))
                    if ctype.replace("_", "") == "nooverhang" and isinstance(args, list) and len(args) >= 3:
                        args[2] = mode
                elif len(item) == 1:
                    key = next(iter(item.keys()))
                    args = item[key]
                    if str(key).lower().replace("_", "") == "nooverhang" and isinstance(args, list) and len(args) >= 3:
                        args[2] = mode
            elif isinstance(item, list) and item:
                if str(item[0]).lower().replace("_", "") == "nooverhang" and len(item) >= 4:
                    item[3] = mode
        return out

    @staticmethod
    def _wrap_pi(rad):
        x = float(rad)
        while x > math.pi:
            x -= 2.0 * math.pi
        while x < -math.pi:
            x += 2.0 * math.pi
        return x

    def _apply_pose_params(self, obj, base_loc, base_rot, params):
        obj.matrix_world.translation = base_loc + mathutils.Vector((float(params[0]), float(params[1]), float(params[2])))
        obj.rotation_mode = 'XYZ'
        obj.rotation_euler[0] = float(base_rot[0])
        obj.rotation_euler[1] = float(base_rot[1])
        obj.rotation_euler[2] = float(base_rot[2] + params[3])

    def _no_overhang_violation(self, obj, plane_data, mode="full_only"):
        if not plane_data:
            return 0.0
        origin, u, v, normal = self._plane_basis(plane_data)
        plane_vertices = [mathutils.Vector(p) for p in plane_data.get("vertices", [])]
        if len(plane_vertices) < 3:
            return 0.0
        hull = self._convex_hull_2d(self._project_to_plane_2d(plane_vertices, origin, u, v))
        if len(hull) < 3:
            return 0.0

        contact_points = self._object_contact_points(obj, normal, contact_dir="down")
        if not contact_points:
            return 0.0
        contact_2d = self._project_to_plane_2d(contact_points, origin, u, v)
        mode = str(mode).lower()

        if mode in {"center", "center_only"}:
            center = self._polygon_centroid_2d(contact_2d)
            target_center = self._polygon_centroid_2d(hull)
            outside = self._convex_hull_violation([center], hull)
            align = math.sqrt((center[0] - target_center[0]) ** 2 + (center[1] - target_center[1]) ** 2)
            return float(outside + 0.05 * align)
        return self._convex_hull_violation(contact_2d, hull)

    def _constraint_error_paper(
        self,
        obj,
        parsed,
        eval_coord=None,
        close_anchor="center",
        yaw_target=None,
    ):
        """





        """
        lambda_c2p = 0.5
        lambda_touch = 100.0
        lambda_above = 100.0
        lambda_oh = 20.0
        lambda_align = 1.0
        lambda_dist = 0.3
        lambda_ft = 0.5

        loss = 0.0
        details = {}
        camera = self._get_active_camera()

        if eval_coord is not None:
            if close_anchor == "down":
                pt = self._object_bottom_center_world(obj)
            else:
                pt = self._object_center_world(obj)
            uv = self._project_to_image_coord(pt, camera=camera)
            dx = float(uv[0]) - float(eval_coord[0])
            dy = float(uv[1]) - float(eval_coord[1])
            c2p = math.sqrt(dx * dx + dy * dy)
            details["close_to_pix"] = c2p
            loss += lambda_c2p * (dx * dx + dy * dy)

        if parsed.get("contact"):
            plane = self._resolve_plane_data(parsed["contact"]["plane"])
            if plane is not None:
                normal = mathutils.Vector(plane["normal"]).normalized()
                plane_point = mathutils.Vector(plane["centroid"])
                target_proj = plane_point.dot(normal)
                contact_points = self._object_contact_points(obj, normal, contact_dir=parsed["contact"]["dir"])
                if contact_points:
                    cdir = parsed["contact"]["dir"]
                    if cdir == "up":
                        src = max(p.dot(normal) for p in contact_points)
                    elif cdir == "side":
                        src = sum(p.dot(normal) for p in contact_points) / len(contact_points)
                    else:
                        src = min(p.dot(normal) for p in contact_points)
                    gap = float(src - target_proj)
                    details["contact_gap"] = abs(gap)
                    if gap >= 0.0:
                        loss += lambda_touch * abs(gap)
                    else:
                        loss += lambda_above * abs(gap)

        if parsed.get("no_overhang"):
            plane = self._resolve_plane_data(parsed["no_overhang"]["plane"])
            if plane is not None:
                v = self._no_overhang_violation(obj, plane, mode=parsed["no_overhang"]["mode"])
                details["no_overhang"] = v
                loss += lambda_oh * v

        if parsed.get("distance"):
            other = bpy.data.objects.get(parsed["distance"]["other"])
            if other:
                d = (self._object_center_world(obj) - self._object_center_world(other)).length
                e = abs(float(d) - float(parsed["distance"]["value"]))
                details["distance"] = e
                loss += lambda_dist * (e * e)

        if parsed.get("face_to") or parsed.get("back_to"):
            target_name = parsed.get("face_to") or parsed.get("back_to")
            vec = self._orientation_target_vector(obj, target_name)
            if vec is not None and vec.length > 1e-6:
                t = vec.normalized()
                fwd = (obj.matrix_world.to_quaternion() @ mathutils.Vector((0.0, 1.0, 0.0))).normalized()
                if parsed.get("back_to"):
                    t = (-t).normalized()
                align = 1.0 - max(-1.0, min(1.0, float(fwd.dot(t))))
                details["orientation"] = align
                loss += lambda_ft * align
        elif yaw_target is not None:
            yaw = float(obj.rotation_euler[2])
            yaw_err = abs(self._wrap_pi(yaw - float(yaw_target)))
            details["rotate"] = yaw_err
            loss += lambda_align * yaw_err

        return float(loss), details

    def _adamw_optimize_pose(
        self,
        obj,
        parsed,
        eval_coord,
        close_anchor,
        base_loc,
        base_rot,
        yaw_target=None,
        iters=800,
        lr_start=0.1,
        lr_end=1e-4,
        optimize_yaw=True,
    ):
        """




        """
        params = [0.0, 0.0, 0.0, 0.0]  # dx,dy,dz,dyaw
        m = [0.0, 0.0, 0.0, 0.0]
        v = [0.0, 0.0, 0.0, 0.0]
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        weight_decay = 1e-2
        fd_eps = [1e-3, 1e-3, 1e-3, 1e-3]

        best_params = list(params)
        self._apply_pose_params(obj, base_loc, base_rot, params)
        best_loss, _ = self._constraint_error_paper(
            obj,
            parsed,
            eval_coord=eval_coord,
            close_anchor=close_anchor,
            yaw_target=yaw_target,
        )
        stale = 0

        total_iters = max(1, int(iters))
        for t in range(1, total_iters + 1):
            self._apply_pose_params(obj, base_loc, base_rot, params)
            cur_loss, _ = self._constraint_error_paper(
                obj,
                parsed,
                eval_coord=eval_coord,
                close_anchor=close_anchor,
                yaw_target=yaw_target,
            )

            grads = [0.0, 0.0, 0.0, 0.0]
            opt_dims = 4 if optimize_yaw else 3
            for k in range(opt_dims):
                p2 = list(params)
                p2[k] += fd_eps[k]
                self._apply_pose_params(obj, base_loc, base_rot, p2)
                l2, _ = self._constraint_error_paper(
                    obj,
                    parsed,
                    eval_coord=eval_coord,
                    close_anchor=close_anchor,
                    yaw_target=yaw_target,
                )
                grads[k] = (float(l2) - float(cur_loss)) / float(fd_eps[k])

            alpha = float(lr_start) + (float(lr_end) - float(lr_start)) * (float(t - 1) / max(1.0, float(total_iters - 1)))
            for k in range(opt_dims):
                g = float(grads[k])
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / (1.0 - beta1 ** t)
                v_hat = v[k] / (1.0 - beta2 ** t)
                params[k] -= alpha * (m_hat / (math.sqrt(v_hat) + eps) + weight_decay * params[k])

            params[0] = max(-3.0, min(3.0, params[0]))
            params[1] = max(-3.0, min(3.0, params[1]))
            params[2] = max(-3.0, min(3.0, params[2]))
            params[3] = self._wrap_pi(params[3]) if optimize_yaw else 0.0

            self._apply_pose_params(obj, base_loc, base_rot, params)
            new_loss, _ = self._constraint_error_paper(
                obj,
                parsed,
                eval_coord=eval_coord,
                close_anchor=close_anchor,
                yaw_target=yaw_target,
            )
            if new_loss + 1e-8 < best_loss:
                best_loss = float(new_loss)
                best_params = list(params)
                stale = 0
            else:
                stale += 1
            if stale >= 120:
                break

        self._apply_pose_params(obj, base_loc, base_rot, best_params)
        return best_params, float(best_loss), int(total_iters)

    def solve_constraints(
        self,
        constraints,
        coordinate=None,
        sigma_pix=0.2,
        samples=16,
        tau=0.1,
        ensure_collision_free=True,
        collision_margin=0.0,
        max_distance=1000.0,
        _no_overhang_retry=False,
    ):
        """







        """
        parsed = self._parse_constraints(constraints)
        no_overhang = parsed.get("no_overhang")
        if (
            not _no_overhang_retry
            and no_overhang
            and str(no_overhang.get("mode", "")).lower() in {"center", "center_only"}
        ):
            full_constraints = self._replace_no_overhang_mode(constraints, "full_only")
            full_result = self.solve_constraints(
                full_constraints,
                coordinate=coordinate,
                sigma_pix=sigma_pix,
                samples=samples,
                tau=tau,
                ensure_collision_free=ensure_collision_free,
                collision_margin=collision_margin,
                max_distance=max_distance,
                _no_overhang_retry=True,
            )
            if full_result.get("success"):
                full_result["no_overhang_mode"] = "full_only"
                full_result["no_overhang_full_first"] = True
                return full_result
            center_result = self.solve_constraints(
                constraints,
                coordinate=coordinate,
                sigma_pix=sigma_pix,
                samples=samples,
                tau=tau,
                ensure_collision_free=ensure_collision_free,
                collision_margin=collision_margin,
                max_distance=max_distance,
                _no_overhang_retry=True,
            )
            center_result["no_overhang_mode"] = str(no_overhang.get("mode", "")).lower()
            center_result["no_overhang_full_first"] = False
            center_result["no_overhang_full_attempt"] = {
                "success": bool(full_result.get("success")),
                "message": full_result.get("message"),
                "best_error": full_result.get("best_error"),
            }
            return center_result

        obj_name = parsed.get("object_name")
        if not obj_name:
            return {"success": False, "message": "Missing ObjectName constraint"}

        obj = bpy.data.objects.get(obj_name)
        if not obj:
            return {"success": False, "message": f"Object not found: {obj_name}"}

        close = parsed.get("close_to_pix")
        target_coord = None
        anchor = "center"
        if coordinate is not None and isinstance(coordinate, (list, tuple)) and len(coordinate) >= 2:
            target_coord = [self._clamp01(coordinate[0]), self._clamp01(coordinate[1])]
            if close:
                anchor = close.get("anchor", "center")
        elif close:
            target_coord = close.get("coord")
            anchor = close.get("anchor", "center")

        original_matrix = obj.matrix_world.copy()
        original_rotation = obj.rotation_euler.copy()

        #
        candidate_coords = self._sample_coordinates(target_coord, sigma=sigma_pix, samples=samples)
        candidate_solutions = []

        for cand_coord in candidate_coords:
            obj.matrix_world = original_matrix.copy()
            obj.rotation_mode = 'XYZ'
            obj.rotation_euler = original_rotation.copy()

            if cand_coord is not None:
                probe = self.ray_probe(cand_coord[0], cand_coord[1], max_distance=max_distance)
                if probe.get("hit"):
                    self._move_object_anchor_to(obj, probe["location"], anchor=anchor)

            contact_plane = None
            if parsed.get("contact"):
                plane_name = parsed["contact"]["plane"]
                contact_plane = self._resolve_plane_data(plane_name)
                if contact_plane is not None:
                    self._apply_contact_constraint(obj, contact_plane, contact_dir=parsed["contact"]["dir"])

            if parsed.get("no_overhang"):
                plane_name = parsed["no_overhang"]["plane"]
                plane_data = self._resolve_plane_data(plane_name)
                if plane_data is not None:
                    self._apply_no_overhang_constraint(obj, plane_data, mode=parsed["no_overhang"]["mode"])

            if parsed.get("distance"):
                self._apply_distance_constraint(obj, parsed["distance"]["other"], parsed["distance"]["value"])

            self._apply_orientation_constraints(
                obj,
                face_to=parsed.get("face_to"),
                back_to=parsed.get("back_to"),
                rotate_deg=parsed.get("rotate"),
            )

            base_loc = obj.matrix_world.translation.copy()
            base_rot = obj.rotation_euler.copy()
            yaw_target = None
            rotate_fixed = (
                (parsed.get("rotate") is not None)
                and (not parsed.get("face_to"))
                and (not parsed.get("back_to"))
            )
            if rotate_fixed:
                yaw_target = float(base_rot[2])

            self._adamw_optimize_pose(
                obj=obj,
                parsed=parsed,
                eval_coord=(cand_coord if cand_coord is not None else target_coord),
                close_anchor=anchor,
                base_loc=base_loc,
                base_rot=base_rot,
                yaw_target=yaw_target,
                iters=800,
                lr_start=0.1,
                lr_end=1e-4,
                optimize_yaw=not rotate_fixed,
            )

            eval_error, eval_details = self._constraint_error_paper(
                obj,
                parsed,
                eval_coord=target_coord,
                close_anchor=anchor,
                yaw_target=yaw_target,
            )
            candidate_solutions.append(
                {
                    "matrix_world": obj.matrix_world.copy(),
                    "error": float(eval_error),
                    "coord": cand_coord,
                    "loss_details": eval_details,
                }
            )

        pre_filtered = [c for c in candidate_solutions if float(c["error"]) <= float(tau)]
        if not pre_filtered:
            obj.matrix_world = original_matrix.copy()
            return {
                "success": False,
                "message": "No candidate passed error threshold",
                "tau": float(tau),
                "candidate_count": len(candidate_solutions),
                "best_error": min((float(c["error"]) for c in candidate_solutions), default=None),
            }

        pre_filtered.sort(key=lambda c: float(c["error"]))
        selected = None
        collision_report = None
        collision_ignore_names = []
        for key in ("contact", "no_overhang"):
            spec = parsed.get(key)
            if not spec:
                continue
            plane_name = str(spec.get("plane", ""))
            if plane_name.endswith("_up"):
                base_name = plane_name.rsplit("_", 1)[0]
                if base_name:
                    collision_ignore_names.append(base_name)
        for cand in pre_filtered:
            obj.matrix_world = cand["matrix_world"].copy()
            if ensure_collision_free:
                col = self.detect_collision(
                    object_name=obj.name,
                    ignore_object_names=collision_ignore_names,
                    ignore_structural=True,
                    margin=collision_margin,
                    intersection_threshold=0.01,
                )
                if col.get("collided"):
                    collision_report = col
                    continue
                collision_report = col
            selected = cand
            break

        if selected is None:
            obj.matrix_world = original_matrix.copy()
            return {
                "success": False,
                "message": "No collision-free candidate found after sorting by error",
                "candidate_count": len(pre_filtered),
                "best_error": float(pre_filtered[0]["error"]) if pre_filtered else None,
                "collision_last": collision_report,
            }

        obj.matrix_world = selected["matrix_world"].copy()

        validations = {}
        post_collision = self.detect_collision(
            object_name=obj.name,
            ignore_object_names=collision_ignore_names,
            ignore_structural=True,
            margin=collision_margin,
            intersection_threshold=0.01,
        )
        validations["collision_free"] = not bool(post_collision.get("collided"))

        post_floating = self.detect_floating(
            compare_to_baseline=True,
            auto_init_baseline=False,
            ignore_ground_objects=True,
        )
        newly_floating = post_floating.get("newly_floating_objects", [])
        if not isinstance(newly_floating, list):
            newly_floating = []
        #
        validations["no_new_floating"] = len(newly_floating) == 0
        validations["moved_object_not_newly_floating"] = obj.name not in newly_floating
        validations["floating_free"] = validations["no_new_floating"]
        validations["object_not_floating"] = validations["moved_object_not_newly_floating"]

        contact_gap = None
        if parsed.get("contact"):
            plane_data = self._resolve_plane_data(parsed["contact"]["plane"])
            if plane_data is not None:
                normal = mathutils.Vector(plane_data["normal"]).normalized()
                plane_point = mathutils.Vector(plane_data["centroid"])
                target_proj = plane_point.dot(normal)
                contact_points = self._object_contact_points(obj, normal, contact_dir=parsed["contact"]["dir"])
                if contact_points:
                    contact_dir = parsed["contact"]["dir"]
                    if contact_dir == "up":
                        src = max(p.dot(normal) for p in contact_points)
                    elif contact_dir == "side":
                        src = sum(p.dot(normal) for p in contact_points) / len(contact_points)
                    else:
                        src = min(p.dot(normal) for p in contact_points)
                    contact_gap = abs(src - target_proj)
                    validations["contact_satisfied"] = contact_gap <= 0.02
            else:
                validations["contact_satisfied"] = False

        if not all(bool(v) for v in validations.values()):
            obj.matrix_world = original_matrix.copy()
            return {
                "success": False,
                "message": "Post validation failed",
                "best_error": float(selected["error"]),
                "validations": validations,
                "contact_gap": contact_gap,
                "post_collision": post_collision,
                "post_floating": post_floating,
            }

        final_loc = obj.matrix_world.translation
        final_rot = obj.rotation_euler
        return {
            "success": True,
            "object_name": obj.name,
            "best_error": float(selected["error"]),
            "used_coordinate": selected["coord"],
            "loss_details": selected["loss_details"],
            "validations": validations,
            "contact_gap": contact_gap,
            "post_collision": post_collision,
            "post_floating": post_floating,
            "location": [float(final_loc.x), float(final_loc.y), float(final_loc.z)],
            "rotation_euler": [float(final_rot.x), float(final_rot.y), float(final_rot.z)],
            "optimizer": {
                "name": "adamw_fd",
                "iters": 800,
                "lr_start": 0.1,
                "lr_end": 1e-4,
                "rotation_policy": "yaw_only_pitch_roll_fixed",
            },
        }

    # endregion


# Blender UI Panel
class BLENDERMCP_PT_Panel(bpy.types.Panel):
    bl_label = "Blender MCP"
    bl_idname = "BLENDERMCP_PT_Panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BlenderMCP'

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        layout.prop(scene, "blendermcp_port")
        
        if not scene.blendermcp_server_running:
            layout.operator("blendermcp.start_server", text="Connect to MCP server")
        else:
            layout.operator("blendermcp.stop_server", text="Disconnect from MCP server")
            layout.label(text=f"Running on port {scene.blendermcp_port}")

# Operator to start the server
class BLENDERMCP_OT_StartServer(bpy.types.Operator):
    bl_idname = "blendermcp.start_server"
    bl_label = "Connect to Claude"
    bl_description = "Start the BlenderMCP server to connect with Claude"

    def execute(self, context):
        scene = context.scene

        # Create a new server instance
        if not hasattr(bpy.types, "blendermcp_server") or not bpy.types.blendermcp_server:
            bpy.types.blendermcp_server = BlenderMCPServer(port=scene.blendermcp_port)

        # Start the server
        bpy.types.blendermcp_server.start()
        scene.blendermcp_server_running = True

        return {'FINISHED'}

# Operator to stop the server
class BLENDERMCP_OT_StopServer(bpy.types.Operator):
    bl_idname = "blendermcp.stop_server"
    bl_label = "Stop the connection to Claude"
    bl_description = "Stop the connection to Claude"

    def execute(self, context):
        scene = context.scene

        # Stop the server if it exists
        if hasattr(bpy.types, "blendermcp_server") and bpy.types.blendermcp_server:
            bpy.types.blendermcp_server.stop()
            del bpy.types.blendermcp_server

        scene.blendermcp_server_running = False

        return {'FINISHED'}

# Registration functions
def register():
    bpy.types.Scene.blendermcp_port = IntProperty(
        name="Port",
        description="Port for the BlenderMCP server",
        default=9876,
        min=1024,
        max=65535
    )

    bpy.types.Scene.blendermcp_server_running = bpy.props.BoolProperty(
        name="Server Running",
        default=False
    )

    bpy.utils.register_class(BLENDERMCP_PT_Panel)
    bpy.utils.register_class(BLENDERMCP_OT_StartServer)
    bpy.utils.register_class(BLENDERMCP_OT_StopServer)

    print("BlenderMCP addon registered")

def unregister():
    # Stop the server if it's running
    if hasattr(bpy.types, "blendermcp_server") and bpy.types.blendermcp_server:
        bpy.types.blendermcp_server.stop()
        del bpy.types.blendermcp_server

    bpy.utils.unregister_class(BLENDERMCP_PT_Panel)
    bpy.utils.unregister_class(BLENDERMCP_OT_StartServer)
    bpy.utils.unregister_class(BLENDERMCP_OT_StopServer)

    del bpy.types.Scene.blendermcp_port
    del bpy.types.Scene.blendermcp_server_running

    print("BlenderMCP addon unregistered")

if __name__ == "__main__":
    register()


