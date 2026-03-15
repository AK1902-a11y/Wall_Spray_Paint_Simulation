#!/usr/bin/env python3
"""3D animation of the paint spray simulation using Blender Workbench.

Renders a frame sequence showing the wall mesh from a perspective angle,
a nozzle object sweeping across the wall, and the paint texture updating
each frame as coverage accumulates.

Output: output/renders/anim_frames/frame_NNNN.png
Stitch to video with:
    ffmpeg -framerate 8 -i anim_frames/frame_%04d.png \
        -c:v libx264 -pix_fmt yuv420p animation_3d.mp4

Run with:
    blender --background --python blender_animate.py
"""

import glob
import math
import os

import bpy
import mathutils

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RENDER_DIR = os.path.join(OUTPUT_DIR, "renders")
FRAMES_DIR = os.path.join(RENDER_DIR, "anim_frames")

TEXTURE_FILES = sorted(glob.glob(os.path.join(OUTPUT_DIR, "texture_*.png")))
USD_FILE = os.path.join(OUTPUT_DIR, "stage_000.usd")

WALL_WIDTH = 4.0
WALL_HEIGHT = 3.0
NUM_COLS = 10
NUM_ROWS = 6
NOZZLE_Y = 2.0
NOZZLE_MARGIN = 0.3

# USD imports at 1/100 scale (USD metres → Blender units).
S = 0.01


def _nozzle_positions():
    import numpy as np

    x_start = -WALL_WIDTH / 2.0 + NOZZLE_MARGIN
    x_end = WALL_WIDTH / 2.0 - NOZZLE_MARGIN
    z_start = NOZZLE_MARGIN
    z_end = WALL_HEIGHT - NOZZLE_MARGIN

    positions = []
    for row, z in enumerate(np.linspace(z_start, z_end, NUM_ROWS)):
        xs = np.linspace(x_start, x_end, NUM_COLS)
        if row % 2 == 1:
            xs = xs[::-1]
        for x in xs:
            positions.append((float(x) * S, NOZZLE_Y * S, float(z) * S))
    return positions


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for m in bpy.data.materials:
        bpy.data.materials.remove(m)
    for i in bpy.data.images:
        bpy.data.images.remove(i)
    for c in bpy.data.collections:
        if c.name != "Scene Collection":
            bpy.data.collections.remove(c)


def import_wall():
    bpy.ops.wm.usd_import(filepath=USD_FILE)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.name = "Wall"
            if obj.data.uv_layers.get("st"):
                obj.data.uv_layers.active = obj.data.uv_layers["st"]
            return obj
    raise RuntimeError("Wall mesh not found after USD import")


def create_paint_material(wall_obj):
    mat = bpy.data.materials.new("PaintMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0

    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-200, 0)
    tex.name = "PaintTexNode"

    uv = nodes.new("ShaderNodeUVMap")
    uv.location = (-500, 0)
    uv.uv_map = "st"

    img = bpy.data.images.load(TEXTURE_FILES[0])
    img.name = "PaintTexture"
    tex.image = img

    links.new(uv.outputs["UV"], tex.inputs["Vector"])
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if wall_obj.data.materials:
        wall_obj.data.materials[0] = mat
    else:
        wall_obj.data.materials.append(mat)

    return mat


def create_nozzle(wall_obj):
    nozzle_r = WALL_WIDTH * S * 0.035

    bpy.ops.mesh.primitive_uv_sphere_add(radius=nozzle_r, location=(0, 0, 0))
    body = bpy.context.active_object
    body.name = "Nozzle"

    mat = bpy.data.materials.new("NozzleMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    emit = nodes.new("ShaderNodeEmission")
    emit.location = (0, 0)
    emit.inputs["Color"].default_value = (1.0, 0.45, 0.05, 1.0)
    emit.inputs["Strength"].default_value = 8.0
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    body.data.materials.append(mat)

    fan_len = NOZZLE_Y * S * 0.90
    fan_r = fan_len * math.tan(math.radians(17.5))
    bpy.ops.mesh.primitive_cone_add(
        vertices=24, radius1=fan_r, radius2=0.0,
        depth=fan_len, location=(0, 0, 0),
    )
    cone = bpy.context.active_object
    cone.name = "SprayCone"
    cone.rotation_euler = (math.pi / 2, 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    cone.location.y = -fan_len / 2

    mat_c = bpy.data.materials.new("SprayConeMat")
    mat_c.use_nodes = True
    mat_c.blend_method = "BLEND"
    bsdf_c = mat_c.node_tree.nodes["Principled BSDF"]
    bsdf_c.inputs["Base Color"].default_value = (0.3, 0.6, 1.0, 1.0)
    bsdf_c.inputs["Alpha"].default_value = 0.18
    cone.data.materials.append(mat_c)
    cone.parent = body

    return body


def setup_camera(wall_obj):
    bbox = [wall_obj.matrix_world @ mathutils.Vector(c)
            for c in wall_obj.bound_box]
    min_x = min(c.x for c in bbox)
    max_x = max(c.x for c in bbox)
    min_y = min(c.y for c in bbox)
    min_z = min(c.z for c in bbox)
    max_z = max(c.z for c in bbox)

    cx = (min_x + max_x) / 2
    cz = (min_z + max_z) / 2
    span = max(max_x - min_x, max_z - min_z)

    cam_x = cx + span * 0.6
    cam_y = min_y - span * 2.0
    cam_z = cz + span * 0.4

    bpy.ops.object.camera_add(location=(cam_x, cam_y, cam_z))
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    cam.data.lens = 35
    cam.data.clip_start = span * 0.01
    cam.data.clip_end = span * 200

    target = mathutils.Vector((cx, min_y + span * 0.05, cz))
    direction = (
        target - mathutils.Vector((cam_x, cam_y, cam_z))
    ).normalized()
    cam.rotation_euler = direction.to_track_quat("-Z", "Z").to_euler()
    bpy.context.scene.camera = cam

    return cam, span


def setup_lighting(span):
    bpy.ops.object.light_add(
        type="AREA", location=(-span * 2, -span * 2, span * 3)
    )
    key = bpy.context.active_object
    key.data.energy = span * 8000
    key.data.size = span * 3
    key.rotation_euler = (math.radians(45), 0, math.radians(-30))

    bpy.ops.object.light_add(
        type="AREA", location=(span * 3, -span * 1.5, span * 1)
    )
    fill = bpy.context.active_object
    fill.data.energy = span * 3000
    fill.data.size = span * 4

    bpy.ops.object.light_add(
        type="AREA", location=(0, span * 0.5, span * 4)
    )
    rim = bpy.context.active_object
    rim.data.energy = span * 2000
    rim.data.size = span * 2

    world = bpy.data.worlds["World"]
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.04, 0.06, 0.10, 1.0)
    bg.inputs["Strength"].default_value = 1.0


def configure_render():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"

    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "TEXTURE"
    shading.show_shadows = True
    shading.show_object_outline = False
    shading.background_type = "THEME"

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    print("[anim] Workbench renderer configured")


def main():
    if not TEXTURE_FILES:
        print("[anim] ERROR: No texture files found. Run main.py first.")
        return

    num_frames = len(TEXTURE_FILES)
    positions = _nozzle_positions()

    print(f"[anim] Setting up 3D animation — {num_frames} frames")
    os.makedirs(RENDER_DIR, exist_ok=True)

    clear_scene()
    wall_obj = import_wall()
    print(f"[anim] Wall imported: {wall_obj.name}")

    create_paint_material(wall_obj)
    nozzle_obj = create_nozzle(wall_obj)
    _, span = setup_camera(wall_obj)
    setup_lighting(span)
    configure_render()
    os.makedirs(FRAMES_DIR, exist_ok=True)

    img = bpy.data.images["PaintTexture"]

    print(f"[anim] Rendering {num_frames} frames ...")
    for frame_idx in range(1, num_frames + 1):
        tex_path = TEXTURE_FILES[frame_idx - 1]
        img.filepath = tex_path
        img.reload()

        pos_idx = min(frame_idx - 1, len(positions) - 1)
        x, y, z = positions[pos_idx]
        nozzle_obj.location = (x, -y, z)

        out_path = os.path.join(FRAMES_DIR, f"frame_{frame_idx:04d}.png")
        bpy.context.scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)

        pct = (frame_idx / num_frames) * 100
        print(
            f"[anim] Frame {frame_idx:>3}/{num_frames}"
            f"  ({pct:.0f}%)  tex={os.path.basename(tex_path)}"
        )

    print("[anim] All frames rendered.")


main()
