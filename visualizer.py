#!/usr/bin/env python3
"""USD texture binding and per-step file export.

Applies the paint coverage texture to the wall mesh via a UsdPreviewSurface
material chain and exports a versioned USD file at each simulation step.
"""

import os
import shutil

from pxr import Sdf, Usd, UsdGeom, UsdShade

OUTPUT_DIR = "output"


def apply_texture_and_save(
    stage: Usd.Stage, texture_path: str, step: int
) -> str:
    wall_prim = stage.GetPrimAtPath("/World/Wall")
    if not wall_prim.IsValid():
        raise RuntimeError("Wall prim not found at /World/Wall")

    mat_path = "/World/WallMaterial"
    existing = stage.GetPrimAtPath(mat_path)
    if existing.IsValid():
        stage.RemovePrim(mat_path)

    material = UsdShade.Material.Define(stage, mat_path)

    shader = UsdShade.Shader.Define(stage, mat_path + "/PBRShader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    tex_shader = UsdShade.Shader.Define(stage, mat_path + "/DiffuseTexture")
    tex_shader.CreateIdAttr("UsdUVTexture")
    tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        "./" + os.path.basename(texture_path)
    )
    tex_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")

    rgb_out = tex_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput(
        "diffuseColor", Sdf.ValueTypeNames.Color3f
    ).ConnectToSource(rgb_out)

    st_reader = UsdShade.Shader.Define(stage, mat_path + "/TexCoordReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex_shader.CreateInput(
        "st", Sdf.ValueTypeNames.Float2
    ).ConnectToSource(st_out)

    surf_out = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surf_out)

    UsdShade.MaterialBindingAPI.Apply(wall_prim)
    UsdShade.MaterialBindingAPI(wall_prim).Bind(material)

    out_path = os.path.join(OUTPUT_DIR, f"stage_{step:03d}.usd")
    stage.GetRootLayer().Export(out_path)
    print(f"[viz]  Saved → {out_path}  (texture: {os.path.basename(texture_path)})")
    return out_path


def copy_texture_for_step(src_texture: str, step: int) -> str:
    dst = os.path.join(OUTPUT_DIR, f"texture_{step:03d}.png")
    shutil.copy2(src_texture, dst)
    return dst


def verify():
    from paint import PaintBuffer
    from spray import emit
    from spray import init as spray_init
    from wall import create_wall

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    spray_init()

    stage = create_wall()
    buf = PaintBuffer()
    tex_path = os.path.join(OUTPUT_DIR, "texture_current.png")

    for step in range(5):
        uvs = emit(step=step)
        buf.accumulate(uvs)
        buf.save_texture(tex_path)

        step_tex = copy_texture_for_step(tex_path, step)
        apply_texture_and_save(stage, step_tex, step)
        print(f"         coverage: {buf.coverage_percent():.1f}%")

    final = os.path.join(OUTPUT_DIR, "stage_004.usd")
    check = Usd.Stage.Open(final)
    wall = check.GetPrimAtPath("/World/Wall")
    mat = check.GetPrimAtPath("/World/WallMaterial")
    print(
        f"\n[viz]  Reload check — Wall valid: {wall.IsValid()} | "
        f"Material valid: {mat.IsValid()}"
    )
    print("[viz]  All USD files ready for Blender/usdview import.")


if __name__ == "__main__":
    verify()
