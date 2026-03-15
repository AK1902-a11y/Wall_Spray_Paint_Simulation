#!/usr/bin/env python3
"""Wall surface model for the paint spray simulation.

Creates a 4m × 3m × 0.2m cuboid mesh in OpenUSD with UV texture
coordinates mapped to the front face. Saves the initial scene as
stage_000.usd.
"""

import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

WALL_WIDTH = 4.0
WALL_HEIGHT = 3.0
WALL_DEPTH = 0.2

OUTPUT_DIR = "output"
INITIAL_USD = os.path.join(OUTPUT_DIR, "stage_000.usd")


def _build_geometry():
   
    hw = WALL_WIDTH / 2.0

    vertices = [
        Gf.Vec3f(-hw, 0.0, 0.0),                  # v0 front-bottom-left
        Gf.Vec3f(hw, 0.0, 0.0),                    # v1 front-bottom-right
        Gf.Vec3f(hw, 0.0, WALL_HEIGHT),            # v2 front-top-right
        Gf.Vec3f(-hw, 0.0, WALL_HEIGHT),           # v3 front-top-left
        Gf.Vec3f(-hw, WALL_DEPTH, 0.0),            # v4 back-bottom-left
        Gf.Vec3f(hw, WALL_DEPTH, 0.0),             # v5 back-bottom-right
        Gf.Vec3f(hw, WALL_DEPTH, WALL_HEIGHT),     # v6 back-top-right
        Gf.Vec3f(-hw, WALL_DEPTH, WALL_HEIGHT),    # v7 back-top-left
    ]

    # 12 triangles (2 per face × 6 faces), CCW winding from outside.
    indices = [
        0, 1, 2,  0, 2, 3,   # front (Y=0) — painted face
        5, 4, 7,  5, 7, 6,   # back
        4, 0, 3,  4, 3, 7,   # left
        1, 5, 6,  1, 6, 2,   # right
        4, 5, 1,  4, 1, 0,   # bottom
        3, 2, 6,  3, 6, 7,   # top
    ]

    tile = [
        Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0),
        Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0),
    ]
    front_uvs = [
        Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0),
        Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0),
    ]
    uvs = front_uvs + tile * 5

    return vertices, indices, uvs


def create_wall(stage_path=INITIAL_USD):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    stage = Usd.Stage.CreateNew(stage_path)
    stage.SetMetadata("upAxis", "Z")

    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Wall")

    vertices, indices, uvs = _build_geometry()

    mesh.GetPointsAttr().Set(Vt.Vec3fArray(vertices))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * 12))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))

    primvars_api = UsdGeom.PrimvarsAPI(mesh)
    st = primvars_api.CreatePrimvar(
        "st",
        Sdf.ValueTypeNames.TexCoord2fArray,
        UsdGeom.Tokens.faceVarying,
    )
    st.Set(Vt.Vec2fArray(uvs))

    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetDisplayColorAttr().Set(
        Vt.Vec3fArray([Gf.Vec3f(0.94, 0.94, 0.94)])
    )

    stage.GetRootLayer().Save()
    print(f"[wall] Saved initial USD stage → {stage_path}")
    return stage


def verify(save_path=None):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    hw = WALL_WIDTH / 2.0
    verts = np.array([
        [-hw, 0.0, 0.0],
        [hw, 0.0, 0.0],
        [hw, 0.0, WALL_HEIGHT],
        [-hw, 0.0, WALL_HEIGHT],
        [-hw, WALL_DEPTH, 0.0],
        [hw, WALL_DEPTH, 0.0],
        [hw, WALL_DEPTH, WALL_HEIGHT],
        [-hw, WALL_DEPTH, WALL_HEIGHT],
    ])

    face_quads = {
        "Front (painted)": ([0, 1, 2, 3], "white",       "blue", 2.0, 0.7),
        "Back":            ([5, 4, 7, 6], "lightgray",   "gray", 0.8, 0.35),
        "Left":            ([4, 0, 3, 7], "lightblue",   "gray", 0.8, 0.35),
        "Right":           ([1, 5, 6, 2], "lightblue",   "gray", 0.8, 0.35),
        "Bottom":          ([4, 5, 1, 0], "lightyellow", "gray", 0.8, 0.35),
        "Top":             ([3, 2, 6, 7], "lightyellow", "gray", 0.8, 0.35),
    }

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    for label, (quad, fcolor, ecolor, lw, alpha) in face_quads.items():
        poly = Poly3DCollection(
            [[verts[i] for i in quad]],
            alpha=alpha, facecolor=fcolor, edgecolor=ecolor, linewidth=lw,
        )
        ax.add_collection3d(poly)

    for i, v in enumerate(verts):
        ax.text(v[0], v[1], v[2], f" v{i}", fontsize=7, color="red")

    uv_labels = {0: "(0,0)", 1: "(1,0)", 2: "(1,1)", 3: "(0,1)"}
    for vi, uv_label in uv_labels.items():
        v = verts[vi]
        ax.text(v[0], v[1] - 0.05, v[2], uv_label, fontsize=7, color="blue")

    ax.set_xlabel("X  (width)")
    ax.set_ylabel("Y  (depth)")
    ax.set_zlabel("Z  (height)")
    ax.set_title(
        f"Wall Mesh — {WALL_WIDTH}m wide × {WALL_HEIGHT}m tall × {WALL_DEPTH}m deep\n"
        "Blue face = front (painted surface) | red = vertex IDs | blue = UV coords"
    )
    ax.set_xlim([-hw - 0.5, hw + 0.5])
    ax.set_ylim([-0.3, WALL_DEPTH + 0.5])
    ax.set_zlim([0, WALL_HEIGHT + 0.3])
    ax.view_init(elev=20, azim=-60)

    plt.tight_layout()

    out = save_path or os.path.join(OUTPUT_DIR, "wall_verify.png")
    os.makedirs(
        os.path.dirname(out) if os.path.dirname(out) else ".", exist_ok=True
    )
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[wall] Verification plot saved → {out}")

    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    create_wall()
    verify()
