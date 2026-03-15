#!/usr/bin/env python3
"""Spray simulation kernel for the paint spray simulation.

Uses an NVIDIA Warp GPU kernel to emit rays in a triangular fan pattern
from a nozzle position and returns UV coordinates of wall hit points.
"""

import numpy as np
import warp as wp

from wall import WALL_HEIGHT, WALL_WIDTH

NUM_RAYS = 2048
FAN_WIDTH_DEG = 30.0
SPRAY_RANGE = 10.0
NOZZLE_POS = (0.0, 2.0, 1.5)


@wp.kernel
def spray_kernel(
    nozzle: wp.vec3,
    fan_half: float,
    spray_range: float,
    wall_width: float,
    wall_height: float,
    seed: int,
    hit_uvs: wp.array(dtype=wp.vec2),
    hit_mask: wp.array(dtype=wp.int32),
):
    ray_id = wp.tid()

    rng = wp.rand_init(seed, ray_id)
    angle = (wp.randf(rng) * 2.0 - 1.0) * fan_half
    tilt = (wp.randf(rng) * 2.0 - 1.0) * fan_half * 0.3

    dir_x = wp.sin(angle)
    dir_y = -wp.cos(angle) * wp.cos(tilt)
    dir_z = wp.sin(tilt)
    ray_dir = wp.normalize(wp.vec3(dir_x, dir_y, dir_z))

    hit_uvs[ray_id] = wp.vec2(0.0, 0.0)
    hit_mask[ray_id] = wp.int32(0)

    if ray_dir[1] >= 0.0:
        return

    # Ray-plane intersection: nozzle.y + t*ray_dir.y = 0  →  t = -nozzle.y / ray_dir.y
    t = -nozzle[1] / ray_dir[1]
    if t > spray_range:
        return

    hit_x = nozzle[0] + t * ray_dir[0]
    hit_z = nozzle[2] + t * ray_dir[2]

    u = (hit_x + wall_width * 0.5) / wall_width
    v = hit_z / wall_height

    if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
        return

    hit_uvs[ray_id] = wp.vec2(u, v)
    hit_mask[ray_id] = wp.int32(1)


def init():
    wp.init()


def emit(
    nozzle_pos=NOZZLE_POS,
    num_rays=NUM_RAYS,
    fan_width_deg=FAN_WIDTH_DEG,
    spray_range=SPRAY_RANGE,
    step=0,
):
    fan_half_rad = float(np.deg2rad(fan_width_deg / 2.0))
    nozzle_wp = wp.vec3(
        float(nozzle_pos[0]),
        float(nozzle_pos[1]),
        float(nozzle_pos[2]),
    )

    hit_uvs_gpu = wp.zeros(num_rays, dtype=wp.vec2, device="cuda:0")
    hit_mask_gpu = wp.zeros(num_rays, dtype=wp.int32, device="cuda:0")

    wp.launch(
        kernel=spray_kernel,
        dim=num_rays,
        inputs=[
            nozzle_wp,
            fan_half_rad,
            float(spray_range),
            float(WALL_WIDTH),
            float(WALL_HEIGHT),
            int(step * 1000),
        ],
        outputs=[hit_uvs_gpu, hit_mask_gpu],
        device="cuda:0",
    )

    hit_uvs_np = hit_uvs_gpu.numpy()
    hit_mask_np = hit_mask_gpu.numpy()
    return hit_uvs_np[hit_mask_np.astype(bool)]


def verify(nozzle_pos=NOZZLE_POS):
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    init()
    uvs = emit(nozzle_pos=nozzle_pos, step=0)

    hit_rate = len(uvs) / NUM_RAYS * 100
    print(f"[spray] {len(uvs)} / {NUM_RAYS} rays hit the wall  ({hit_rate:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.set_facecolor("#f0f0f0")
    ax.scatter(uvs[:, 0], uvs[:, 1], s=1.5, alpha=0.4, color="deepskyblue")
    ax.add_patch(
        patches.Rectangle(
            (0, 0), 1, 1,
            linewidth=2, edgecolor="blue", facecolor="none",
            label="Wall UV space",
        )
    )
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("U  (← left wall … right wall →)")
    ax.set_ylabel("V  (← bottom … top →)")
    ax.set_title(
        f"Spray hit distribution in UV space\n"
        f"{len(uvs)} hits | fan width {FAN_WIDTH_DEG}°"
    )
    ax.set_aspect("equal")
    ax.legend(fontsize=8)

    ax3 = fig.add_subplot(122, projection="3d")
    nx, ny, nz = nozzle_pos
    hit_x = uvs[:, 0] * WALL_WIDTH - WALL_WIDTH / 2.0
    hit_z = uvs[:, 1] * WALL_HEIGHT

    for i in range(min(200, len(uvs))):
        ax3.plot(
            [nx, hit_x[i]], [ny, 0], [nz, hit_z[i]],
            color="deepskyblue", alpha=0.15, linewidth=0.5,
        )

    ax3.scatter([nx], [ny], [nz], color="red", s=60, zorder=5, label="Nozzle")
    ax3.scatter(
        hit_x, [0] * len(hit_x), hit_z,
        color="blue", s=1, alpha=0.3, label="Hits",
    )
    ax3.set_xlabel("X")
    ax3.set_ylabel("Y (depth)")
    ax3.set_zlabel("Z (height)")
    ax3.set_title("Ray fan — 3D view\n(200 rays shown)")
    ax3.legend(fontsize=8)
    ax3.view_init(elev=15, azim=-70)

    plt.tight_layout()
    import os
    os.makedirs("output", exist_ok=True)
    out = "output/spray_verify.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[spray] Verification plot saved → {out}")

    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    init()
    verify()
