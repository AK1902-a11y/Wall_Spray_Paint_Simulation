"""Entry point for the simulated paint spray simulation.

Orchestrates wall creation, spray emission, paint accumulation, and USD
export across a full boustrophedon grid sweep.
"""

import os
import shutil
import time

import numpy as np

from paint import PaintBuffer
from spray import emit
from spray import init as spray_init
from visualizer import apply_texture_and_save, copy_texture_for_step
from wall import OUTPUT_DIR, WALL_HEIGHT, WALL_WIDTH, create_wall

NUM_COLS = 10
NUM_ROWS = 6
NOZZLE_Y = 2.0
NOZZLE_MARGIN = 0.3
FAN_WIDTH_DEG = 35.0
NUM_RAYS = 4096
SPLAT_STRENGTH = 0.20


def _nozzle_positions():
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
            positions.append((float(x), NOZZLE_Y, float(z)))

    return positions


def run_simulation():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    spray_init()

    total_steps = NUM_ROWS * NUM_COLS
    nozzle_positions = _nozzle_positions()
    buf = PaintBuffer(sigma=10.0)
    tex_current = os.path.join(OUTPUT_DIR, "texture_current.png")

    print("=" * 60)
    print(" Paint Spray Simulation")
    print(
        f" {NUM_ROWS} rows × {NUM_COLS} cols = {total_steps} total steps"
        f"  (2D grid sweep)"
    )
    print(
        f" Nozzle Y={NOZZLE_Y}m  rows={NUM_ROWS}  cols={NUM_COLS}"
        f"  fan={FAN_WIDTH_DEG}°  rays={NUM_RAYS}"
    )
    print("=" * 60)

    stage = create_wall()
    buf.save_texture(tex_current)
    tex_snap = copy_texture_for_step(tex_current, 0)
    apply_texture_and_save(stage, tex_snap, 0)
    print(f"[main] step  0 / {total_steps}  — initial state saved (wall unpainted)")

    t0 = time.time()
    for step, nozzle_pos in enumerate(nozzle_positions, start=1):
        uvs = emit(
            nozzle_pos=nozzle_pos,
            num_rays=NUM_RAYS,
            fan_width_deg=FAN_WIDTH_DEG,
            step=step,
        )
        buf.accumulate(uvs, strength=SPLAT_STRENGTH)
        buf.save_texture(tex_current)

        tex_snap = copy_texture_for_step(tex_current, step)
        apply_texture_and_save(stage, tex_snap, step)

        print(
            f"[main] step {step:>3} / {total_steps}"
            f"  nozzle_x={nozzle_pos[0]:+.2f}m"
            f"  coverage={buf.coverage_percent():.1f}%"
        )

        if step == total_steps:
            shutil.copy2(
                os.path.join(OUTPUT_DIR, f"stage_{step:03d}.usd"),
                os.path.join(OUTPUT_DIR, "stage_final.usd"),
            )
            shutil.copy2(
                os.path.join(OUTPUT_DIR, f"texture_{step:03d}.png"),
                os.path.join(OUTPUT_DIR, "texture_final.png"),
            )

    elapsed = time.time() - t0
    print("=" * 60)
    print(f"[main] Simulation complete in {elapsed:.1f}s")
    print(f"[main] Final wall coverage: {buf.coverage_percent():.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    run_simulation()
