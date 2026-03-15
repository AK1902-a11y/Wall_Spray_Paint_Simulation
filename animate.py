#!/usr/bin/env python3
"""Simulation playback and animation export.

Plays back saved texture frames as a live Matplotlib window or exports
them as an animated GIF.

Usage:
    python3 animate.py --live   # live matplotlib window
    python3 animate.py --gif    # export animated GIF
    python3 animate.py          # both
"""

import argparse
import glob
import os

import numpy as np
from PIL import Image

OUTPUT_DIR = "output"
TEXTURE_PAT = os.path.join(OUTPUT_DIR, "texture_*.png")
GIF_PATH = os.path.join(OUTPUT_DIR, "simulation.gif")


def _load_frames():
    paths = sorted(glob.glob(TEXTURE_PAT))
    if not paths:
        raise FileNotFoundError(
            "No texture frames found. Run main.py first to generate them."
        )
    frames = [np.array(Image.open(p).convert("RGB")) for p in paths]
    print(f"[animate] Loaded {len(frames)} frames from {OUTPUT_DIR}/")
    return frames, paths


def live(fps=8):
    import matplotlib.animation as manim
    import matplotlib.pyplot as plt

    frames, _ = _load_frames()
    n = len(frames)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#1a1a2e")

    ax_tex = axes[0]
    ax_tex.set_facecolor("#1a1a2e")
    im_tex = ax_tex.imshow(frames[0], origin="upper")
    ax_tex.set_title("Paint texture  (UV space)", color="white", pad=8)
    ax_tex.set_xlabel("U  ← left wall … right wall →", color="gray")
    ax_tex.set_ylabel("V  ← top … bottom →", color="gray")
    ax_tex.tick_params(colors="gray")
    for spine in ax_tex.spines.values():
        spine.set_edgecolor("#444")

    ax_bar = axes[1]
    ax_bar.set_facecolor("#1a1a2e")
    ax_bar.set_xlim(0, 1)
    ax_bar.set_ylim(0, n)
    ax_bar.set_xlabel("Coverage  (0 → 100%)", color="gray")
    ax_bar.set_ylabel("Simulation step", color="gray")
    ax_bar.set_title("Coverage over time", color="white", pad=8)
    ax_bar.tick_params(colors="gray")
    for spine in ax_bar.spines.values():
        spine.set_edgecolor("#444")

    coverages = [
        float((np.mean(f, axis=2) < 230).mean()) for f in frames
    ]
    bars = ax_bar.barh(
        range(n), coverages,
        color=["#2a5db0"] * n, edgecolor="none", height=0.8,
    )
    step_label = ax_tex.text(
        0.02, 0.97, "", transform=ax_tex.transAxes,
        color="white", fontsize=10, va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d0d1a", alpha=0.8),
    )

    def update(i):
        im_tex.set_data(frames[i])
        pct = coverages[i] * 100
        step_label.set_text(f"Step {i:>3} / {n-1}   coverage: {pct:.1f}%")
        for j, bar in enumerate(bars):
            bar.set_color("#2a5db0" if j <= i else "#333355")
        return [im_tex, step_label] + list(bars)

    ani = manim.FuncAnimation(
        fig, update, frames=n,
        interval=int(1000 / fps), blit=False, repeat=True,
    )
    plt.suptitle(
        "Simulated Paint Spraying — Live Playback",
        color="white", fontsize=13, y=1.01,
    )
    plt.tight_layout()

    try:
        plt.show()
    except Exception as e:
        print(f"[animate] Display unavailable ({e}) — saving static summary")
        fig.savefig(
            os.path.join(OUTPUT_DIR, "animate_summary.png"),
            dpi=150, bbox_inches="tight", facecolor="#1a1a2e",
        )
        print("[animate] Summary saved → output/animate_summary.png")

    return ani


def export_gif(fps=6):
    frames, _ = _load_frames()
    pil_frames = [Image.fromarray(f) for f in frames]

    pil_frames[0].save(
        GIF_PATH,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    size_kb = os.path.getsize(GIF_PATH) / 1024
    print(
        f"[animate] GIF saved → {GIF_PATH}"
        f"  ({size_kb:.0f} KB, {len(frames)} frames @ {fps} fps)"
    )


def main():
    parser = argparse.ArgumentParser(description="Simulation animation tools")
    parser.add_argument(
        "--live", action="store_true", help="Show live matplotlib playback window"
    )
    parser.add_argument(
        "--gif", action="store_true", help="Export animated GIF of all frames"
    )
    parser.add_argument(
        "--fps", type=int, default=6, help="Frames per second (default: 6)"
    )
    args = parser.parse_args()

    if not args.live and not args.gif:
        args.live = True
        args.gif = True

    if args.gif:
        export_gif(fps=args.fps)
    if args.live:
        live(fps=args.fps)


if __name__ == "__main__":
    main()
