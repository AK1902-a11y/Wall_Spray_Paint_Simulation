"""Paint coverage accumulation for the paint spray simulation.

Maintains a 2D coverage buffer representing paint on the wall surface
and exports PNG textures at each simulation step.
"""

import os

import numpy as np
from PIL import Image

TEXTURE_W = 512
TEXTURE_H = 512
SPLAT_SIGMA = 8.0
PAINT_COLOR = (0.18, 0.38, 0.72)
OUTPUT_DIR = "output"


class PaintBuffer:
    def __init__(
        self,
        width=TEXTURE_W,
        height=TEXTURE_H,
        sigma=SPLAT_SIGMA,
        paint_color=PAINT_COLOR,
    ):
        self.W = width
        self.H = height
        self.sigma = sigma
        self.color = np.array(paint_color, dtype=np.float32)
        self.coverage = np.zeros((height, width), dtype=np.float32)
        self._kernel = self._make_gaussian_kernel(sigma)

    @staticmethod
    def _make_gaussian_kernel(sigma):
        radius = int(np.ceil(3 * sigma))
        ax = np.arange(-radius, radius + 1, dtype=np.float32)
        xx, yy = np.meshgrid(ax, ax)
        return np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))

    def accumulate(self, hit_uvs: np.ndarray, strength: float = 0.15):
        if len(hit_uvs) == 0:
            return

        # UV (0,0) = bottom-left of wall; image row 0 = top, so V is flipped.
        px = (hit_uvs[:, 0] * self.W).astype(np.int32)
        py = ((1.0 - hit_uvs[:, 1]) * self.H).astype(np.int32)
        px = np.clip(px, 0, self.W - 1)
        py = np.clip(py, 0, self.H - 1)

        radius = self._kernel.shape[0] // 2

        for cx, cy in zip(px, py):
            x0 = max(cx - radius, 0)
            x1 = min(cx + radius + 1, self.W)
            y0 = max(cy - radius, 0)
            y1 = min(cy + radius + 1, self.H)

            kx0 = x0 - (cx - radius)
            kx1 = kx0 + (x1 - x0)
            ky0 = y0 - (cy - radius)
            ky1 = ky0 + (y1 - y0)

            self.coverage[y0:y1, x0:x1] += (
                self._kernel[ky0:ky1, kx0:kx1] * strength
            )

        np.clip(self.coverage, 0.0, 1.0, out=self.coverage)

    def to_image(self):
        white = np.ones((self.H, self.W, 3), dtype=np.float32)
        paint = self.color[np.newaxis, np.newaxis, :]
        rgb = (
            white * (1.0 - self.coverage[:, :, np.newaxis])
            + paint * self.coverage[:, :, np.newaxis]
        )
        return Image.fromarray(
            (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB"
        )

    def save_texture(self, path):
        os.makedirs(
            os.path.dirname(path) if os.path.dirname(path) else ".",
            exist_ok=True,
        )
        self.to_image().save(path)
        return path

    def coverage_percent(self):
        return float(np.mean(self.coverage > 0.01) * 100.0)


def verify():
    import matplotlib.pyplot as plt

    from spray import NOZZLE_POS, emit
    from spray import init as spray_init

    spray_init()

    buf = PaintBuffer()
    snapshots = []
    snapshot_steps = [0, 3, 6, 9]

    for step in range(10):
        uvs = emit(step=step)
        buf.accumulate(uvs)

        if step in snapshot_steps:
            snapshots.append((step + 1, buf.coverage.copy()))

        print(f"[paint] step {step + 1:>2} — wall coverage: {buf.coverage_percent():.1f}%")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    buf.save_texture(os.path.join(OUTPUT_DIR, "texture_verify.png"))
    print("[paint] Final texture saved → output/texture_verify.png")

    fig, axes = plt.subplots(1, len(snapshots), figsize=(14, 4))
    paint_color = np.array(PAINT_COLOR)

    for ax, (step_num, cov) in zip(axes, snapshots):
        white = np.ones((*cov.shape, 3))
        rgb = white * (1 - cov[:, :, None]) + paint_color * cov[:, :, None]
        ax.imshow(np.clip(rgb, 0, 1), origin="upper")
        ax.set_title(
            f"After step {step_num}\n"
            f"coverage: {float(np.mean(cov > 0.01) * 100):.1f}%"
        )
        ax.axis("off")

    fig.suptitle("Paint accumulation over simulation steps", fontsize=13)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "paint_verify.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[paint] Verification plot saved → {out}")

    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    verify()
