"""Gallery of real CROCUS images: naive / median / denoised / reference, same zoom.
Run from the repo root after training/evaluate_real.py:  python report/make_gallery.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "training" / "output"
OUT = REPO / "report" / "images" / "real_denoised"
ZOOM = {"cd_edge": ((780, 1000), (450, 750), "Cd sheet edge (far)"),
        "pe_steps": ((700, 1100), (600, 1000), "PE steps (far)"),
        "water": ((850, 1350), (450, 1100), "water step wedge (far)"),
        "psi": ((840, 1240), (900, 1300), "PSI test pattern (far, 2 Oct)"),
        "furret": ((850, 1350), (850, 1350), "Furret (far, 2 Oct)"),
        "alu_fine_close": ((900, 1300), (900, 1300), "Al fine steps (CLOSE position, untrained)")}
cols = [("naive", "naive sum, 10 × 60 s"), ("median", "median of 10 frames"),
        ("net", "denoised (this net), 10 × 60 s"), ("T_ref", "reference: mean of the other frames")]
fig, ax = plt.subplots(len(ZOOM), 4, figsize=(20, 5 * len(ZOOM)))
for r, (name, ((y0, y1), (x0, x1), title)) in enumerate(ZOOM.items()):
    d = np.load(SRC / f"real_{name}.npz")
    ref = d["T_ref"][y0:y1, x0:x1]
    lo, hi = np.nanpercentile(ref, [1, 99])
    for c, (k, t) in enumerate(cols):
        ax[r, c].imshow(d[k][y0:y1, x0:x1], origin="lower", cmap="gray", vmin=lo, vmax=hi,
                        extent=[x0, x1, y0, y1])
        ax[r, c].set_title(f"{title}\n{t}" if c == 0 else t, fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "gallery.png", dpi=60)
print("->", OUT / "gallery.png")
