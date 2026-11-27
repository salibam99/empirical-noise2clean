"""Full 2048 x 2048 example: open beam noisy/clean and object noisy/clean, with the
beam shape. Training patches will be cut anywhere from frames like these.

Run from the repo root:  python forward_model/make_fullframe_example.py
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forward import ForwardModel, sigma_g  # noqa: E402
from objects import Scene  # noqa: E402

FIG = HERE / "figures"; OUT = HERE / "output" / "examples"
OUT.mkdir(parents=True, exist_ok=True)
fm = ForwardModel()
SCALE = 10 * float(np.median(fm.beam[924:1124, 924:1124]))

# a full-frame scene: a few objects spread over the field, some near the beam edge
s = Scene(2048, 2048)
s.disc(700, 1300, 150, "Cd", 2.0)
s.disc(1050, 1400, 90, "PE", 4.0)
s.rect(1450, 1250, 260, 180, 2.0, "steel", 10.0)
s.rect(600, 700, 300, 200, -1.5, "Al", 25.0)
s.line_pairs(1150, 800, [20, 14, 10, 8, 6, 5, 4, 3], 3, 140, 1.0, "Gd", 0.06)
s.star(1450, 560, 150, 16, "Cd", 1.0, angle_deg=5)
s.rect(1640, 900, 120, 500, 0.5, "PE", 2.0)          # straddles the right beam edge
T = s.transmission()
z = 1.0
t0 = time.time()
p = fm.pair(T, z_cm=z, n_frames=10, y0=0, x0=0, rng=5)
print(f"full-frame pair in {time.time() - t0:.1f} s")
d = p["dark"]
x_ob, y_ob = (p["noisy_ob"] - d) / SCALE, (p["clean_ob"] - d) / SCALE
x_obj, y_obj = (p["noisy"] - d) / SCALE, (p["clean"] - d) / SCALE
np.savez_compressed(OUT / "fullframe_example.npz", input_ob=x_ob.astype(np.float32), target_ob=y_ob.astype(np.float32),
                    input_object=x_obj.astype(np.float32), target_object=y_obj.astype(np.float32), T=T, z_cm=z, scale=SCALE)

fig, ax = plt.subplots(2, 3, figsize=(21, 13))
for a, img, t in ((ax[0, 0], x_ob, "open beam — NOISY (input)"), (ax[0, 1], y_ob, "open beam — CLEAN (target)"),
                  (ax[1, 0], x_obj, "object — NOISY (input)"), (ax[1, 1], y_obj, "object — CLEAN (target)")):
    im = a.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1.15); a.set_title(t, fontsize=12)
    plt.colorbar(im, ax=a, fraction=0.046, label="(ADU − dark) / scale")
    a.add_patch(plt.Rectangle((900, 900), 256, 256, fill=False, ec="r", lw=1))
# beam shape: profiles through the clean OB
a = ax[0, 2]
a.plot(np.arange(2048), y_ob[1024], label="row 1024 (horizontal)")
a.plot(np.arange(2048), y_ob[:, 1024], label="column 1024 (vertical)")
a.plot(np.arange(2048), x_ob[1024], lw=0.3, alpha=0.5, color="0.4", label="noisy, row 1024")
a.set_ylim(-0.1, 1.6); a.set_xlabel("pixel"); a.grid(alpha=0.3); a.legend(fontsize=8)
a.set_title("beam shape: profiles through the clean open beam")
a = ax[1, 2]
im = a.imshow(y_ob, origin="lower", cmap="viridis", vmin=0.6, vmax=1.05)
a.set_title("clean open beam, narrow colour window (0.6–1.05): beam shape"); plt.colorbar(im, ax=a, fraction=0.046)
fig.suptitle(f"Full 2048 × 2048 frame, 10 × 60 s, far position, z = {z} cm (σ_g {sigma_g(z):.2f} px). "
             f"Red box = size of one 256 × 256 training patch.", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "fullframe_example.png", dpi=70)
c = y_ob[924:1124, 924:1124].mean()
for r0 in (1024,):
    prof = y_ob[r0, 330:1690]
print(f"clean OB: centre {c:.3f}, inside field min/max {y_ob[400:1600,400:1600].min():.3f}/{y_ob[400:1600,400:1600].max():.3f}, "
      f"at x=400 {y_ob[1024,400]:.3f}, x=1650 {y_ob[1024,1650]:.3f}, outside (x=100) {y_ob[1024,100]:.3f}")
