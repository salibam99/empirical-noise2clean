"""Sample scatter on the water step wedges (NI_03_07, far position, 60 x 60 s, cells on
the scintillator, z = 0; Al casing).

1. T of the water cells (gamma spots masked), profiles through the cells and the open
   area around them;
2. fit of one scatter kernel (amplitude a, width) to the halo OUTSIDE the cells and the
   dome INSIDE the uniform right cell at the same time:
       T_meas = T_direct + a * K * src,   src = (1 - T_meas) inside the cells
   kernels: exponential exp(-r/l), or a point scatterer seen from distance d,
   d / (r^2 + d^2)^1.5 (normalized).

No cell thicknesses are known, so the split into absorption and scattering is not
possible yet; the fit only shows that one kernel explains halo and dome.

Run from the repo root:  python validation/scatter_water.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, optimize
from scipy.signal import fftconvolve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "extracted-noise-distribution"))
sys.path.insert(0, str(REPO / "forward_model"))
from common import DATA, STACKS, load_stack, masked_mean_var  # noqa: E402
from forward import ForwardModel  # noqa: E402

FIG = REPO / "report" / "images" / "scatter"; FIG.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parent / "output"; OUT.mkdir(exist_ok=True)
STACKS["water"] = DATA / "NI-noise-extraction" / "water_samples"

off = ForwardModel().offset
ob = masked_mean_var(load_stack("ob_far"))[0] - off
w = masked_mean_var(load_stack("water"))[0] - off
T = ndimage.median_filter(w / np.maximum(ob, 1), 5).astype(np.float64)

# 1. image + profiles
fig, ax = plt.subplots(2, 2, figsize=(18, 13))
ax[0, 0].imshow(T, origin="lower", cmap="gray", vmin=0.4, vmax=1.1); ax[0, 0].set_title("water cells, T (60 × 60 s)")
ax[0, 1].imshow(T, origin="lower", cmap="coolwarm", vmin=0.9, vmax=1.1); ax[0, 1].set_title("T 0.9–1.1: halo T > 1 around the cells")
for x, c in ((700, "C0"), (1200, "C1"), (1620, "C2")):
    ax[1, 0].plot(np.median(T[:, x - 15:x + 15], 1), c, label=f"x = {x}")
for y, c in ((1100, "C0"), (1000, "C1"), (1450, "C3")):
    ax[1, 1].plot(np.median(T[y - 10:y + 10, :], 0), c, label=f"y = {y}")
for a, t in ((ax[1, 0], "vertical profiles (30 px wide)"), (ax[1, 1], "horizontal profiles (20 px wide)")):
    a.set_xlim(250, 1800); a.set_ylim(0.3, 1.15); a.legend(); a.grid(alpha=0.3); a.set_title(t)
fig.tight_layout(); fig.savefig(FIG / "water_profiles.png", dpi=60); plt.close(fig)

# 2. kernel fit on 4x4 binned T
b = 4; Tb = T.reshape(512, b, 512, b).mean((1, 3))
Y, X = np.mgrid[0:512, 0:512] * b + b / 2
right = (X > 1030) & (X < 1455) & (Y > 795) & (Y < 1280)
left = (X > 560) & (X < 960) & (Y > 800) & (Y < 1290)
src = np.where(right | left, 1 - np.clip(ndimage.median_filter(Tb, 3), 0, 1), 0)
openr = ((Y > 1310) & (Y < 1680) & (X > 320) & (X < 1700)) | ((X > 1530) & (X < 1700) & (Y > 800) & (Y < 1300))
inner = (X > 1060) & (X < 1430) & (Y > 930) & (Y < 1150)


def kernel(kind, p):
    r = np.hypot(*np.mgrid[-128:128, -128:128]) * b
    k = np.exp(-r / p) if kind == "exp" else p / (r ** 2 + p ** 2) ** 1.5
    return k / k.sum()


def model(par, kind):
    a, p, Td = par
    s = a * fftconvolve(src, kernel(kind, p), mode="same")
    return np.where(right, Td + s, 1 + s)


def resid(par, kind):
    m = model(par, kind)
    return np.concatenate([(m - Tb)[openr], (m - Tb)[inner]])


lines = ["water cells, one scatter kernel fitted to the halo outside + the dome inside the right cell"]
res = {}
for kind, p0 in (("exp", 60.0), ("point", 150.0)):
    r = optimize.least_squares(resid, [0.3, p0, 0.7], args=(kind,), bounds=([0, 5, 0.2], [3, 2000, 1.2]))
    res[kind] = r.x
    lines.append(f"  {kind:5s}: a = {r.x[0]:.2f}, width = {r.x[1]:.0f} px, T without scatter (right cell) = "
                 f"{r.x[2]:.3f}, rms = {np.sqrt(np.mean(r.fun ** 2)):.4f}")
r0 = np.concatenate([(1 - Tb)[openr], Tb[inner] - Tb[inner].mean()])
lines.append(f"  no scatter: rms = {np.sqrt(np.mean(r0 ** 2)):.4f}")
lines.append(f"  measured mean T in the right cell centre: {Tb[inner].mean():.3f}")
fig, ax = plt.subplots(1, 2, figsize=(18, 6.5))
yrow = (Y[:, 0] > 1000) & (Y[:, 0] < 1060); xcol = (X[0] > 1230) & (X[0] < 1260)
for kind, c in (("exp", "C1"), ("point", "C2")):
    m = model(res[kind], kind)
    ax[0].plot(X[0], m[yrow].mean(0), c, label=f"model {kind}")
    ax[1].plot(Y[:, 0], m[:, xcol].mean(1), c, label=f"model {kind}")
ax[0].plot(X[0], Tb[yrow].mean(0), "k", lw=0.8, label="data, rows 1000–1060"); ax[0].set_ylim(0.5, 1.2)
ax[1].plot(Y[:, 0], Tb[:, xcol].mean(1), "k", lw=0.8, label="data, cols 1230–1260"); ax[1].set_ylim(0.4, 1.2)
for a in ax:
    a.legend(); a.grid(alpha=0.3); a.set_xlim(300, 1750)
ax[0].set_title("horizontal cut through both cells"); ax[1].set_title("vertical cut through the right (uniform) cell")
fig.tight_layout(); fig.savefig(FIG / "water_scatter_fit.png", dpi=60); plt.close(fig)
txt = "\n".join(lines); print(txt)
(OUT / "scatter_water.txt").write_text(txt + "\n")
