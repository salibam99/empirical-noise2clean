"""Siemens star: real image (15 April 2026, Eljen scintillator, 3 x 5 min) vs the
replica simulated with the forward model (far position, 10 x 60 s, z = 0), plus
clean versions with fewer spokes to show what the instrument can resolve.

Run from the repo root:  python forward_model/make_star_example.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forward import ForwardModel  # noqa: E402
from objects import Scene  # noqa: E402

REAL = HERE.parent / "data_ni_crocus/2nd_CROCUS_Campaign/Wednesday-15-April-2026"
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
N = 400                      # window around the star
CY, CX = 976, 1070           # star centre in the real image


def real_T():
    def stack(p):
        out = []
        for f in sorted(REAL.glob(p + "_*.fits")):
            x = fits.getdata(f)
            out.append((x[0] if x.ndim == 3 else x).astype(np.float32))
        return np.median(np.array(out), 0)
    st, ob = stack("eljen_scint_siemensstar"), stack("eljen_scint_OB")
    dark = np.median(st[:200, :200])
    T = (st - dark) / np.maximum(ob - dark, 1)
    T = T[CY - N // 2:CY + N // 2, CX - N // 2:CX + N // 2]
    return T / np.median(T[:40, :40])     # open corner = 1


fm = ForwardModel()
y0, x0 = 1024 - N // 2, 1024 - N // 2
scenes = {}
for ns in (128, 64, 32):
    s = Scene(N, N); s.real_star(N / 2, N / 2, n_spokes=ns); scenes[ns] = s.transmission()
p = fm.pair(scenes[128], z_cm=0.0, n_frames=10, y0=y0, x0=x0, rng=3)
clean = {}
for ns in (64, 32):
    clean[ns] = fm.pair(scenes[ns], z_cm=0.0, n_frames=10, y0=y0, x0=x0, rng=4)["T_clean"]
Treal = real_T()

fig, ax = plt.subplots(2, 4, figsize=(24, 12.5))
panels = [(scenes[128], "true T, replica (128 spokes, placeholder)"),
          (p["T_clean"], "clean T (target), 128 spokes"),
          (p["T_noisy"], "simulated noisy T, 10 × 60 s (naive)"),
          (Treal, "REAL star, 3 × 5 min, Eljen (median of 3)"),
          (clean[64], "clean T, 64 spokes"), (clean[32], "clean T, 32 spokes")]
for a, (img, t) in zip(ax.ravel()[:6], panels):
    im = a.imshow(img, origin="lower", cmap="gray", vmin=0.5, vmax=1.1); a.set_title(t, fontsize=11)
    plt.colorbar(im, ax=a, fraction=0.046)
# radial / angular content: T along circles of radius r, clean 128 vs 64 vs 32
phi = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
from scipy.ndimage import map_coordinates  # noqa: E402
a = ax[1, 2]
for ns, img in ((128, p["T_clean"]), (64, clean[64]), (32, clean[32])):
    amp = []
    for r in range(5, 100, 2):
        prof = map_coordinates(img, [N / 2 + r * np.sin(phi), N / 2 + r * np.cos(phi)], order=1)
        amp.append(prof.max() - prof.min())
    a.plot(range(5, 100, 2), amp, label=f"{ns} spokes")
a.set_xlabel("radius (px)"); a.set_ylabel("spoke contrast in clean T (max − min)")
a.set_title("where spokes survive the blur (contrast vs radius)"); a.legend(); a.grid(alpha=0.3)
a = ax[1, 3]
r = np.hypot(*np.mgrid[-N / 2:N / 2, -N / 2:N / 2])
for img, t in ((Treal, "real"), (p["T_noisy"], "simulated noisy"), (p["T_clean"], "simulated clean")):
    prof = [np.median(img[(r >= k) & (r < k + 2)]) for k in range(0, 198, 2)]
    a.plot(range(0, 198, 2), prof, label=t)
a.set_xlabel("radius from star centre (px)"); a.set_ylabel("median T"); a.legend(); a.grid(alpha=0.3)
a.set_title("radial profile: disc (spokes averaged) / plate / open")
fig.suptitle("Siemens star: measured geometry (30 mm plate, 20 mm star disc, ~4° tilt, plate T ≈ 0.73); "
             "spoke count unknown → 128 placeholder", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "siemens_star.png", dpi=80)
print("figure ->", FIG / "siemens_star.png")
