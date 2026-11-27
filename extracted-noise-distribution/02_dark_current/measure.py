"""Step 1.2: dark-current distribution.

Clean dark = NI_11_08 DC_no_power (reactor off, 20 x 60 s).
Also compares DC_justshutdown (NI_03_07) to see if it is a clean dark.

Run from the repo root:  python extracted-noise-distribution/02_dark_current/measure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_stack, out_dirs, clipped_mean_var, autocorr2d  # noqa: E402
import model  # noqa: E402

FIG, OUT = out_dirs(__file__)
C = slice(512, 1536)  # central crop for statistics
rng = np.random.default_rng(0)

dc = load_stack("dc_no_power")
print("dc_no_power", dc.shape)
offset, var, keep = clipped_mean_var(dc)
sigma = np.sqrt(var)
np.savez_compressed(OUT / "dc_model.npz", offset=offset, sigma=sigma)

res = dc - offset[None]
s_med = float(np.median(sigma[C, C]))
rej = 1 - keep.mean()
hot = (offset - np.median(offset)) > 10 * 1.4826 * np.median(np.abs(offset - np.median(offset)))
S_GLOBAL = float(np.median(sigma))
hits = (res > 8 * S_GLOBAL).sum(axis=(1, 2))

summary = {
    "offset_median_ADU": float(np.median(offset)),
    "offset_spatial_std_ADU (robust)": float(1.4826 * np.median(np.abs(offset[C, C] - np.median(offset[C, C])))),
    "sigma_read_median_ADU": s_med,
    "sigma_read_p5_p95": tuple(np.percentile(sigma[C, C], [5, 95]).round(2)),
    "clipped_fraction": float(rej),
    "hot_pixels (offset >10 robust sigma)": int(hot.sum()),
    "pixels >8 sigma per frame (cosmics/gammas), mean": float(hits.mean()),
}

# real vs model residual histogram
syn = model.sample(offset, sigma, n=len(dc), rng=rng)
syn_res = syn - offset[None]
bins = np.arange(-60, 201)
h_real, _ = np.histogram(res[:, C, C], bins=bins)
h_syn, _ = np.histogram(syn_res[:, C, C], bins=bins)

ac_real_raw = autocorr2d(res[:, C, C])
ac_real = autocorr2d(res[:, C, C], clip=6 * S_GLOBAL)  # cosmics masked
ac_syn = autocorr2d(syn_res[:, C, C])
summary["autocorr nearest-neighbour, raw (x, y)"] = (round(float(ac_real_raw[7, 8]), 4), round(float(ac_real_raw[8, 7]), 4))
summary["autocorr nearest-neighbour, cosmics masked (x, y)"] = (round(float(ac_real[7, 8]), 4), round(float(ac_real[8, 7]), 4))

# justshutdown comparison
js = load_stack("dc_justshutdown")
js_off, js_var, js_keep = clipped_mean_var(js)
js_res = js - offset[None]
js_hits = (js - js_off[None] > 8 * S_GLOBAL).sum(axis=(1, 2))
summary["justshutdown: offset diff median (ADU)"] = float(np.median(js_off - offset))
summary["justshutdown: sigma median (ADU)"] = float(np.median(np.sqrt(js_var[C, C])))
summary["justshutdown: pixels >8 sigma per frame, mean"] = float(js_hits.mean())
h_js, _ = np.histogram((js - js_off[None])[:, C, C], bins=bins)

for k, v in summary.items():
    print(f"  {k}: {v}")
with open(OUT / "summary.txt", "w") as f:
    for k, v in summary.items():
        f.write(f"{k}: {v}\n")

# ---- figures
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
im = ax[0, 0].imshow(offset, origin="lower", cmap="gray",
                     vmin=np.percentile(offset, 1), vmax=np.percentile(offset, 99))
ax[0, 0].set_title("offset map (clipped mean, ADU)"); plt.colorbar(im, ax=ax[0, 0])
im = ax[0, 1].imshow(sigma, origin="lower", cmap="magma",
                     vmin=np.percentile(sigma, 1), vmax=np.percentile(sigma, 99))
ax[0, 1].set_title("per-pixel temporal sigma (ADU)"); plt.colorbar(im, ax=ax[0, 1])
ax[0, 2].hist(sigma[C, C].ravel(), bins=200, range=(0, np.percentile(sigma, 99.5)))
ax[0, 2].set_title("per-pixel sigma, centre crop"); ax[0, 2].set_yscale("log")

c = 0.5 * (bins[1:] + bins[:-1])
ax[1, 0].semilogy(c, h_real, label="real DC_no_power")
ax[1, 0].semilogy(c, h_syn, label="model (per-pixel Gaussian)")
ax[1, 0].semilogy(c, h_js * h_real.sum() / h_js.sum(), label="DC_justshutdown", alpha=0.7)
ax[1, 0].set_xlabel("frame - offset (ADU)"); ax[1, 0].legend(); ax[1, 0].set_title("residual histogram")
for a, acm, t in [(ax[1, 1], ac_real, "real, cosmics masked"), (ax[1, 2], ac_syn, "model")]:
    im = a.imshow(acm, origin="lower", cmap="RdBu_r", vmin=-0.1, vmax=0.1)
    a.set_title(f"autocorrelation ({t}), centre=1"); plt.colorbar(im, ax=a)
fig.tight_layout(); fig.savefig(FIG / "dc_distribution.png", dpi=120)
print("figures ->", FIG)
