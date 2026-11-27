"""Step 1.3b: spatial correlation of gamma spots (bleeding into neighbours).

Real shutter-closed frames vs model frames (dark (02) + gamma layer (03)):
1. autocorrelation of the residual along x and y (is the bleeding directional?);
2. mean spot profile, stacked around the spot peak, by brightness class, out to
   15 px (does the real spot have a halo below the 3 sigma cut of the bank?);
3. excess signal in rings around detected spots.

Run from the repo root after 02 and 03:
    python extracted-noise-distribution/03_dc_with_beam_gamma/check_correlation.py
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import load_stack, out_dirs  # noqa: E402


def _mod(sub):
    spec = importlib.util.spec_from_file_location(f"m_{sub}", ROOT / sub / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


dcm, gm = _mod("02_dark_current"), _mod("03_dc_with_beam_gamma")
FIG, OUT = out_dirs(__file__)
OFFSET, SIGMA = dcm.load()
SR = 2.48
SEED, GROW = 8 * SR, 3 * SR
W = 15                                  # half-size of the stacked window
CLASSES = [(20, 200), (200, 1000), (1000, 5000), (5000, 1e7)]   # spot total ADU
N_FR = 20
SETS = {"far": "dcbeam_far", "close": "dcbeam_close"}
C = (slice(256, 1792), slice(256, 1792))  # stay away from the chip edge


def detect(r):
    """Same hysteresis as measure.py; returns label image, peaks (y, x), totals."""
    lab, n = ndimage.label(r > GROW, structure=np.ones((3, 3), bool))
    idx = np.arange(1, n + 1)
    peak = ndimage.maximum(r, lab, idx)
    keep = idx[peak > SEED]
    pos = ndimage.maximum_position(r, lab, keep)
    tot = ndimage.sum(r, lab, keep)
    spot = np.isin(lab, keep)
    return spot, np.array(pos), np.array(tot)


def autocorr_xy(r, half=10):
    acc = 0
    for f in r:
        f = f - f.mean()
        F = np.fft.rfft2(f, s=(2 * f.shape[0], 2 * f.shape[1]))
        a = np.fft.irfft2(F * np.conj(F))
        acc = acc + a / a[0, 0]
    acc /= len(r)
    lags = np.arange(0, half + 1)
    return acc[0, lags], acc[lags, 0]      # along x (columns index), along y (rows)


def stack_profiles(r, spot, pos, tot):
    """Mean residual window around peaks per class; also with the detected spot
    pixels of *other* spots set to 0 so neighbours do not leak in."""
    out = {}
    H, Wd = r.shape
    for lo, hi in CLASSES:
        sel = (tot >= lo) & (tot < hi)
        acc, cnt = np.zeros((2 * W + 1, 2 * W + 1)), 0
        for (y, x) in pos[sel][:4000]:
            if W <= y < H - W and W <= x < Wd - W:
                acc += r[y - W:y + W + 1, x - W:x + W + 1]; cnt += 1
        out[(lo, hi)] = (acc / max(cnt, 1), cnt)
    return out


def ring_excess(r, spot):
    """Mean residual in rings at distance d from the nearest detected spot pixel."""
    d = ndimage.distance_transform_edt(~spot)
    return ({k: float(r[(d > k - 0.5) & (d <= k + 0.5)].mean()) for k in range(1, 9)},
            {k: float(r[(d > k - 0.5) & (d <= k + 0.5)].var()) for k in range(1, 9)})


rng = np.random.default_rng(0)
res = {}
for name, key in SETS.items():
    st = load_stack(key)
    base = np.median(st, axis=0)
    real = (st[:N_FR] - base[None])[(slice(None),) + C]
    del st
    bank = gm.load(name)
    syn = gm.sample_with_dark(bank, OFFSET, SIGMA, n=N_FR, rng=rng)
    model = (syn - OFFSET[None])[(slice(None),) + C]
    res[name] = {}
    for tag, rr in (("real", real), ("model", model)):
        ax_, ay_ = autocorr_xy(rr)
        # column bias with bright values capped: uncapped autocorrelation is set by a
        # few giant (saturated) events and scatters ~0.06 between frames
        bias = {}
        for cap in (300, 60):
            d = []
            for f in rr:
                x_, y_ = autocorr_xy(np.minimum(f, cap)[None], half=2)
                d.append(y_[2] - x_[2])
            bias[cap] = (float(np.mean(d)), float(np.std(d) / np.sqrt(len(d))))
        prof, rings, npos = None, [], 0
        acc_prof = {}
        for f in rr:
            spot, pos, tot = detect(f)
            npos += len(pos)
            p = stack_profiles(f, spot, pos, tot)
            for k, (m, c) in p.items():
                a, n0 = acc_prof.get(k, (0, 0))
                acc_prof[k] = (a + m * c, n0 + c)
            rings.append(ring_excess(f, spot))
        prof = {k: (a / max(n0, 1), n0) for k, (a, n0) in acc_prof.items()}
        ring = {k: float(np.mean([r_[0][k] for r_ in rings])) for k in rings[0][0]}
        ringv = {k: float(np.mean([r_[1][k] for r_ in rings])) for k in rings[0][1]}
        res[name][tag] = dict(ax=ax_, ay=ay_, prof=prof, ring=ring, ringv=ringv, spots=npos / N_FR, bias=bias)

# ---- summary
lines = []
for name in SETS:
    lines.append(f"== {name}")
    for tag in ("real", "model"):
        R = res[name][tag]
        lines.append(f"  {tag:5s} spots/frame (crop) {R['spots']:.0f} | autocorr x lag1..4 "
                     + " ".join(f"{v:.3f}" for v in R['ax'][1:5]) + " | y lag1..4 "
                     + " ".join(f"{v:.3f}" for v in R['ay'][1:5]))
        lines.append(f"        ring excess (ADU) at d=1..8 px from spot: "
                     + " ".join(f"{R['ring'][k]:.2f}" for k in range(1, 9)))
        lines.append("        column bias (y - x autocorr, lag 2), values capped: "
                     + ", ".join(f"cap {c}: {m:+.3f} ± {e:.3f}" for c, (m, e) in R["bias"].items()))
        lines.append(f"        ring variance (ADU^2) at d=1..8 px:        "
                     + " ".join(f"{R['ringv'][k]:.2f}" for k in range(1, 9)))
    for (lo, hi) in CLASSES:
        pr, pm = res[name]["real"]["prof"][(lo, hi)], res[name]["model"]["prof"][(lo, hi)]
        def tail(p):
            m = p[0]
            yy, xx = np.mgrid[-W:W + 1, -W:W + 1]
            rr_ = np.hypot(yy, xx)
            return [float(m[(rr_ > d - 0.5) & (rr_ <= d + 0.5)].mean()) for d in (2, 3, 4, 6, 8, 12)]
        lines.append(f"  class {lo:.0f}-{hi:.0g} ADU (n real {pr[1]}, model {pm[1]}): radial mean at r=2,3,4,6,8,12 px")
        lines.append("     real  " + " ".join(f"{v:7.2f}" for v in tail(pr)))
        lines.append("     model " + " ".join(f"{v:7.2f}" for v in tail(pm)))
        lines.append(f"     column vs row profile at +-3 px (real): y {pr[0][W + 3, W]:.1f}/{pr[0][W - 3, W]:.1f}, "
                     f"x {pr[0][W, W + 3]:.1f}/{pr[0][W, W - 3]:.1f}; model y {pm[0][W + 3, W]:.1f}/{pm[0][W - 3, W]:.1f}, "
                     f"x {pm[0][W, W + 3]:.1f}/{pm[0][W, W - 3]:.1f}")
txt = "\n".join(lines)
print(txt)
(OUT / "correlation_summary.txt").write_text(txt + "\n")

# ---- figures
for name in SETS:
    fig, ax = plt.subplots(2, 5, figsize=(24, 9.5))
    lags = np.arange(0, 11)
    for tag, st in (("real", "o-"), ("model", "s--")):
        R = res[name][tag]
        ax[0, 0].plot(lags, R["ax"], st, label=f"{tag}, along x (row)")
        ax[0, 0].plot(lags, R["ay"], st, alpha=0.6, label=f"{tag}, along y (column)")
        ax[1, 0].plot(range(1, 9), [R["ring"][k] for k in range(1, 9)], st, label=tag)
    ax[0, 0].set_yscale("log"); ax[0, 0].set_ylim(1e-3, 1.1); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title(f"{name}: autocorrelation of shutter-closed residual"); ax[0, 0].set_xlabel("lag (px)")
    ax[1, 0].axhline(0, color="k", lw=0.5)
    ax[1, 0].set_title("mean residual vs distance to nearest detected spot"); ax[1, 0].set_xlabel("distance (px)")
    ax[1, 0].set_ylabel("ADU"); ax[1, 0].legend(fontsize=8)
    for j, cl in enumerate(CLASSES):
        pr, pm = res[name]["real"]["prof"][cl], res[name]["model"]["prof"][cl]
        a = ax[0, 1 + j]
        x = np.arange(-W, W + 1)
        a.semilogy(x, np.clip(pr[0][W], 0.01, None), "o-", label="real, row (x)")
        a.semilogy(x, np.clip(pr[0][:, W], 0.01, None), "o-", alpha=0.6, label="real, column (y)")
        a.semilogy(x, np.clip(pm[0][W], 0.01, None), "--", label="model, row (x)")
        a.semilogy(x, np.clip(pm[0][:, W], 0.01, None), "--", alpha=0.6, label="model, column (y)")
        a.set_title(f"mean spot, total {cl[0]:.0f}–{cl[1]:.0g} ADU (n={pr[1]})"); a.legend(fontsize=7)
        a.set_ylim(0.05, None)
        b = ax[1, 1 + j]
        img = np.log10(np.clip(pr[0], 0.1, None))
        im = b.imshow(img, origin="lower", cmap="magma", extent=[-W - .5, W + .5] * 2)
        b.set_title("real mean spot, log10 ADU"); plt.colorbar(im, ax=b)
    fig.tight_layout(); fig.savefig(FIG / f"gamma_correlation_{name}.png", dpi=100)
print("figures ->", FIG)
