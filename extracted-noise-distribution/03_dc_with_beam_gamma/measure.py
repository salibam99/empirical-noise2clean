"""Step 1.3: gamma rays hitting the chip directly (shutter closed, reactor on).

Sets:
  far   = NI_03_07 closed_shutter_DC_with_beam (30 x 60 s)
  close = NI_12_08 DC_with_power             (20 x 60 s)
  justshutdown = NI_03_07 DC_justshutdown     (30 x 60 s, decay gammas)
  no_power = NI_11_08 DC_no_power             (20 x 60 s, cosmic-ray floor)

Baseline per set = per-pixel median over its own frames (spots are sparse in
time, so the median removes them). Spots are found by hysteresis on the
residual: seed > 8 sigma_read, grown over connected pixels > 3 sigma_read.

Run from the repo root:  python extracted-noise-distribution/03_dc_with_beam_gamma/measure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_stack, out_dirs  # noqa: E402
import model  # noqa: E402

FIG, OUT = out_dirs(__file__)
SIGMA_READ = 2.48  # from 02_dark_current (median per-pixel sigma)
SEED, GROW = 8 * SIGMA_READ, 3 * SIGMA_READ
EDGE = 8           # ignore spots touching the outer 8 px
GRID = 32          # density map grid (32 x 32 cells of 64 px)
STRUCT = np.ones((3, 3), bool)
RIM = 2            # px of faint halo / trail kept around each bank cut-out
# bank source per session: each session uses its own spots. (Using the close
# bank for far gives fewer merged composites, but loses the far-only faint
# column elongation of the spots: y-x autocorrelation +0.025 at lag 2.)
BANK_SOURCE = {"far": "far", "close": "close"}

SETS = {"far": "dcbeam_far", "close": "dcbeam_close",
        "justshutdown": "dc_justshutdown", "no_power": "dc_no_power"}


def find_spots(r, rim=0):
    """Hysteresis detection (seed > SEED, grown over > GROW). Each bank cut-out is
    the detected core plus a `rim` px ring (pixels assigned to their nearest spot),
    so the faint halo / column trail below GROW is kept with its real values.
    npix / total / peak describe the detected core only."""
    low = r > GROW
    lab, n = ndimage.label(low, structure=STRUCT)
    if n == 0:
        return []
    peak = ndimage.maximum(r, lab, index=np.arange(1, n + 1))
    keep = np.nonzero(peak > SEED)[0] + 1
    core = np.where(np.isin(lab, keep), lab, 0)
    if rim > 0:
        d, (iy, ix) = ndimage.distance_transform_edt(core == 0, return_indices=True)
        grown = np.where(d <= rim, core[iy, ix], 0)
    else:
        grown = core
    objs = ndimage.find_objects(grown)
    spots = []
    H, W = r.shape
    for k in keep:
        sl = objs[k - 1]
        if sl is None or sl[0].start < EDGE or sl[1].start < EDGE or sl[0].stop > H - EDGE or sl[1].stop > W - EDGE:
            continue
        mc = core[sl] == k
        vc = r[sl][mc]
        yc, xc = np.nonzero(mc)
        cy, cx = int(round(np.average(yc, weights=vc))), int(round(np.average(xc, weights=vc)))
        m = grown[sl] == k
        yy, xx = np.nonzero(m)
        v = r[sl][m]
        spots.append(dict(y=sl[0].start + cy, x=sl[1].start + cx,
                          dy=(yy - cy).astype(np.int16), dx=(xx - cx).astype(np.int16),
                          val=v.astype(np.float32), npix=int(mc.sum()),
                          peak=float(vc.max()), total=float(vc.sum())))
    return spots


results = {}
for name, key in SETS.items():
    st = load_stack(key)
    base = np.median(st, axis=0)
    per_frame, all_spots = [], []
    for f in st:
        sp = find_spots(f - base, rim=RIM if name in BANK_SOURCE.values() else 0)
        per_frame.append(len(sp))
        all_spots += sp
    per_frame = np.array(per_frame)
    dens = np.zeros((GRID, GRID))
    for s in all_spots:
        dens[s["y"] * GRID // 2048, s["x"] * GRID // 2048] += 1
    results[name] = dict(per_frame=per_frame, spots=all_spots, density=dens, n_frames=len(st))
    tot = np.array([s["total"] for s in all_spots])
    npx = np.array([s["npix"] for s in all_spots])
    print(f"{name:13s} frames={len(st):2d} spots/frame mean={per_frame.mean():8.1f} "
          f"var/mean={per_frame.var(ddof=1) / max(per_frame.mean(), 1e-9):6.2f} "
          f"npix median={np.median(npx):.0f} p99={np.percentile(npx, 99):.0f} "
          f"total ADU median={np.median(tot):.0f} p99={np.percentile(tot, 99):.0f}")
    del st

# save banks for the two gamma sessions
for name in ["far", "close"]:
    sp = results[BANK_SOURCE[name]]["spots"]
    lens = np.array([len(s["val"]) for s in sp])
    starts = np.concatenate([[0], np.cumsum(lens)])
    np.savez_compressed(
        OUT / f"gamma_bank_{name}.npz",
        rate=results[name]["per_frame"].mean(), starts=starts,
        dy=np.concatenate([s["dy"] for s in sp]), dx=np.concatenate([s["dx"] for s in sp]),
        val=np.concatenate([s["val"] for s in sp]),
        density=results[name]["density"] + 1e-3,
        npix=np.array([s["npix"] for s in sp]), total=np.array([s["total"] for s in sp]),
        peak=np.array([s["peak"] for s in sp]))

with open(OUT / "summary.txt", "w") as fh:
    for name, r in results.items():
        tot = np.array([s["total"] for s in r["spots"]])
        npx = np.array([s["npix"] for s in r["spots"]])
        pk = np.array([s["peak"] for s in r["spots"]])
        fh.write(f"{name}: frames={r['n_frames']} spots/frame mean={r['per_frame'].mean():.1f} "
                 f"std={r['per_frame'].std(ddof=1):.1f} | npix median={np.median(npx):.0f} "
                 f"| peak median={np.median(pk):.0f} | total median={np.median(tot):.0f} "
                 f"p90={np.percentile(tot, 90):.0f} p99={np.percentile(tot, 99):.0f}\n")

# ---- model check: synthetic spot layer re-detected with the same algorithm
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_dark_current"))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("dcmodel", Path(__file__).resolve().parents[1] / "02_dark_current" / "model.py")
dcmodel = importlib.util.module_from_spec(spec); spec.loader.exec_module(dcmodel)
offset, sigma = dcmodel.load()
rng = np.random.default_rng(1)
check = {}
for name in ["far", "close"]:
    bank = model.load(name)
    syn = model.sample_with_dark(bank, offset, sigma, n=5, rng=rng)
    sp = [s for f in syn for s in find_spots(f - offset)]
    # Paste at the detected rate. The bank already holds spots that merged in the
    # real frames, so this conserves the total gamma ADU per frame (checked: within
    # ~2 %). Raising the rate to recover the detected *count* (tried first) adds
    # ~13 % too much gamma signal and too many bright composites.
    found = len(sp) / 5
    check[name] = sp
    real = results[name]["per_frame"].mean()
    print(f"model check {name}: paste rate {float(bank['rate']):.1f} -> re-detected {found:.1f}/frame "
          f"(real {real:.1f}; merging of overlapping spots hides {100 * (1 - found / real):.0f} %)")

# ---- figures
cols = {"far": "C0", "close": "C1", "justshutdown": "C2", "no_power": "C7"}
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for name, r in results.items():
    tot = np.array([s["total"] for s in r["spots"]])
    npx = np.array([s["npix"] for s in r["spots"]])
    pk = np.array([s["peak"] for s in r["spots"]])
    w = np.full(len(tot), 1 / r["n_frames"])
    ax[0, 0].hist(tot, bins=np.logspace(1, 5, 80), weights=w, histtype="step", color=cols[name], label=name)
    ax[0, 1].hist(npx, bins=np.arange(1, 60), weights=w, histtype="step", color=cols[name], label=name)
    ax[0, 2].hist(pk, bins=np.logspace(1, 4.6, 80), weights=w, histtype="step", color=cols[name], label=name)
    ax[1, 0].plot(r["per_frame"], "o-", color=cols[name], label=name)
for name in ["far", "close"]:
    tot = np.array([s["total"] for s in check[name]])
    ax[0, 0].hist(tot, bins=np.logspace(1, 5, 80), weights=np.full(len(tot), 1 / 5),
                  histtype="step", ls="--", color=cols[name], label=f"model {name}")
for a, t in zip(ax[0], ["spot total ADU (per frame)", "spot size (pixels)", "spot peak ADU"]):
    a.set_xscale("log" if "ADU" in t else "linear"); a.set_yscale("log"); a.set_title(t); a.legend(fontsize=8)
ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("frame index"); ax[1, 0].set_title("spots per 60 s frame"); ax[1, 0].legend(fontsize=8)
for a, name in zip(ax[1, 1:], ["far", "close"]):
    d = results[name]["density"] / results[name]["n_frames"]
    im = a.imshow(d, origin="lower", cmap="viridis", extent=[0, 2048, 0, 2048])
    a.set_title(f"spot density, {name} (spots / 64x64 px cell / frame)"); plt.colorbar(im, ax=a)
fig.tight_layout(); fig.savefig(FIG / "gamma_distribution.png", dpi=120)

# example spot cut-outs
fig, ax = plt.subplots(3, 8, figsize=(16, 6.5))
rng = np.random.default_rng(3)
for row, name in enumerate(["far", "close", "far"]):
    sp = results[name]["spots"]
    if row == 2:  # largest spots
        idx = np.argsort([s["total"] for s in sp])[-8:]
    else:
        idx = rng.choice(len(sp), 8, replace=False)
    for a, i in zip(ax[row], idx):
        s = sp[i]; P = 12
        img = np.zeros((2 * P + 1, 2 * P + 1))
        ok = (np.abs(s["dy"]) <= P) & (np.abs(s["dx"]) <= P)
        img[s["dy"][ok] + P, s["dx"][ok] + P] = s["val"][ok]
        a.imshow(img, origin="lower", cmap="inferno"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{name} {s['total']:.0f} ADU", fontsize=8)
ax[2, 0].set_ylabel("largest")
fig.tight_layout(); fig.savefig(FIG / "gamma_spot_examples.png", dpi=110)
print("figures ->", FIG)
