"""Step 3: validation gate on real sample images (NI_03_07, far position).

For each sample (Cd_edge = tilted Cd L/D sheet + Al/steel/Zn plates, 30 x 60 s;
PE_Steps, 60 x 60 s):
  1. reference T from the real stack (gamma spots masked), median filtered 9 px:
     used as the object for the simulation, so real T levels, scatter background
     and shapes are included (edges are excluded from the statistics below);
  2. simulate the same number of object frames and 60 OB frames with the forward
     model (z = 0: the reference T is already blurred);
  3. identical pipeline on real and simulated stacks:
     - residual of a 10-frame sum against the mean of the other frames (gamma
       spots masked), per T level, away from edges: robust sd, variance, tails;
     - noise power spectrum per T level;
     - gamma spots per frame (same detector as 03, on frame - per-pixel median);
     - T from 10-frame sums (naive) and from 10-frame medians vs the reference T.

Run from the repo root:  python validation/validate_samples.py
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "extracted-noise-distribution"))
sys.path.insert(0, str(REPO / "forward_model"))
from common import load_stack, masked_mean_var  # noqa: E402
from forward import ForwardModel  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
SAMPLES = {"Cd_edge": "cd_edge", "PE_Steps": "pe_steps"}
T_BINS = [(0.06, 0.20, "Cd-like"), (0.45, 0.80, "medium"), (0.80, 0.93, "weak"), (0.93, 1.10, "open")]
FIELD = (slice(340, 1640), slice(360, 1670))
N_OB = 60
SR = 2.48


def spots_per_frame(stack):
    base = np.median(stack, axis=0)
    out = []
    for f in stack:
        r = f - base
        lab, n = ndimage.label(r > 3 * SR, structure=np.ones((3, 3), bool))
        if n == 0:
            out.append(0); continue
        pk = ndimage.maximum(r, lab, np.arange(1, n + 1))
        out.append(int((pk > 8 * SR).sum()))
    return np.array(out)


def analyse(obj, ob, off, Tref, flat):
    """Same pipeline for real and simulated stacks. Returns per-bin stats and maps."""
    n = len(obj)
    res = obj[:10].sum(0) - 10 * masked_mean_var(obj[10:])[0]
    ob_m = masked_mean_var(ob)[0] - off
    T_naive = (obj[:10].sum(0) - 10 * off) / np.maximum(ob[:10].sum(0) - 10 * off, 1)
    T_med = (np.median(obj[:10], 0) - off) / np.maximum(np.median(ob[:10], 0) - off, 1)
    stats = {}
    fr = np.hypot(np.fft.fftfreq(128)[:, None], np.fft.fftfreq(128)[None, :])
    edges = np.arange(0, 0.71, 0.05)
    for lo, hi, name in T_BINS:
        sel = flat & (Tref >= lo) & (Tref < hi)
        if sel.sum() < 2000:
            continue
        r = res[sel]
        med = np.median(r); sd = 1.4826 * np.median(np.abs(r - med))
        # NPS on 128x128 tiles fully inside the selection
        P, cnt = 0, 0
        for y in range(FIELD[0].start, FIELD[0].stop - 128, 64):
            for x in range(FIELD[1].start, FIELD[1].stop - 128, 64):
                if sel[y:y + 128, x:x + 128].all():
                    t = res[y:y + 128, x:x + 128]; t = np.clip(t - np.median(t), -5 * sd, 5 * sd)
                    P = P + np.abs(np.fft.fft2(t - t.mean())) ** 2 / t.size; cnt += 1
        prof = (np.array([P[(fr >= a) & (fr < b)].mean() for a, b in zip(edges[:-1], edges[1:])]) / cnt
                if cnt else None)
        stats[name] = dict(n=int(sel.sum()), level=float(np.median(ob_m[sel] * Tref[sel])) * 10, sd=float(sd),
                           tail5=float(np.mean(r - med > 5 * sd)), tail20=float(np.mean(r - med > 20 * sd)),
                           neg5=float(np.mean(r - med < -5 * sd)), nps=prof, tiles=cnt,
                           T_ref=float(np.mean(Tref[sel])), T_naive=float(np.mean(T_naive[sel])),
                           T_median=float(np.mean(T_med[sel])),
                           T_naive_sd=float(1.4826 * np.median(np.abs(T_naive[sel] - np.median(T_naive[sel])))))
    return stats, res, T_naive


fm = ForwardModel()
off = fm.offset
ob_real = load_stack("ob_far")[:N_OB]
lines = []
results = {}
for name, key in SAMPLES.items():
    t0 = time.time()
    obj_real = load_stack(key)
    n = len(obj_real)
    ob_mean = masked_mean_var(ob_real)[0] - off
    obj_mean = masked_mean_var(obj_real)[0] - off
    Tref = ndimage.median_filter(obj_mean / np.maximum(ob_mean, 1), size=9)
    inside = np.zeros_like(Tref, bool); inside[FIELD] = True
    grad = ndimage.gaussian_gradient_magnitude(Tref, 2)
    flat = inside & (ndimage.maximum_filter(grad, 15) < 0.01)
    # simulate: object (n frames) and OB (N_OB frames), full frame, z = 0
    Tsim = np.where(inside | (ob_mean > 0.3 * np.percentile(ob_mean, 99)), np.clip(Tref, 0, 1.5), 1.0).astype(np.float32)
    sim_obj = fm.simulate(Tsim, z_cm=0.0, n_frames=n, y0=0, x0=0, rng=11, return_frames=True)["noisy"]
    sim_ob = fm.simulate(np.ones_like(Tsim), z_cm=0.0, n_frames=N_OB, y0=0, x0=0, rng=12, return_frames=True)["noisy"]
    st_real, res_real, Tn_real = analyse(obj_real, ob_real, off, Tref, flat)
    st_sim, res_sim, Tn_sim = analyse(sim_obj, sim_ob, off, Tref, flat)
    sp_real = spots_per_frame(obj_real[:, FIELD[0], FIELD[1]])
    sp_sim = spots_per_frame(sim_obj[:, FIELD[0], FIELD[1]])
    cd = flat & (Tref < 0.2)
    results[name] = dict(st_real=st_real, st_sim=st_sim, res_real=res_real, res_sim=res_sim,
                         Tn_real=Tn_real, Tn_sim=Tn_sim, Tref=Tref)
    lines.append(f"== {name}: {n} x 60 s object frames, {N_OB} OB frames ({time.time() - t0:.0f} s)")
    lines.append(f"   gamma spots per frame in the beam field: real {sp_real.mean():.0f} ± {sp_real.std():.0f}, "
                 f"simulated {sp_sim.mean():.0f} ± {sp_sim.std():.0f}")
    for b in st_real:
        r, s = st_real[b], st_sim.get(b)
        if s is None:
            continue
        lines.append(f"   {b:8s} T≈{r['T_ref']:.3f} ({r['n']} px): 10-frame residual sd real {r['sd']:6.2f} / sim {s['sd']:6.2f} ADU | "
                     f">5sd {100 * r['tail5']:.2f}/{100 * s['tail5']:.2f} % | >20sd {100 * r['tail20']:.3f}/{100 * s['tail20']:.3f} % | "
                     f"<-5sd {100 * r['neg5']:.3f}/{100 * s['neg5']:.3f} %")
        lines.append(f"   {'':8s} T naive (10 sums) real {r['T_naive']:.4f} / sim {s['T_naive']:.4f} | "
                     f"T median-of-10 real {r['T_median']:.4f} / sim {s['T_median']:.4f} | "
                     f"pixel sd of naive T real {r['T_naive_sd']:.4f} / sim {s['T_naive_sd']:.4f}")
    del obj_real, sim_obj, sim_ob
txt = "\n".join(lines); print(txt)
(OUT / "validate_samples.txt").write_text(txt + "\n")

# figures
for name, R in results.items():
    bins = [b for b in R["st_real"] if b in R["st_sim"]]
    fig, ax = plt.subplots(2, 3, figsize=(21, 12))
    ax[0, 0].imshow(R["Tref"], origin="lower", cmap="gray", vmin=0, vmax=1.15); ax[0, 0].set_title(f"{name}: reference T (real, 9 px median)")
    lo, hi = np.percentile(R["res_real"][FIELD], [1, 99])
    for a, k, t in ((ax[0, 1], "res_real", "REAL"), (ax[0, 2], "res_sim", "SIMULATED")):
        a.imshow(R[k][700:1000, 600:900], origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=[600, 900, 700, 1000])
        a.set_title(f"{t}: 10 × 60 s residual (zoom)")
    f = np.arange(0.025, 0.7, 0.05)
    for j, b in enumerate(bins):
        if R["st_real"][b]["nps"] is not None and R["st_sim"][b]["nps"] is not None:
            ax[1, 0].semilogy(f, R["st_real"][b]["nps"], "o-", color=f"C{j}", label=f"{b} real")
            ax[1, 0].semilogy(f, R["st_sim"][b]["nps"], "--", color=f"C{j}", label=f"{b} sim")
    ax[1, 0].set_title("noise power spectrum per T level"); ax[1, 0].set_xlabel("cycles/px"); ax[1, 0].legend(fontsize=7)
    x = np.arange(len(bins))
    ax[1, 1].bar(x - 0.2, [R["st_real"][b]["sd"] for b in bins], 0.4, label="real")
    ax[1, 1].bar(x + 0.2, [R["st_sim"][b]["sd"] for b in bins], 0.4, label="simulated")
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels([f"{b}\nT≈{R['st_real'][b]['T_ref']:.2f}" for b in bins])
    ax[1, 1].set_ylabel("robust sd of 10-frame residual (ADU)"); ax[1, 1].legend(); ax[1, 1].set_title("noise vs T level")
    for k, ls, t in (("Tn_real", "-", "real"), ("Tn_sim", "--", "sim")):
        sel = (R["Tref"] > 0.05) & (R["Tref"] < 1.1)
        h, e = np.histogram((R[k] - R["Tref"])[sel], bins=np.linspace(-0.4, 1.0, 200), density=True)
        ax[1, 2].semilogy(0.5 * (e[1:] + e[:-1]), h, ls, label=t)
    ax[1, 2].set_title("naive T (10 sums) − reference T, all pixels"); ax[1, 2].legend()
    fig.tight_layout(); fig.savefig(FIG / f"validate_{name}.png", dpi=80)
print("figures ->", FIG)
