"""Step 1.1: open-beam (neutron) distribution, per pixel.

Sets: far = NI_03_07 OB (60 x 60 s), close = NI_12_08 OB_vacuum (20 x 60 s).
Dark offset per session = per-pixel median of that session's shutter-closed
stack (the median removes gamma spots). Read-noise map from 02_dark_current.

1. Per-pixel mean / variance maps, gamma spots clipped (5 robust sigma, positive).
2. Variance vs mean over in-beam pixels -> slope c (ADU per count), intercept.
3. Per-pixel histograms pooled over pixels of similar mean (raw, no clipping),
   real vs model = dark + c*Poisson(lam) [+ gamma layer from 03].
4. Spatial autocorrelation of (frame - per-pixel mean), real vs model.

Run from the repo root:  python extracted-noise-distribution/01_open_beam/measure.py
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import load_stack, out_dirs, masked_mean_var, autocorr2d  # noqa: E402


def _mod(sub):
    spec = importlib.util.spec_from_file_location(f"m_{sub}", ROOT / sub / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


obm, dcm, gm = _mod("01_open_beam"), _mod("02_dark_current"), _mod("03_dc_with_beam_gamma")
FIG, OUT = out_dirs(__file__)
_, SIGMA = dcm.load()
SESS = {"far": ("ob_far", "dcbeam_far"), "close": ("ob_close", "dcbeam_close")}
C = slice(768, 1280)   # 512x512 central crop for model synthesis / autocorr
C_SMOOTH = 24          # px, smoothing of the slope map c(x, y)
rng = np.random.default_rng(0)
summary = {}

for name, (ob_key, dc_key) in SESS.items():
    offset = np.median(load_stack(dc_key), axis=0)
    ob = load_stack(ob_key)
    n = len(ob)
    raw_mean = ob.mean(0) - offset
    raw_var = ob.var(0, ddof=1)
    mean, var, keep = masked_mean_var(ob)
    mu = mean - offset
    clipped = 1 - keep.mean()

    # ---- 2. variance vs mean (in-beam pixels, binned by mean)
    inbeam = mu > 0.25 * np.percentile(mu, 99)
    m_in, v_in = mu[inbeam], var[inbeam]
    edges = np.linspace(np.percentile(m_in, 1), np.percentile(m_in, 99.5), 40)
    idx = np.digitize(m_in, edges)
    bm, bv, bc = [], [], []
    for k in range(1, len(edges)):
        s = idx == k
        if s.sum() > 500:
            bm.append(np.median(m_in[s])); bv.append(np.median(v_in[s])); bc.append(s.sum())
    bm, bv, bc = map(np.array, (bm, bv, bc))
    # median of a chi2-ish distribution is biased low; use mean of clipped var instead
    bv_mean = np.array([v_in[idx == k].mean() for k in range(1, len(edges)) if (idx == k).sum() > 500])
    c, b = np.polyfit(bm, bv_mean, 1, w=np.sqrt(bc))

    # global slope does not fit: c falls with radius (optics). Per-pixel slope map
    # c(x,y) = smooth(var - sigma_read^2) / smooth(mean), inside the beam only.
    from scipy.ndimage import gaussian_filter
    m_b = mu > 0.5 * np.percentile(mu, 99)
    num = gaussian_filter(np.where(m_b, var - SIGMA ** 2, 0), C_SMOOTH)
    den = gaussian_filter(np.where(m_b, mu, 0), C_SMOOTH)
    wgt = gaussian_filter(m_b.astype(np.float32), C_SMOOTH)
    c_map = np.where(wgt > 0.2, num / np.maximum(den, 1e-6), np.nan)
    c_map = np.where(np.isfinite(c_map), c_map, np.nanmedian(c_map)).astype(np.float32)

    # frame-to-frame beam fluctuation (common to all pixels), in-beam region
    fm = (ob[:, m_b] - offset[m_b]).mean(1)
    frame_rel_std = float(np.sqrt(max(fm.var(ddof=1) - (var[m_b].mean() * 5 / m_b.sum()), 0)) / fm.mean())

    lam = np.clip(mu, 0, None) / c_map
    np.savez_compressed(OUT / f"ob_model_{name}.npz", lam=lam.astype(np.float32), c_map=c_map,
                        c_global=c, intercept=b, frame_rel_std=frame_rel_std,
                        mu=mu.astype(np.float32), var=var, offset=offset)
    pred_var_global = c * np.clip(mu, 0, None) + SIGMA ** 2
    pred_var = c_map * np.clip(mu, 0, None) + SIGMA ** 2 + (frame_rel_std * mu) ** 2
    ratio_global = var / pred_var_global
    ratio = var / pred_var

    summary[name] = {
        "frames": n,
        "centre net mean (ADU)": float(np.median(mu[924:1124, 924:1124])),
        "max net mean (ADU, p99.9)": float(np.percentile(mu, 99.9)),
        "masked fraction (gamma spots + 2 px rim)": float(clipped),
        "global slope c (ADU^2/ADU)": float(c),
        "global intercept (ADU^2)": float(b),
        "read var from dark (ADU^2)": float(np.median(SIGMA ** 2)),
        "c(x,y) centre / p5 / p95 in beam": (round(float(np.median(c_map[924:1124, 924:1124])), 3),
                                             *np.percentile(c_map[m_b], [5, 95]).round(3)),
        "frame-to-frame beam fluctuation (rel std)": round(frame_rel_std, 4),
        "centre counts lam per 60 s": float(np.median(lam[924:1124, 924:1124])),
        "var/pred ratio in beam, global c, p5/p50/p95": tuple(np.percentile(gaussian_filter(ratio_global, 16)[m_b], [5, 50, 95]).round(3)),
        "var/pred ratio in beam, c(x,y), p5/p50/p95": tuple(np.percentile(gaussian_filter(ratio, 16)[m_b], [5, 50, 95]).round(3)),
        "raw var / clipped var in beam, median": float(np.median(raw_var[inbeam] / var[inbeam])),
    }

    # ---- 3 + 4. model synthesis on the central crop
    lam_c, off_c, sig_c, mu_c = lam[C, C], offset[C, C], SIGMA[C, C], mu[C, C]
    bank = gm.load(name)
    rate_crop = float(bank["rate"]) * lam_c.size / 2048 ** 2
    dark = dcm.sample(off_c, sig_c, n=n, rng=rng)
    neut = obm.sample(lam_c, c_map[C, C], n=n, rng=rng, frame_rel_std=frame_rel_std)
    dark_gam = gm.sample_with_dark(bank, off_c, sig_c, n=n, rng=rng)
    syn_ng = dark + neut                 # model without gammas
    syn = dark_gam + neut                # full model (no double read noise under spots)
    real = ob[:, C, C]

    res_real = real - real.mean(0)
    res_syn = syn - syn.mean(0)
    res_syn_ng = syn_ng - syn_ng.mean(0)
    clip_ac = 8 * np.sqrt(np.median(pred_var))
    ac_real = autocorr2d(res_real, clip=clip_ac)
    ac_syn = autocorr2d(res_syn, clip=clip_ac)
    summary[name]["autocorr NN real (x, y)"] = (round(float(ac_real[7, 8]), 3), round(float(ac_real[8, 7]), 3))
    summary[name]["autocorr NN model (x, y)"] = (round(float(ac_syn[7, 8]), 3), round(float(ac_syn[8, 7]), 3))
    # variance of 2x2 / 4x4 binned residuals relative to independent pixels
    for bsz in (2, 4):
        def binvar(r):
            h, w = r.shape[1] // bsz * bsz, r.shape[2] // bsz * bsz
            rr = np.where(r > clip_ac, 0, r)[:, :h, :w]
            s = rr.reshape(len(r), h // bsz, bsz, w // bsz, bsz).sum((2, 4))
            return s.var() / (bsz * bsz * np.where(rr > clip_ac, 0, rr).var())
        summary[name][f"{bsz}x{bsz} binned var / independent, real"] = round(float(binvar(res_real)), 3)
        summary[name][f"{bsz}x{bsz} binned var / independent, model"] = round(float(binvar(res_syn)), 3)

    # ---- figures
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    vmax = np.percentile(mu, 99.5)
    im = ax[0, 0].imshow(mu, origin="lower", cmap="gray", vmin=0, vmax=vmax)
    ax[0, 0].set_title(f"{name}: per-pixel mean above dark (ADU), {n} frames"); plt.colorbar(im, ax=ax[0, 0])
    im = ax[0, 1].imshow(var, origin="lower", cmap="magma", vmin=0, vmax=np.percentile(var, 99.5))
    ax[0, 1].set_title("per-pixel variance, gamma spots masked (ADU²)"); plt.colorbar(im, ax=ax[0, 1])
    im = ax[0, 2].imshow(np.where(m_b, c_map, np.nan), origin="lower", cmap="viridis")
    ax[0, 2].set_title("slope map c(x,y) (ADU per count), in beam"); plt.colorbar(im, ax=ax[0, 2])

    sub = np.random.default_rng(1).choice(m_in.size, 200000, replace=False)
    ax[1, 0].plot(m_in[sub], v_in[sub], ",", alpha=0.3, color="0.6")
    ax[1, 0].plot(bm, bv_mean, "o", color="C0", label="binned mean (clipped)")
    raw_b = [raw_var[inbeam][idx == k].mean() for k in range(1, len(edges)) if (idx == k).sum() > 500]
    ax[1, 0].plot(bm, raw_b, "s", color="C3", label="binned mean (raw, with gammas)")
    xx = np.linspace(0, bm.max() * 1.05, 50)
    ax[1, 0].plot(xx, c * xx + b, "k-", label=f"fit: {c:.3f}·mean + {b:.1f}")
    ax[1, 0].set_ylim(0, max(np.max(raw_b), np.max(bv_mean)) * 1.2)
    ax[1, 0].set_xlabel("per-pixel mean above dark (ADU)"); ax[1, 0].set_ylabel("per-pixel variance (ADU²)")
    ax[1, 0].legend(fontsize=8); ax[1, 0].set_title("variance vs mean (each grey dot = one pixel)")

    # pooled per-pixel histograms at three beam levels (crop)
    lv = np.percentile(mu_c, [10, 50, 90])
    bins = np.arange(-60, 301, 2)
    cc = 0.5 * (bins[1:] + bins[:-1])
    for j, L in enumerate(lv):
        sel = np.abs(mu_c - L) < 2.0
        for r, ls, lab in [(res_real, "-", "real"), (res_syn, "--", "model + γ"), (res_syn_ng, ":", "model, no γ")]:
            h, _ = np.histogram(r[:, sel], bins=bins, density=True)
            ax[1, 1].semilogy(cc, h, ls, color=f"C{j}", label=f"{lab}, mean≈{L:.0f}" if True else None)
    ax[1, 1].set_xlabel("frame − per-pixel mean (ADU)"); ax[1, 1].set_title("per-pixel distribution, pooled over pixels of equal mean")
    ax[1, 1].set_ylim(1e-7, 0.2); ax[1, 1].legend(fontsize=6, ncol=3)

    ax[1, 2].plot(np.arange(-7, 8), ac_real[7], "o-", label="real, x")
    ax[1, 2].plot(np.arange(-7, 8), ac_real[:, 7], "o-", label="real, y")
    ax[1, 2].plot(np.arange(-7, 8), ac_syn[7], "k--", label="model (Poisson per pixel)")
    ax[1, 2].set_ylim(-0.05, 0.5); ax[1, 2].set_xlabel("lag (px)"); ax[1, 2].legend(fontsize=8)
    ax[1, 2].set_title("autocorrelation of frame − mean (gammas masked); lag 0 = 1")
    fig.tight_layout(); fig.savefig(FIG / f"ob_distribution_{name}.png", dpi=110)

    # example: one real vs one model frame (crop), same window
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    lo, hi = np.percentile(real[0] - off_c, [1, 99.5])
    for a, img, t in [(ax[0], real[0] - off_c, "real frame − dark"),
                      (ax[1], syn[0] - off_c, "model frame − dark (Poisson + γ)"),
                      (ax[2], mu_c, "per-pixel mean (target)")]:
        im = a.imshow(img[:200, :200], origin="lower", cmap="gray", vmin=lo, vmax=hi); a.set_title(f"{name}: {t}")
        plt.colorbar(im, ax=a)
    fig.tight_layout(); fig.savefig(FIG / f"ob_frames_{name}.png", dpi=110)

    # ratio maps: global c vs c(x,y)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
    for a, rr, t in [(ax[0], ratio_global, "global c"), (ax[1], ratio, "c(x,y) + frame fluctuation")]:
        im = a.imshow(np.where(m_b, gaussian_filter(rr, 16), np.nan), origin="lower", cmap="RdBu_r", vmin=0.7, vmax=1.3)
        a.set_title(f"{name}: measured var / predicted var, {t}"); plt.colorbar(im, ax=a)
    fig.tight_layout(); fig.savefig(FIG / f"ob_var_ratio_{name}.png", dpi=110)
    del ob, dark, neut, dark_gam, syn, syn_ng

with open(OUT / "summary.txt", "w") as fh:
    for name, s in summary.items():
        print(f"== {name}"); fh.write(f"== {name}\n")
        for k, v in s.items():
            print(f"  {k}: {v}"); fh.write(f"  {k}: {v}\n")
print("figures ->", FIG)
