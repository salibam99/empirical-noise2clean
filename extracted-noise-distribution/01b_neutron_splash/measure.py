"""Step 1b: neutron splash model (two-stage compound Poisson) for the open beam.

On OB residuals (frame - per-pixel mean, gamma spots + rims masked):
1. Neutron noise power spectrum (NPS, read noise removed). Its flat
   high-frequency floor = white photo-electron noise -> c_w (ADU per e-).
   The smooth part above the floor -> splash PSF p (zero phase, sum 1).
2. v(x, y) from the slope map of 01: c(x, y) = c_w + v (c_ref - c_w).
3. Brightness per neutron A ~ Gamma(k, theta), (k+1) theta fixed by the
   variance; k fitted by forward simulation on skewness and left tail of
   binned residuals (dark and gammas simulated too, same pipeline both sides).
4. Checks real vs model (and vs the per-pixel model of 01).

Needs the outputs of 02, 03 and 01 (run those first).
Run from the repo root:  python extracted-noise-distribution/01b_neutron_splash/measure.py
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
from common import load_stack, out_dirs, masked_mean_var  # noqa: E402


def _mod(sub):
    spec = importlib.util.spec_from_file_location(f"m_{sub}", ROOT / sub / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


spm, obm, dcm, gm = (_mod(s) for s in ("01b_neutron_splash", "01_open_beam",
                                        "02_dark_current", "03_dc_with_beam_gamma"))
FIG, OUT = out_dirs(__file__)
_, SIGMA = dcm.load()
L = 16                     # autocovariance half-window for the PSF (px)
KHALF = 12                 # PSF half-size kept (px)
FLOOR_BAND = (0.40, 0.65)  # radial frequency band (cycles/px) for the white floor
K_GRID = [0.25, 0.5, 1, 2, 4, 8, 32, 1000]
# k is only weakly constrained (fit scores flat for k >= 1, near simulation noise);
# same scintillator at both positions -> one shared value, the far optimum (60 frames)
K_USE = 4
BINS = (1, 2, 4, 8)
CENTRE = (slice(768, 1280), slice(768, 1280))
EDGE = {"far": (slice(896, 1152), slice(1350, 1606)), "close": (slice(968, 1224), slice(1200, 1456))}
SESS = {"far": "ob_far", "close": "ob_close"}


def residuals(stack, mean):
    """frame - per-pixel mean - per-frame common offset (beam fluctuation)."""
    r = stack - mean[None]
    return r - np.median(r, axis=(1, 2), keepdims=True)


def nps(r, keep, read_var):
    """Neutron NPS (ADU^2 per frequency bin; mean over bins = variance)."""
    n = len(r)
    P = 0
    for ri, ki in zip(r, keep):
        x = np.where(ki, ri - ri[ki].mean(), 0.0)
        P = P + np.abs(np.fft.fft2(x)) ** 2 / ki.sum()
    return P / n * n / (n - 1) - read_var


def radial_freq(shape):
    fy = np.fft.fftfreq(shape[0])[:, None]; fx = np.fft.fftfreq(shape[1])[None, :]
    return np.hypot(fy, fx)


def radial_profile(P, edges=np.arange(0, 0.71, 0.025)):
    fr = radial_freq(P.shape)
    return 0.5 * (edges[1:] + edges[:-1]), np.array([P[(fr >= a) & (fr < b)].mean() for a, b in zip(edges[:-1], edges[1:])])


def split_nps(P):
    """White floor (median over the high-frequency band) and smooth autocov window."""
    fr = radial_freq(P.shape)
    floor = float(np.median(P[(fr > FLOOR_BAND[0]) & (fr < FLOOR_BAND[1])]))
    Cs = np.fft.fftshift(np.real(np.fft.ifft2(np.clip(P - floor, 0, None))))
    c0, c1 = Cs.shape[0] // 2, Cs.shape[1] // 2
    return floor, Cs[c0 - L:c0 + L + 1, c1 - L:c1 + L + 1]


def kernel_from_autocov(Cn):
    """Zero-phase kernel with |K^|^2 ∝ FT(Cn) (tapered window), sum K = 1."""
    h = Cn.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    rr = np.hypot(yy, xx)
    taper = np.where(rr <= h / 2, 1.0, np.where(rr >= h, 0.0, np.cos(np.pi / 2 * (rr - h / 2) / (h / 2)) ** 2))
    G = 64
    pad = np.zeros((G, G)); pad[G // 2 - h:G // 2 + h + 1, G // 2 - h:G // 2 + h + 1] = Cn * taper
    P = np.clip(np.real(np.fft.fft2(np.fft.ifftshift(pad))), 0, None)
    K = np.real(np.fft.fftshift(np.fft.ifft2(np.sqrt(P / P[0, 0]))))
    K = K[G // 2 - KHALF:G // 2 + KHALF + 1, G // 2 - KHALF:G // 2 + KHALF + 1]
    return K / K.sum()


def masked_autocov(r, keep, half=L):
    H, W = r.shape[1:]
    s = (2 * H, 2 * W)
    num = den = 0
    for ri, mi in zip(r, keep):
        x = np.where(mi, ri - ri[mi].mean(), 0.0)
        F = np.fft.rfft2(x, s=s); num = num + np.fft.irfft2(F * np.conj(F), s=s)
        Fm = np.fft.rfft2(mi.astype(float), s=s); den = den + np.fft.irfft2(Fm * np.conj(Fm), s=s)
    C = np.fft.fftshift(num / np.maximum(den, 1))
    c0, c1 = C.shape[0] // 2, C.shape[1] // 2
    return C[c0 - half:c0 + half + 1, c1 - half:c1 + half + 1]


def binned(r, b):
    if b == 1:
        return r
    n, H, W = r.shape
    return r[:, :H // b * b, :W // b * b].reshape(n, H // b, b, W // b, b).sum((2, 4))


def clipped_skew(x, ns=4.0):
    x = x.ravel()
    med = np.median(x); s = 1.4826 * np.median(np.abs(x - med))
    x = x[np.abs(x - med) < ns * s]
    x = x - x.mean()
    return float((x ** 3).mean() / (x ** 2).mean() ** 1.5)


def left_tail(x):
    """(median - q0.1%) / (median - q15.9%): 3.09 for a Gaussian, smaller for
    positive skew. Uses only the low side, which gamma spots cannot reach."""
    q = np.quantile(x.ravel(), [0.001, 0.159, 0.5])
    return float((q[2] - q[0]) / (q[2] - q[1]))


def params_for_k(base, k):
    theta = base["R_c"] / (k + 1)
    rate = base["mu"] / (base["v"] * k * theta)
    return dict(base, k=k, theta=theta, rate=rate)


def simulate(p, n, rng, sl, bank):
    neut = spm.sample_from(p, n=n, rng=rng, sl=sl)
    shape = neut.shape[1:]
    return neut + gm.sample_with_dark(bank, np.zeros(shape, np.float32), SIGMA[sl], n=n, rng=rng,
                                      use_density=False, quantize=False)


def prep(stack):
    mm, _, keep = masked_mean_var(stack)
    return residuals(stack, mm), keep


summary, results = {}, {}
for name, key in SESS.items():
    rng = np.random.default_rng(0)
    ob01 = np.load(ROOT / "01_open_beam" / "output" / f"ob_model_{name}.npz")
    mu, offset, c_map = ob01["mu"], ob01["offset"], ob01["c_map"]
    frs = float(ob01["frame_rel_std"])
    ob = load_stack(key) - offset[None]
    n = len(ob)

    # ---- 1. NPS: white floor and smooth splash part (centre and edge crop)
    part = {}
    for tag, sl in (("centre", CENTRE), ("edge", EDGE[name])):
        r, keep = prep(ob[(slice(None),) + sl])
        P = nps(r, keep, float(np.mean(SIGMA[sl] ** 2)))
        floor, Cs = split_nps(P)
        m_sl = float(np.mean(mu[sl]))
        part[tag] = dict(r=r, keep=keep, P=P, floor=floor, Cs=Cs, psf=kernel_from_autocov(Cs),
                         mu=m_sl, c_w=floor / m_sl, var=float(P.mean()))
    cen = part["centre"]
    c_w, psf = cen["c_w"], cen["psf"]
    sum_p2 = float((psf ** 2).sum())
    c_ref = float(np.median(c_map[924:1124, 924:1124]))
    v = np.clip((c_map - c_w) / (c_ref - c_w), 0.05, None).astype(np.float32)
    R_c = (c_ref - c_w) / sum_p2          # E[A^2]/E[A] at the centre (ADU)
    base = dict(mu=mu, v=v, psf=psf, c_w=c_w, R_c=R_c, frame_rel_std=frs)

    # ---- 2. fit k (centre crop)
    real_c, keep_c = cen["r"], cen["keep"]
    sk_real = {b: clipped_skew(binned(real_c, b)) for b in BINS}
    lt_real = {b: left_tail(binned(real_c, b)) for b in BINS}
    bank = gm.load(name)
    nsim = min(n, 30)
    sk_sim, lt_sim = {}, {}
    for k in K_GRID:
        rs, _ = prep(simulate(params_for_k(base, k), nsim, rng, CENTRE, bank))
        sk_sim[k] = {b: clipped_skew(binned(rs, b)) for b in BINS}
        lt_sim[k] = {b: left_tail(binned(rs, b)) for b in BINS}
    score = {k: sum(((lt_sim[k][b] - lt_real[b]) / 0.05) ** 2 + ((sk_sim[k][b] - sk_real[b]) / 0.05) ** 2
                    for b in BINS) for k in K_GRID}
    k_best = min(score, key=score.get)
    best = params_for_k(base, K_USE)
    np.savez_compressed(OUT / f"splash_model_{name}.npz", rate=best["rate"].astype(np.float32), v=v, psf=psf,
                        k=K_USE, k_best_fit=k_best, theta=best["theta"], c_w=c_w, R_c=R_c, frame_rel_std=frs, c_ref=c_ref)

    # ---- 3. checks with the best model (centre crop, same n as real)
    rs, keep_s = prep(simulate(best, n, rng, CENTRE, bank))
    lam_c = obm.load(name)["lam"][CENTRE]
    old = (obm.sample(lam_c, c_map[CENTRE], n=n, rng=rng, frame_rel_std=frs)
           + gm.sample_with_dark(bank, np.zeros_like(lam_c), SIGMA[CENTRE], n=n, rng=rng,
                                 use_density=False, quantize=False))
    ro, keep_o = prep(old)
    rd = float(np.mean(SIGMA[CENTRE] ** 2))
    ac, prof, bvar, pvar = {}, {}, {}, {}
    for tag, rr, kk in (("real", real_c, keep_c), ("splash", rs, keep_s), ("per-pixel", ro, keep_o)):
        C = masked_autocov(rr, kk)
        ac[tag] = C / C[L, L]
        prof[tag] = radial_profile(nps(rr, kk, rd))
        z = np.where(kk, rr, 0)
        pvar[tag] = float(z[kk].var())
        bvar[tag] = [float(binned(z, b).var() / (b * b * z.var())) for b in BINS]

    lam_n = float(np.median(best["rate"][924:1124, 924:1124]))
    summary[name] = {
        "frames": n,
        "white floor c_w (ADU per photo-electron), centre / edge crop": (round(c_w, 3), round(part["edge"]["c_w"], 3)),
        "white fraction of neutron variance, centre": round(cen["floor"] / cen["var"], 3),
        "PSF effective area 1/sum(p^2) (px)": round(1 / sum_p2, 1),
        "splash autocorr at 1 px (smooth part), centre / edge": (round(float(cen["Cs"][L, L + 1] / cen["Cs"][L, L]), 3),
                                                                 round(float(part["edge"]["Cs"][L, L + 1] / part["edge"]["Cs"][L, L]), 3)),
        "c_ref (var/mean at centre)": round(c_ref, 3),
        "E[A^2]/E[A] at centre (ADU)": round(R_c, 1),
        "real skew per bin size": {b: round(sk_real[b], 3) for b in BINS},
        "real left tail per bin size (Gaussian 3.09)": {b: round(lt_real[b], 3) for b in BINS},
        "sim skew per k": {k: {b: round(sk_sim[k][b], 3) for b in BINS} for k in K_GRID},
        "sim left tail per k": {k: {b: round(lt_sim[k][b], 3) for b in BINS} for k in K_GRID},
        "fit score per k": {k: round(score[k], 1) for k in K_GRID},
        "best k (this session's fit)": k_best,
        "k used (shared)": K_USE,
        "theta (ADU)": round(best["theta"], 2),
        "mean ADU per neutron E[A] at centre": round(K_USE * best["theta"], 1),
        "mean photo-electrons per neutron at centre": round(K_USE * best["theta"] / c_w, 1),
        "neutrons per pixel per 60 s at centre": round(lam_n, 2),
        "pixel variance (masked) real / splash / per-pixel": (round(pvar["real"], 1), round(pvar["splash"], 1), round(pvar["per-pixel"], 1)),
        "binned var / independent (b=1,2,4,8) real": [round(x, 2) for x in bvar["real"]],
        "binned var / independent (b=1,2,4,8) splash": [round(x, 2) for x in bvar["splash"]],
        "binned var / independent (b=1,2,4,8) per-pixel": [round(x, 2) for x in bvar["per-pixel"]],
    }
    results[name] = dict(part=part, ac=ac, prof=prof, bvar=bvar, real=real_c, splash=rs, old=ro,
                         sk_real=sk_real, sk_sim=sk_sim, lt_real=lt_real, lt_sim=lt_sim, k_best=k_best)
    del ob

with open(OUT / "summary.txt", "w") as fh:
    for name, s in summary.items():
        print(f"== {name}"); fh.write(f"== {name}\n")
        for k, v in s.items():
            line = f"  {k}: {v}"
            if "per k" not in k:
                print(line)
            fh.write(line + "\n")

# ---- figures
for name, R_ in results.items():
    cen = R_["part"]["centre"]
    fig, ax = plt.subplots(2, 4, figsize=(22, 10))
    f, _ = R_["prof"]["real"]
    for tag, st in (("real", "o-"), ("splash", "--"), ("per-pixel", ":")):
        ax[0, 0].semilogy(f, R_["prof"][tag][1], st, label=tag)
    ax[0, 0].axhline(cen["floor"], color="k", lw=0.6, label=f"white floor = {cen['c_w']:.2f}·mean")
    ax[0, 0].set_xlabel("radial frequency (cycles/px)"); ax[0, 0].set_ylabel("neutron NPS (ADU²)")
    ax[0, 0].set_title(f"{name}: noise power spectrum (read noise removed)"); ax[0, 0].legend(fontsize=8)

    psf = cen["psf"]; lag = np.arange(-KHALF, KHALF + 1)
    ax[0, 1].semilogy(lag, np.clip(psf[KHALF], 1e-5, None), "o-", label="PSF centre, x")
    ax[0, 1].semilogy(lag, np.clip(psf[:, KHALF], 1e-5, None), "o-", label="PSF centre, y")
    ax[0, 1].semilogy(lag, np.clip(R_["part"]["edge"]["psf"][KHALF], 1e-5, None), "--", label="PSF edge crop, x")
    ax[0, 1].set_ylim(1e-4, 0.2); ax[0, 1].legend(fontsize=8); ax[0, 1].set_title("splash PSF p (sum = 1)")

    lagL = np.arange(-L, L + 1)
    for tag, st in (("real", "o-"), ("splash", "--"), ("per-pixel", ":")):
        ax[0, 2].plot(lagL, R_["ac"][tag][L], st, label=f"{tag}, x")
    ax[0, 2].plot(lagL, R_["ac"]["real"][:, L], "o-", alpha=0.5, label="real, y")
    ax[0, 2].set_xlim(-10, 10); ax[0, 2].legend(fontsize=8); ax[0, 2].set_title("autocorrelation (gamma spots masked)")

    for tag, st in (("real", "o-"), ("splash", "s--"), ("per-pixel", "^:")):
        ax[0, 3].plot(BINS, R_["bvar"][tag], st, label=tag)
    ax[0, 3].set_xscale("log", base=2); ax[0, 3].set_xlabel("bin size b (px)")
    ax[0, 3].set_title("var of b×b sums / (b² · pixel var)"); ax[0, 3].legend(fontsize=8)

    for j, (key, lab, ref) in enumerate((("sk", "clipped skewness", None), ("lt", "left tail (Gaussian 3.09)", 3.09))):
        a = ax[1, j]
        for b, col in zip(BINS, ("C0", "C1", "C2", "C3")):
            a.plot([R_[f"{key}_sim"][k][b] for k in K_GRID], "o-", color=col, label=f"model, {b}×{b}")
            a.axhline(R_[f"{key}_real"][b], color=col, ls="--")
        if ref:
            a.axhline(ref, color="k", lw=0.5)
        a.set_xticks(range(len(K_GRID))); a.set_xticklabels(K_GRID); a.set_xlabel("k (Gamma shape of brightness per neutron)")
        a.set_title(f"{lab}: model (o) vs real (dashed); best k={R_['k_best']}"); a.legend(fontsize=7)

    for j, (b, span) in enumerate(((1, 60), (4, 500))):
        a = ax[1, 2 + j]
        bins_ = np.linspace(-span, span * 2.5, 160)
        cc = 0.5 * (bins_[1:] + bins_[:-1])
        for tag, st in (("real", "-"), ("splash", "--"), ("old", ":")):
            h, _ = np.histogram(binned(R_[tag], b), bins=bins_, density=True)
            a.semilogy(cc, h, st, label={"old": "per-pixel"}.get(tag, tag))
        a.set_title(f"histogram of {b}×{b} sums of residual (with gammas)"); a.legend(fontsize=8); a.set_ylim(1e-7, None)
    fig.tight_layout(); fig.savefig(FIG / f"splash_{name}.png", dpi=100)

    real0, sim0, o0 = (R_[t][0, :160, :160] for t in ("real", "splash", "old"))
    lo, hi = np.percentile(real0, [1, 99])
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.3))
    for a, img, t in ((ax[0], real0, "real"), (ax[1], sim0, "splash model (01b)"), (ax[2], o0, "per-pixel model (01)")):
        a.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi); a.set_title(f"{name}: residual frame, {t}")
    fig.tight_layout(); fig.savefig(FIG / f"splash_frames_{name}.png", dpi=100)
print("figures ->", FIG)
