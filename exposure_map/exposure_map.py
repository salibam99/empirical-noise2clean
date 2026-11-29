"""Step 5: exposure map -- how long to irradiate to see a feature (far position).

Ideal observer (prewhitened matched filter), feature known exactly:
    d'^2 = sum_f |dS(f)|^2 MTF(f)^2 / NPS_T(f)
  dS     disc of diameter D with contrast dT on a background T_b (in T units)
  MTF    splash PSF x extra Gaussian blur sigma_g(z)  (forward model)
  NPS_T  noise power of the normalized image T = obj / OB, both with the same
         exposure (N frames of 60 s): neutron splash noise (measured, scales with
         the counts) + read noise; gammas assumed removed (median / denoiser).
d'^2 grows linearly with the number of frames, so the exposure for d' = 5 (Rose) is
    t = 60 s * 25 / d'^2(one frame).
A Monte-Carlo check with the full splash simulation verifies d' at a few points.

Run from the repo root:  python exposure_map/exposure_map.py
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "forward_model"))
from forward import ForwardModel, sigma_g  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
N = 256                     # grid for NPS / features
Y0 = X0 = 1024 - N // 2     # beam centre
D_THR = 5.0


def nps_one_frame(fm, n_rep=40, rng=0):
    """Neutron NPS per frame at T = 1 (beam centre), read-noise variance, signal level."""
    rng = np.random.default_rng(rng)
    m = fm.margin
    ones = np.ones((N + 2 * m, N + 2 * m), np.float32)
    P = 0
    for _ in range(n_rep // 10):
        fr = fm.neutrons(ones, Y0, X0, m, 10, rng)[:, m:m + N, m:m + N]
        for f in fr:
            f = f - f.mean()
            P = P + np.abs(np.fft.fft2(f)) ** 2 / f.size
    P /= n_rep // 10 * 10
    s = float(fm.expected(ones, Y0, X0, m)[m:m + N, m:m + N].mean())
    sr2 = float(np.mean(fm.sigma_read[Y0:Y0 + N, X0:X0 + N] ** 2))
    return P, sr2, s


def mtf(fm, z):
    psf = np.zeros((N, N)); k = fm.psf; h = k.shape[0] // 2
    psf[:k.shape[0], :k.shape[1]] = k / k.sum()
    psf = np.roll(psf, (-h, -h), (0, 1))
    fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")
    return np.abs(np.fft.fft2(psf)) * np.exp(-2 * np.pi ** 2 * sigma_g(z) ** 2 * (fx ** 2 + fy ** 2))


def disc(D):
    yy, xx = np.mgrid[:N, :N] - N / 2 + 0.5
    ss = 4; o = (np.arange(ss) + 0.5) / ss - 0.5
    a = np.zeros((N, N))
    for dy in o:
        for dx in o:
            a += np.hypot(yy + dy, xx + dx) <= D / 2
    return a / ss ** 2


def dprime2_one_frame(nps_n, sr2, s, M, D, dT, Tb):
    """d'^2 for one frame (obj and OB each one frame), T units."""
    nps_obj = (Tb * nps_n + sr2) / s ** 2           # object image / s
    nps_ob = Tb ** 2 * (nps_n + sr2) / s ** 2       # OB term propagated into T
    S = np.fft.fft2(dT * disc(D)) * M
    nps = (nps_obj + nps_ob) * N * N                # per-bin power of an N x N sum
    nps[0, 0] = np.inf                              # mean level not used (beam drifts)
    return float(np.sum(np.abs(S) ** 2 / nps))


def monte_carlo(fm, D, dT, Tb, z, n_frames, n_rep=30, rng=1):
    """Empirical d' of the ideal observer (filter from the analytic NPS) on full
    splash simulations (no gammas), object and OB each n_frames."""
    rng = np.random.default_rng(rng)
    m = fm.margin + int(np.ceil(4 * sigma_g(z)))
    nps_n, sr2, s = CACHE
    M = mtf(fm, z)
    S = np.fft.fft2(dT * disc(D)) * M
    nps = (Tb * nps_n + sr2 + Tb ** 2 * (nps_n + sr2)) / s ** 2; nps[0, 0] = np.inf
    H = S / nps
    sig = fm.sigma_read[Y0:Y0 + N, X0:X0 + N]
    ones = np.ones((N + 2 * m, N + 2 * m), np.float32)
    exp_ob = fm.expected(ones, Y0, X0, m)[m:m + N, m:m + N]

    def acq(T):
        Tb_ = fm.blur(np.pad(T, m, mode="edge"), z)
        x = fm.neutrons(Tb_, Y0, X0, m, n_frames, rng)[:, m:m + N, m:m + N].sum(0)
        return x + rng.standard_normal((N, N)) * sig * np.sqrt(n_frames)

    def stat(T):
        obj, ob = acq(T), acq(np.ones((N, N), np.float32))
        Tn = obj / np.maximum(ob, 1)                # simple normalization
        return float(np.real(np.sum(np.conj(H) * np.fft.fft2(Tn - Tn.mean()))))

    bg = np.full((N, N), Tb, np.float32)
    feat = (bg - dT * disc(D)).astype(np.float32)
    a = np.array([stat(feat) for _ in range(n_rep)])
    b = np.array([stat(bg) for _ in range(n_rep)])
    return abs(b.mean() - a.mean()) / np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))


if __name__ == "__main__":
    fm = ForwardModel()
    CACHE = nps_one_frame(fm)
    nps_n, sr2, s = CACHE
    print(f"beam centre: {s:.1f} ADU/frame, read noise {np.sqrt(sr2):.2f} ADU, "
          f"white-equivalent neutron noise {np.sqrt(nps_n.mean()):.1f} ADU/px/frame")
    Ds = np.geomspace(1, 80, 40)
    dTs = np.geomspace(0.002, 0.6, 40)
    cases = [(1.0, 0.0), (1.0, 4.0), (0.3, 0.0), (0.3, 4.0)]
    fig, ax = plt.subplots(1, 4, figsize=(26, 6.5), sharey=True)
    lines = []
    levels = [60, 600, 3600, 6 * 3600, 24 * 3600, 7 * 24 * 3600]
    labels = ["1 min", "10 min", "1 h", "6 h", "1 day", "1 week"]
    for a, (Tb, z) in zip(ax, cases):
        M = mtf(fm, z)
        t = np.empty((len(dTs), len(Ds)))
        for j, D in enumerate(Ds):
            base = dprime2_one_frame(nps_n, sr2, s, M, D, 1.0, Tb)   # d'^2 scales with dT^2
            t[:, j] = 60 * D_THR ** 2 / (base * dTs ** 2)
        np.save(OUT / f"t_required_T{Tb}_z{z}.npy", t)
        im = a.pcolormesh(Ds, dTs, np.log10(t / 60), cmap="viridis_r", vmin=-1, vmax=4, shading="auto")
        cs = a.contour(Ds, dTs, t, levels=levels, colors="w", linewidths=1)
        a.clabel(cs, fmt=dict(zip(levels, labels)), fontsize=9)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("feature diameter D (px, 0.1 mm)")
        a.set_title(f"background T = {Tb}, object distance z = {z:g} cm")
        a.axvline(10, color="0.8", lw=0.5, ls=":")
        for D in (2, 5, 10, 20, 50):
            j = np.argmin(abs(Ds - D))
            for dT in (0.01, 0.05, 0.2):
                i = np.argmin(abs(dTs - dT))
                lines.append(f"T_b={Tb} z={z} D={D:>2} px dT={dT:.2f}: {t[i, j] / 60:10.1f} min")
    ax[0].set_ylabel("contrast ΔT")
    fig.colorbar(im, ax=ax, label="log10(exposure in minutes) for d' = 5  (object and OB each)")
    fig.suptitle("Exposure needed to detect a disc (ideal observer, gammas removed, beam centre, far position)")
    fig.savefig(FIG / "exposure_map.png", dpi=80, bbox_inches="tight")

    # where blur, not noise, limits: line pairs -- modulation left after the blur
    fig2, a2 = plt.subplots(figsize=(8, 5))
    f = np.linspace(0, 0.5, 200)
    for z in (0, 2, 4, 8):
        M = mtf(fm, z)
        a2.plot(f, [M[0, int(round(x * N)) % N] for x in f], label=f"z = {z} cm")
    a2.set_xlabel("spatial frequency (cycles/px)  [pitch = 1/f px]"); a2.set_ylabel("MTF")
    a2.axhline(0.1, color="k", ls=":"); a2.legend(); a2.grid(alpha=0.3)
    a2.set_title("modulation transfer: below ~0.1, strips need impractical beam time")
    fig2.savefig(FIG / "mtf.png", dpi=80, bbox_inches="tight")
    for z in (0, 2, 4, 8):
        M = mtf(fm, z); fr = np.fft.fftfreq(N)[:N // 2]
        mm = M[0, :N // 2]
        f10 = fr[np.argmax(mm < 0.1)] if (mm < 0.1).any() else 0.5
        lines.append(f"z = {z} cm: MTF falls to 0.1 at {f10:.3f} cycles/px -> pitch {1 / f10:.1f} px "
                     f"(line width {0.5 / f10 * 0.1:.2f} mm)")

    # Monte-Carlo check at a few points: simulate the predicted exposure, expect d' ~ 5
    for D, dT, Tb, z in ((4, 0.1, 1.0, 0.0), (10, 0.03, 1.0, 0.0), (20, 0.02, 0.3, 0.0), (10, 0.05, 1.0, 4.0)):
        d2 = dprime2_one_frame(nps_n, sr2, s, mtf(fm, z), D, dT, Tb)
        nf = max(1, int(round(D_THR ** 2 / d2)))
        pred = np.sqrt(d2 * nf)
        emp = monte_carlo(fm, D, dT, Tb, z, nf)
        lines.append(f"MC check D={D} dT={dT} T_b={Tb} z={z}: {nf} frames, predicted d' {pred:.2f}, simulated {emp:.2f}")
    txt = "\n".join(lines); print(txt)
    (OUT / "exposure_map.txt").write_text(txt + "\n")
