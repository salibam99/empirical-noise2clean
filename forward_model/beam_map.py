"""Beam map with a sharp field edge (replaces the plain 8 px smoothing).

The 60-frame OB mean mu (gamma spots masked, far position) is split into
    beam(x, y) = A(x, y) * M(x, y)
- A: smooth profile inside the field (normalized convolution over field pixels
  only, so the dark outside does not leak in), extended outwards.
- M: field edge, product of 4 sides. Per side:
    * edge position per row / column (half-level crossing), smoothed along the
      edge (the sides are slightly curved, up to ~4.5 px from a line);
    * cross-edge profile measured on mu / A and averaged along the side;
    * fitted as splash PSF (1D) * [floor + (1 - floor) * Phi(d / sigma_e)], so M
      holds the edge *before* the splash PSF: the forward model applies the PSF
      itself, and using mu's edge directly would blur it twice.

Run from the repo root:  python forward_model/beam_map.py   (writes output/beam_map_far.npz
and figures/beam_map_edges.png)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "output"; FIG = HERE / "figures"
SMOOTH_A = 8.0          # px, smoothing of the inside profile
EDGE_SMOOTH = 20.0      # px, smoothing of edge positions along each side
CORE = 15.0             # px, pixels this far inside all edges define A
DBIN = 0.25             # px, cross-edge profile bins
DRANGE = (-40, 40)
RANGE_ALONG = (320, 1660)
SIDES = {  # name: (crossing along rows?, search window, inside direction +1/-1)
    "left": (True, (240, 340), +1), "right": (True, (1660, 1770), -1),
    "bottom": (False, (230, 330), +1), "top": (False, (1650, 1760), -1),
}


def edge_positions(mu):
    """Subpixel half-level crossing per row (left/right) or column (bottom/top)."""
    idx = np.arange(*RANGE_ALONG)
    pos = {}
    for name, (rows, (a, b), sgn) in SIDES.items():
        v = []
        for i in idx:
            prof = gaussian_filter1d((mu[i] if rows else mu[:, i]).astype(float), 1.0)
            r = np.arange(a, b)
            lvl = np.median(prof[b + 5:b + 40]) if sgn > 0 else np.median(prof[a - 40:a - 5])
            s = np.nonzero(np.diff(np.sign(prof[r] - 0.5 * lvl)))[0]
            if len(s) != 1:
                v.append(np.nan); continue
            j = s[0]; p = prof[r]
            v.append(r[j] + (0.5 * lvl - p[j]) / (p[j + 1] - p[j]))
        v = np.array(v); ok = np.isfinite(v)
        v = gaussian_filter1d(np.interp(idx, idx[ok], v[ok]), EDGE_SMOOTH)
        # extend to the whole chip with a cubic (only matters near the corners)
        c = np.polyfit(idx, v, 3)
        full = np.polyval(c, np.arange(2048))
        full[RANGE_ALONG[0]:RANGE_ALONG[1]] = v
        pos[name] = full
    return pos


def signed_distance(pos, shape=(2048, 2048)):
    """Distance into the field (px, positive inside) from each side."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return {"left": xx - pos["left"][:, None], "right": pos["right"][:, None] - xx,
            "bottom": yy - pos["bottom"][None, :], "top": pos["top"][None, :] - yy}


def inside_profile(mu, dist):
    core = np.min(np.stack(list(dist.values())), 0) > CORE
    num = gaussian_filter(np.where(core, mu, 0), SMOOTH_A)
    den = gaussian_filter(core.astype(np.float32), SMOOTH_A)
    A = num / np.maximum(den, 1e-6)
    # extend beyond the reach of the small kernel with a wide one
    num2 = gaussian_filter(np.where(core, mu, 0), 40.0)
    den2 = gaussian_filter(core.astype(np.float32), 40.0)
    A2 = num2 / np.maximum(den2, 1e-6)
    w = np.clip(den / 0.2, 0, 1)
    return (w * A + (1 - w) * A2).astype(np.float32), core


def lsf_1d(psf):
    l = psf.sum(0) + psf.sum(1)
    return l / l.sum()


def esf_model(d, sigma_e, shift, floor, lsf):
    """Splash-PSF-blurred soft step, on a fine grid then sampled at d."""
    fine = np.arange(DRANGE[0] - 20, DRANGE[1] + 20, 0.05)
    step = floor + (1 - floor) * ndtr((fine - shift) / max(sigma_e, 1e-3))
    k = np.interp(np.arange(-len(lsf) // 2 + 1, len(lsf) // 2 + 1, 0.05),
                  np.arange(-len(lsf) // 2 + 1, len(lsf) // 2 + 1), lsf)
    k /= k.sum()
    blurred = np.convolve(step, k, mode="same")
    return np.interp(d, fine, blurred)


KNOT = 0.5             # px, free-form edge profile grid
KNOT_RANGE = (-30, 30)
SMOOTH_PEN = 0.02      # second-difference penalty (keeps the deconvolved profile smooth)


def fit_free_edge(centers, prof, lsf, start):
    """Free-form pre-PSF edge f on a 0.5 px grid with PSF * f = measured profile.

    f is flat beyond the grid ends (outside level / 1). Smoothness by a small
    second-difference penalty, since deconvolution amplifies noise.
    """
    knots = np.arange(KNOT_RANGE[0], KNOT_RANGE[1] + KNOT, KNOT)
    fine = np.arange(DRANGE[0] - 20, DRANGE[1] + 20, 0.05)
    xk = np.arange(-len(lsf) // 2 + 1, len(lsf) // 2 + 1)
    k = np.interp(np.arange(xk[0], xk[-1] + 0.05, 0.05), xk, lsf); k /= k.sum()
    ok = np.isfinite(prof)

    def forward(f):
        return np.interp(centers, fine, np.convolve(np.interp(fine, knots, f), k, mode="same"))

    def resid(f):
        return np.concatenate([forward(f)[ok] - prof[ok], SMOOTH_PEN * np.diff(f, 2) / KNOT ** 2 * 0.05])
    f0 = np.interp(knots, centers, start)
    r = least_squares(resid, f0)
    return knots, r.x, forward(r.x), float(np.sqrt(np.mean((forward(r.x)[ok] - prof[ok]) ** 2)))


def build(save=True):
    mu = np.load(REPO / "extracted-noise-distribution/01_open_beam/output/ob_model_far.npz")["mu"]
    psf = np.load(REPO / "extracted-noise-distribution/01b_neutron_splash/output/splash_model_far.npz")["psf"]
    lsf = lsf_1d(psf)
    pos = edge_positions(mu)
    dist = signed_distance(pos)
    A, core = inside_profile(mu, dist)
    ratio = mu / np.maximum(A, 1e-3)
    others_inside = {n: np.min(np.stack([dist[m] for m in dist if m != n]), 0) > CORE for n in dist}
    edges = np.arange(DRANGE[0], DRANGE[1] + DBIN, DBIN)
    centers = 0.5 * (edges[1:] + edges[:-1])
    fits, M = {}, np.ones_like(mu, dtype=np.float32)
    for n, d in dist.items():
        sel = others_inside[n] & (d > DRANGE[0]) & (d < DRANGE[1])
        k = np.digitize(d[sel], edges) - 1
        s = np.bincount(k, ratio[sel], len(centers)); c = np.bincount(k, minlength=len(centers))
        prof = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        ok = np.isfinite(prof)
        r = least_squares(lambda p: esf_model(centers[ok], p[0], p[1], p[2], lsf) - prof[ok],
                          [3.0, 0.0, 0.0], bounds=([0.05, -10, -0.2], [30, 10, 0.5]))
        se, sh, fl = r.x
        fits[n] = dict(sigma_e=se, shift=sh, floor=fl, prof=prof, centers=centers,
                       model=esf_model(centers, se, sh, fl, lsf), rms=float(np.sqrt(np.mean(r.fun ** 2))),
                       psf_only_width=None)
        # free-form refinement (overshoot inside the edge, slow tails), started from the step
        knots, fk, fwd, rms_free = fit_free_edge(centers, prof, lsf, fl + (1 - fl) * ndtr((centers - sh) / se))
        # the inside level belongs to A: make each edge exactly 1 at its inner end
        # (four edges ending at ~0.998 would lower the whole field by ~0.7 %), and >= 0
        fk = np.clip(fk / fk[-1], 0, None)
        fits[n].update(knots=knots, f=fk, model_free=fwd, rms_free=rms_free)
        M *= np.interp(d, knots, fk, left=fk[0], right=fk[-1]).astype(np.float32)
    beam = (A * M).astype(np.float32)
    if save:
        np.savez_compressed(OUT / "beam_map_far.npz", beam=beam, A=A, M=M,
                            **{f"edge_{n}": pos[n] for n in pos})
    return dict(mu=mu, beam=beam, A=A, M=M, fits=fits, pos=pos, dist=dist, psf=psf)


if __name__ == "__main__":
    from scipy.signal import fftconvolve
    R = build()
    mu, beam, psf = R["mu"], R["beam"], R["psf"]
    old = gaussian_filter(mu, 8.0)
    expected_new = fftconvolve(beam, psf, mode="same")     # what the forward model's clean OB is
    var = np.load(REPO / "extracted-noise-distribution/01_open_beam/output/ob_model_far.npz")["var"]
    sd_mu = np.sqrt(var / 60)
    lines = []
    for n, f in R["fits"].items():
        lines.append(f"{n:6s}: soft step sigma {f['sigma_e']:.2f} px (fit rms {f['rms']:.4f}) | "
                     f"free-form edge fit rms {f['rms_free']:.4f} | outside level {f['f'][0]:+.3f}")
    # residual vs distance to the nearest side, old map vs new, along all sides
    d_all = np.min(np.stack(list(R["dist"].values())), 0)
    edges = np.arange(-30, 31, 1.0)
    for tag, model in (("old (8 px smooth, PSF again)", fftconvolve(old, psf, mode="same")),
                       ("new (free-form edge, PSF again)", expected_new)):
        res = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (d_all >= a) & (d_all < b)
            res.append(np.mean((mu - model)[s]))
        res = np.array(res)
        lines.append(f"clean-OB minus real mean, |mean residual| near the field edge (|d|<10 px): "
                     f"{tag}: max {np.abs(res[20:40]).max():.2f} ADU, rms {np.sqrt(np.mean(res[20:40] ** 2)):.2f} ADU "
                     f"(averaged along the edges)")
    txt = "\n".join(lines); print(txt)
    (OUT / "beam_map.txt").write_text(txt + "\n")

    fig, ax = plt.subplots(2, 3, figsize=(20, 11))
    for a, (n, f) in zip(ax.ravel()[:4], R["fits"].items()):
        a.plot(f["centers"], f["prof"], ".", ms=3, color="0.4", label="real mean / inside profile")
        a.plot(f["centers"], f["model"], "C3", lw=0.8, label=f"PSF ∗ soft step (σ {f['sigma_e']:.2f} px)")
        a.plot(f["centers"], f["model_free"], "C0", label="PSF ∗ free-form edge (used)")
        a.plot(f["knots"], f["f"], "C2--", lw=0.8, label="free-form edge before PSF (in the beam map)")
        a.set_title(f"{n} side of the beam field"); a.set_xlabel("distance into the field (px)"); a.legend(fontsize=8)
        a.set_xlim(-30, 30); a.grid(alpha=0.3)
    a = ax[1, 1]
    c = 1024
    a.plot(np.arange(200, 420), mu[c, 200:420], ".", ms=3, color="0.5", label="real 60-frame mean")
    a.plot(np.arange(200, 420), fftconvolve(old, psf, mode="same")[c, 200:420], label="old map → clean OB")
    a.plot(np.arange(200, 420), expected_new[c, 200:420], label="new map → clean OB")
    a.set_title("row 1024 across the left field edge"); a.legend(fontsize=8); a.grid(alpha=0.3)
    a = ax[1, 2]
    a.plot(np.arange(1600, 1800), mu[1600:1800, c], ".", ms=3, color="0.5", label="real 60-frame mean")
    a.plot(np.arange(1600, 1800), fftconvolve(old, psf, mode="same")[1600:1800, c], label="old map → clean OB")
    a.plot(np.arange(1600, 1800), expected_new[1600:1800, c], label="new map → clean OB")
    a.set_title("column 1024 across the top field edge"); a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "beam_map_edges.png", dpi=85)
    print("figure ->", FIG / "beam_map_edges.png")
