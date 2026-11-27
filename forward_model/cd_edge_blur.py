"""Step 2a: is the splash PSF the whole image blur? Fit the real Cd edge.

Real T = (Cd_edge mean - dark) / (OB mean - dark), gamma spots masked, NI_03_07.
Two edges of the Cd square: right (near vertical, x ~ 1100) and top (near
horizontal, y ~ 880). For each edge:
  1. edge line from per-row (per-column) half-level crossings, straight-line fit;
  2. oversampled edge spread function (ESF): T vs signed distance to the line,
     0.1 px bins;
  3. model ESF: a step with the same line geometry (8x supersampled pixels),
     blurred by the splash PSF p (01b) and optionally a Gaussian sigma_g
     (geometric blur), sampled the same way; plateaus T_in / T_out free.
Reported: fit with p only vs p + Gaussian, and the 10-90 % edge width.

Run from the repo root:  python forward_model/cd_edge_blur.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "extracted-noise-distribution"))
from common import load_stack, masked_mean_var  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)

PSF = np.load(REPO / "extracted-noise-distribution/01b_neutron_splash/output/splash_model_far.npz")["psf"]
HALF = 40            # ESF half-range (px)
BIN = 0.1            # ESF bin (px)
SS = 8               # supersampling of the model step

# ROIs: (rows, cols, orientation). 'v' = near-vertical edge (crossing along x per row)
EDGES = {
    "right (vertical)": (slice(330, 820), slice(1040, 1160), "v"),
    "top (horizontal)": (slice(830, 940), slice(560, 1040), "h"),
}


def transmission():
    off = np.median(load_stack("dcbeam_far"), axis=0)
    ob = masked_mean_var(load_stack("ob_far"))[0]
    st = load_stack("cd_edge")
    n = len(st)
    obj = masked_mean_var(st)[0]
    return (obj - off) / np.maximum(ob - off, 1), n


def edge_line(T, rs, cs, orient):
    """Fit x = a*y + b (vertical) or y = a*x + b (horizontal) through half-level crossings."""
    sub = T[rs, cs] if orient == "v" else T[rs, cs].T
    lo, hi = np.percentile(sub, 5), np.percentile(sub, 95)
    half = 0.5 * (lo + hi)
    pos, idx = [], []
    for i, prof in enumerate(gaussian_filter(sub, (2, 1))):
        s = np.sign(prof - half)
        j = np.nonzero(np.diff(s))[0]
        if len(j) == 1:
            j = j[0]
            pos.append(j + (half - prof[j]) / (prof[j + 1] - prof[j])); idx.append(i)
    idx, pos = np.array(idx), np.array(pos)
    a, b = np.polyfit(idx, pos, 1)
    for _ in range(2):  # reject outliers
        r = pos - (a * idx + b); k = np.abs(r) < 3 * r.std() + 0.5
        a, b = np.polyfit(idx[k], pos[k], 1)
    return a, b, lo, hi


def signed_distance(shape, a, b, orient, offset=(0, 0)):
    """Distance (px) of each pixel centre to the line, positive on the high-index side."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    yy += offset[0]; xx += offset[1]
    if orient == "v":
        return (xx - (a * yy + b)) / np.sqrt(1 + a * a)
    return (yy - (a * xx + b)) / np.sqrt(1 + a * a)


def esf(values, dist):
    edges = np.arange(-HALF, HALF + BIN, BIN)
    k = np.digitize(dist.ravel(), edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    s = np.bincount(k[ok], values.ravel()[ok], len(edges) - 1)
    c = np.bincount(k[ok], minlength=len(edges) - 1)
    return 0.5 * (edges[1:] + edges[:-1]), np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def model_image(shape, a, b, orient, sigma_g, pad=30):
    """Unit step (0 on the low side, 1 on the high side), pixel-integrated, blurred."""
    H, W = shape[0] + 2 * pad, shape[1] + 2 * pad
    fy, fx = np.mgrid[0:H * SS, 0:W * SS].astype(float)
    yy = (fy + 0.5) / SS - 0.5 - pad; xx = (fx + 0.5) / SS - 0.5 - pad
    d = (xx - (a * yy + b)) if orient == "v" else (yy - (a * xx + b))
    step = (d > 0).astype(float).reshape(H, SS, W, SS).mean((1, 3))
    img = fftconvolve(step, PSF, mode="same")
    if sigma_g > 0:
        img = gaussian_filter(img, sigma_g, mode="nearest")
    return img[pad:-pad, pad:-pad]


def fit_edge(T, rs, cs, orient):
    a, b, lo, hi = edge_line(T, rs, cs, orient)
    sub = T[rs, cs]
    # line in ROI pixel coordinates (rows/cols of the ROI)
    if orient == "v":
        d = signed_distance(sub.shape, a, b, "v")
    else:
        d = signed_distance(sub.shape, a, b, "h")
    x, e_real, cnt = esf(sub, d)
    ok = np.isfinite(e_real)
    models = {}
    for tag, free_g in (("PSF only", False), ("PSF + Gaussian", True)):
        def resid(p):
            t_lo, t_hi, sg, sh = p[0], p[1], (abs(p[2]) if free_g else 0.0), p[3]
            m = model_image(sub.shape, a, b + sh, orient, sg)
            _, e_m, _ = esf(t_lo + (t_hi - t_lo) * m, d)
            return (e_m - e_real)[ok]
        r = least_squares(resid, [lo, hi, 1.0 if free_g else 0.0, 0.0], diff_step=0.05)
        t_lo, t_hi, sg, sh = r.x[0], r.x[1], (abs(r.x[2]) if free_g else 0.0), r.x[3]
        m = model_image(sub.shape, a, b + sh, orient, sg)
        _, e_m, _ = esf(t_lo + (t_hi - t_lo) * m, d)
        models[tag] = dict(esf=e_m, t_lo=t_lo, t_hi=t_hi, sigma_g=sg, shift=sh,
                           rms=float(np.sqrt(np.mean(r.fun ** 2))))
    angle = np.degrees(np.arctan(a))
    return dict(x=x, esf=e_real, angle=angle, models=models, lo=lo, hi=hi)


def width_10_90(x, e):
    ok = np.isfinite(e)
    x, e = x[ok], gaussian_filter(e[ok], 3)
    lo, hi = np.median(e[x < -20]), np.median(e[x > 20])
    f = (e - lo) / (hi - lo)
    if f[-1] < f[0]:
        f = 1 - f
    return float(np.interp(0.9, f, x) - np.interp(0.1, f, x))


if __name__ == "__main__":
    T, n = transmission()
    np.save(OUT / "T_cd_edge_real.npy", T.astype(np.float32))
    res = {name: fit_edge(T, *roi) for name, roi in EDGES.items()}
    psf_only_w = None
    lines = [f"Cd edge, NI_03_07, {n} x 60 s, gamma spots masked"]
    for name, r in res.items():
        lines.append(f"== {name}: tilt {r['angle']:.2f} deg, T low/high plateaus {r['lo']:.3f}/{r['hi']:.3f}")
        lines.append(f"   10-90 % width real: {width_10_90(r['x'], r['esf']):.2f} px")
        for tag, m in r["models"].items():
            lines.append(f"   {tag:15s}: rms {m['rms']:.4f} | sigma_g {m['sigma_g']:.2f} px | "
                         f"T {m['t_lo']:.3f} -> {m['t_hi']:.3f} | 10-90 % width {width_10_90(r['x'], m['esf']):.2f} px")
    txt = "\n".join(lines); print(txt)
    (OUT / "cd_edge_blur.txt").write_text(txt + "\n")

    fig, ax = plt.subplots(2, len(res), figsize=(8 * len(res), 9))
    for j, (name, r) in enumerate(res.items()):
        a = ax[0, j]
        a.plot(r["x"], r["esf"], ".", ms=2, color="0.4", label="real (0.1 px bins)")
        for tag, st in (("PSF only", "C0"), ("PSF + Gaussian", "C3")):
            m = r["models"][tag]
            a.plot(r["x"], m["esf"], color=st, label=f"{tag} (σ_g={m['sigma_g']:.2f}, rms {m['rms']:.4f})")
        a.set_xlim(-25, 25); a.set_title(f"{name} edge, tilt {r['angle']:.2f}°"); a.legend(fontsize=8)
        a.set_xlabel("distance to edge (px)"); a.set_ylabel("T")
        b = ax[1, j]
        for tag, st in (("PSF only", "C0"), ("PSF + Gaussian", "C3")):
            b.plot(r["x"], r["esf"] - r["models"][tag]["esf"], color=st, lw=0.8, label=tag)
        b.axhline(0, color="k", lw=0.5); b.set_xlim(-40, 40); b.set_ylim(-0.05, 0.05)
        b.set_title("residual real − model"); b.legend(fontsize=8); b.set_xlabel("distance to edge (px)")
    fig.tight_layout(); fig.savefig(FIG / "cd_edge_blur.png", dpi=100)
    print("figure ->", FIG / "cd_edge_blur.png")
    run_distance_scan(T)


# ---------------------------------------------------------------------------
# Blur vs distance from the scintillator, along the top edge of the tilted Cd
# sheet (L/D sheet: left end at the scintillator, right end 8 cm away; values
# from data_ni_crocus/NI-noise-extraction/LoverD.py).
X_SHEET_LEFT, X_SHEET_RIGHT = 500, 1090
Z_LEFT_CM, Z_RIGHT_CM = 0.0, 8.0
TOP_ROWS = slice(830, 940)


def z_of_x(x):
    return Z_LEFT_CM + (x - X_SHEET_LEFT) / (X_SHEET_RIGHT - X_SHEET_LEFT) * (Z_RIGHT_CM - Z_LEFT_CM)


def blur_vs_distance(T, x0=520, x1=1070, width=50):
    """Fit sigma_g per column bin of the top edge, with the edge line from the full edge."""
    a, b, lo, hi = edge_line(T, TOP_ROWS, slice(x0, x1), "h")
    out = []
    for c0 in range(x0, x1 - width + 1, width):
        cs = slice(c0, c0 + width)
        sub = T[TOP_ROWS, cs]
        bb = b + a * (c0 - x0)              # same line in this bin's coordinates
        d = signed_distance(sub.shape, a, bb, "h")
        x, e_real, _ = esf(sub, d)
        ok = np.isfinite(e_real)

        def resid(p):
            m = model_image(sub.shape, a, bb + p[3], "h", abs(p[2]))
            _, e_m, _ = esf(p[0] + (p[1] - p[0]) * m, d)
            return (e_m - e_real)[ok]
        r = least_squares(resid, [lo, hi, 1.5, 0.0], diff_step=0.05)
        J = r.jac; cov = np.linalg.pinv(J.T @ J) * np.mean(r.fun ** 2)
        out.append(dict(x=c0 + width / 2, z=z_of_x(c0 + width / 2), sigma_g=abs(r.x[2]),
                        err=float(np.sqrt(cov[2, 2])), t_lo=r.x[0], t_hi=r.x[1]))
    return out


def run_distance_scan(T):
    rows = blur_vs_distance(T)
    z = np.array([r["z"] for r in rows]); s = np.array([r["sigma_g"] for r in rows])
    e = np.array([r["err"] for r in rows])
    # sigma_g(z)^2 = s0^2 + (k z)^2  (contact blur + geometric blur, in quadrature)
    A = np.vstack([np.ones_like(z), z ** 2]).T
    w = 1 / np.maximum(2 * s * e, 1e-3)
    coef = np.linalg.lstsq(A * w[:, None], s ** 2 * w, rcond=None)[0]
    s0 = float(np.sqrt(max(coef[0], 0))); k = float(np.sqrt(max(coef[1], 0)))   # px per cm
    LD = 1 / (k * 0.1 / 10) if k > 0 else np.inf    # L/D = z / (geometric blur in same units)
    lines = ["== blur vs distance (top edge of the tilted Cd sheet)"]
    for r in rows:
        lines.append(f"   x {r['x']:6.0f}  z {r['z']:5.2f} cm  sigma_g {r['sigma_g']:.2f} ± {r['err']:.2f} px  "
                     f"T {r['t_lo']:.3f}->{r['t_hi']:.3f}")
    lines.append(f"   fit sigma_g^2 = s0^2 + (k z)^2: s0 = {s0:.2f} px (extra blur at contact), "
                 f"k = {k:.3f} px/cm  ->  L/D ≈ {LD:.0f} (Gaussian-sigma convention)")
    txt = "\n".join(lines); print(txt)
    with open(OUT / "cd_edge_blur.txt", "a") as fh:
        fh.write(txt + "\n")
    np.savez(OUT / "blur_vs_distance.npz", z=z, sigma_g=s, err=e, s0=s0, k_px_per_cm=k)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(z, s, e, fmt="o", label="extra Gaussian blur σ_g (beyond splash PSF)")
    zz = np.linspace(0, z.max() * 1.1, 100)
    ax.plot(zz, np.sqrt(s0 ** 2 + (k * zz) ** 2), "k--", label=f"√(s0² + (k z)²): s0={s0:.2f} px, k={k:.3f} px/cm")
    ax.set_xlabel("distance from scintillator z (cm)"); ax.set_ylabel("σ_g (px, 0.1 mm)")
    ax.set_title("Cd sheet top edge: extra blur vs distance"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "blur_vs_distance.png", dpi=100)
    return rows, s0, k
