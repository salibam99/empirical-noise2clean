"""Figures for the presentation (presentation/output/figures).

Style for every image: gray colour map, black = 0, white = 1 (fixed, never stretched),
x / y axes in mm (0.1 mm per pixel), origin lower, colour bar.

Run from the repo root (after training/evaluate_real.py):  python presentation/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from scipy.signal import fftconvolve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "extracted-noise-distribution"))
sys.path.insert(0, str(REPO / "forward_model"))
sys.path.insert(0, str(REPO / "training"))
from common import DATA, STACKS, load_stack, masked_mean_var  # noqa: E402
import forward as fwd  # noqa: E402
from forward import ForwardModel, sigma_g  # noqa: E402
from objects import Scene  # noqa: E402
from model import Dilated2d, denoise  # noqa: E402

STACKS["water"] = DATA / "NI-noise-extraction" / "water_samples"
OUT = Path(__file__).resolve().parent / "output"
FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
PX = 0.1                                   # mm per pixel
BEAM_C = 51.4                              # ADU per 60 s frame at the beam centre (far)
NF = 10
BLUE = "#1F3864"

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "font.family": "DejaVu Sans", "axes.titlecolor": BLUE,
                     "savefig.facecolor": "white", "figure.facecolor": "white",
                     "figure.constrained_layout.use": True})
STATS = {}


def show(ax, img, x0=0, y0=0, title=None, cbar=True, label="T"):
    h, w = img.shape
    im = ax.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                   extent=[x0 * PX, (x0 + w) * PX, y0 * PX, (y0 + h) * PX])
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    if title:
        ax.set_title(title)
    if cbar:
        axes = [a for a in ax.figure.axes if a.images]            # one shared bar for all panels
        c = ax.figure.colorbar(im, ax=axes, fraction=0.046 / len(axes) ** 0.5, pad=0.02,
                               ticks=[0, 0.25, 0.5, 0.75, 1], aspect=25)
        c.set_label(label)
    return im


def save(fig, name, dpi=170):
    fig.savefig(FIG / name, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    print("->", name)


# ---------------------------------------------------------------- 1. layer animation
def layer_build(fm):
    rng = np.random.default_rng(7)
    h = w = 256
    y0 = x0 = 896
    s = Scene(h, w)
    s.line_pairs(128, 212, [16, 12, 9, 7, 5], 4, 50, 1.5, "Gd", 0.08, gap=10)
    s.disc(52, 120, 26, "Cd", 2.0)
    s.disc(128, 112, 22, "PE", 4.0)
    s.rect(205, 118, 50, 50, 3.0, "Al", 30.0)
    s.siemens_star(70, 48, 36, 16, "star_plate", 1.5, 2.0)
    s.rect(190, 45, 70, 40, -2.0, "steel", 6.0)
    T = s.transmission().copy()
    z = 0.5
    m = fm.margin + int(np.ceil(4 * sigma_g(z)))
    Tb = fm.blur(np.pad(T, m, mode="edge"), z)
    a, b = y0 - m + fm.PAD, x0 - m + fm.PAD
    H2, W2 = Tb.shape
    beam = fm._beam_p[a:a + H2, b:b + W2]; v = fm._v_p[a:a + H2, b:b + W2]
    gain = fm._gain_p[a:a + H2, b:b + W2]
    rate = Tb * beam / (v * fm.k * fm.theta)
    sfr = np.clip(1 + fm.frs * rng.standard_normal(NF), 0, None)
    N = rng.poisson(sfr[:, None, None] * rate[None])
    mean_n = (fm.k * fm.theta) * v                                # mean ADU per neutron
    points = (N * mean_n[None]).sum(0)
    S = rng.gamma(N * fm.k + 1e-12, fm.theta) * (N > 0) * v[None]
    E = np.clip(fftconvolve(S, fm.psf[None], mode="same", axes=(1, 2)), 0, None)
    splash = E.sum(0)
    pe = fm.c_w * rng.poisson(E / fm.c_w)
    pe_sum = pe.sum(0)
    gained = (pe * gain[None]).sum(0)
    crop = (slice(m, m + h), slice(m, m + w))
    off = fm.offset[y0:y0 + h, x0:x0 + w]; sig = fm.sigma_read[y0:y0 + h, x0:x0 + w]
    r = float(fm.bank["rate"]) * h * w / 2048 ** 2
    gam = fwd.gm.sample(fm.bank, shape=(h, w), n=NF, rng=rng, rate=r, use_density=False, return_mask=True)
    g, cov = gam
    read = rng.standard_normal((NF, h, w)).astype(np.float32) * sig[None]
    expected = fftconvolve(Tb * beam, fm.psf, mode="same")[crop] * NF
    norm = NF * fftconvolve(beam, fm.psf, mode="same")[crop]      # clean open beam -> T units
    layers = [
        ("object", "1  Object: transmission T", T),
        ("blur", "2  Blur: detector + geometric (z = 5 mm)", Tb[crop]),
        ("clean", "3  Clean image = training target", expected / norm),
        ("points", "4  Neutron counting: Poisson, about 24 per pixel", points[crop] / norm),
        ("splash", "5  Each neutron = a splash of light (~36 px)", splash[crop] / norm),
        ("photoel", "6  Photo-electron shot noise", pe_sum[crop] / norm),
        ("gain", "7  Pixel gain pattern (1.3 %)", gained[crop] / norm),
        ("read", "8  Camera read noise (2.5 ADU per frame)", (gained[crop] + read.sum(0)) / norm),
        ("gamma", "9  Gamma spots (real cut-outs) = noisy input",
         (gained[crop] + np.where(cov, 0, read).sum(0) + g.sum(0)) / norm),
    ]
    zy, zx = 88, 62                                              # zoom box (64 px) on the Cd and PE discs
    zs = 64
    for i, (key, title, img) in enumerate(layers):
        fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [1, 1]})
        show(ax[0], img, title="full window (25.6 mm)", cbar=False)
        ax[0].add_patch(plt.Rectangle((zx * PX, zy * PX), zs * PX, zs * PX, fill=False, ec="#C0392B", lw=1.8))
        show(ax[1], img[zy:zy + zs, zx:zx + zs], zx, zy, title="zoom (6.4 mm)",
             label="signal / open beam  (T units)")
        for sp in ax[1].spines.values():
            sp.set_edgecolor("#C0392B"); sp.set_linewidth(1.8)
        save(fig, f"layer_{i}_{key}.png", dpi=150)
    STATS["layers"] = [t for _, t, _ in layers]
    STATS["neutrons_per_px_10frames"] = float(N.sum(0)[crop].mean() / T.mean()) if T.mean() > 0 else None
    return T, expected / norm, layers[-1][2]


# ---------------------------------------------------------------- 2. noise sources (real)
def noise_sources(fm):
    sl = (slice(900, 1156), slice(900, 1156))
    dark = load_stack("dc_no_power", 1)[0][sl] - fm.offset[sl]
    gam = load_stack("dcbeam_far", 1)[0][sl] - fm.offset[sl]
    ob = load_stack("ob_far", 10)
    ob1 = ob[0][sl] - fm.offset[sl]
    ob10 = ob.sum(0)[sl] - NF * fm.offset[sl]
    panels = [("dark", "Dark frame (reactor off)", dark / BEAM_C),
              ("gamma", "Shutter closed, reactor on", gam / BEAM_C),
              ("ob1", "Open beam, one 60 s frame", ob1 / BEAM_C),
              ("ob10", "Open beam, 10 × 60 s", ob10 / (NF * BEAM_C))]
    for key, title, img in panels:
        fig, ax = plt.subplots(figsize=(4.6, 4.0))
        show(ax, img, 900, 900, title=title, label="signal / open beam")
        save(fig, f"source_{key}.png", dpi=160)


# ---------------------------------------------------------------- 3. splash autocorrelation
def splash_acf(fm):
    sl = (slice(768, 1280), slice(768, 1280))
    ob = load_stack("ob_far", 20)[:, sl[0], sl[1]]
    mean = ob.mean(0)
    rng = np.random.default_rng(3)
    yy0, xx0 = 768, 768
    T = np.ones((512, 512), np.float32)
    sim = fm.simulate(T, 0.0, 2, yy0, xx0, rng, return_frames=True)["noisy"]

    # binned variance / independent-pixel variance, from the Step 1 validation (01b/output/summary.txt)
    txt = (REPO / "extracted-noise-distribution" / "01b_neutron_splash" / "output" / "summary.txt").read_text()
    far = txt.split("== close")[0]
    def grab(tag):
        line = [l for l in far.splitlines() if f"binned var / independent (b=1,2,4,8) {tag}:" in l][0]
        return json.loads(line.split(":", 1)[1].strip())
    STATS["binvar"] = {"b": [1, 2, 4, 8], "real": grab("real"), "splash": grab("splash"), "per_pixel": grab("per-pixel")}
    # visual: real frame vs simulated frame vs independent-pixel Poisson, 64 px zoom
    z = (slice(200, 264), slice(200, 264))
    lam = mean[z] - fm.offset[sl][z]
    pois = 1.05 * rng.poisson(np.clip(lam, 0, None) / 1.05)          # per-pixel model: var = 1.05 x mean (same variance)
    panels = [("real", "Real frame (60 s)", (ob[0] - fm.offset[sl])[z]),
              ("model", "Splash model", sim[0][z] - fm.offset[sl][z]),
              ("poisson", "Independent pixels (wrong)", pois)]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for a, (k, t, img) in zip(ax, panels):
        show(a, img / (2 * BEAM_C), 968, 968, title=t, cbar=(k == "poisson"), label="signal / (2 × open beam)")
    save(fig, "splash_compare.png", dpi=160)


# ---------------------------------------------------------------- 4. synthetic vs real (water)
def synth_vs_real(fm):
    d = np.load(REPO / "training" / "output" / "real_water.npz")
    y0, y1, x0, x1 = 850, 1350, 450, 1100
    Tref = np.nan_to_num(d["T_ref"][y0:y1, x0:x1], nan=1.0)
    Tobj = ndimage.gaussian_filter(ndimage.median_filter(Tref, 3), 1.0)
    rng = np.random.default_rng(11)
    p = fm.pair(Tobj, z_cm=0.0, n_frames=NF, y0=y0, x0=x0, rng=rng)
    Tsyn = p["T_noisy"]; Tcl = p["T_clean"]
    Treal = d["naive"][y0:y1, x0:x1]
    panels = [("clean", "Clean (noise-free model)", Tcl), ("synthetic", "Synthetic noisy, 10 × 60 s", Tsyn),
              ("real", "Real, 10 × 60 s", Treal)]
    for k, t, img in panels:
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        show(ax, img, x0, y0, title=t)
        save(fig, f"compare_{k}.png", dpi=160)
    # histograms in two flat regions: open frame (top) and the middle water step
    reg_open = (slice(1310 - y0, 1345 - y0), slice(560 - x0, 950 - x0))
    reg_w = (slice(1110 - y0, 1180 - y0), slice(600 - x0, 940 - x0))
    bins = np.linspace(0, 1.6, 65)
    hist = {"bins": ((bins[1:] + bins[:-1]) / 2).round(4).tolist()}
    for name, rg in (("open", reg_open), ("water", reg_w)):
        for src, img in (("real", Treal), ("synthetic", Tsyn)):
            v = img[rg]; v = v[np.isfinite(v)]
            hist[f"{name}_{src}"] = (np.histogram(v, bins)[0] / v.size).round(5).tolist()
            hist[f"{name}_{src}_sd"] = float(1.4826 * np.median(np.abs(v - np.median(v))))
            hist[f"{name}_{src}_mean"] = float(np.mean(v))
    STATS["hist"] = hist


# ---------------------------------------------------------------- 5. training pairs
def training_pairs(model):
    V = REPO / "training" / "output" / "data" / "val"
    noisy, clean, ob = (np.load(V / f"{k}.npy", mmap_mode="r") for k in ("noisy", "clean", "ob"))
    idx = [69, 115, 243]
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.4))
    for j, i in enumerate(idx):
        o = np.maximum(np.asarray(ob[i]), 0.05)
        show(ax[0, j], np.asarray(noisy[i]) / o, title="noisy input", cbar=False)
        show(ax[1, j], np.asarray(clean[i]) / o, title="clean target", cbar=(j == 2), label="signal / open beam")
    save(fig, "training_pairs.png", dpi=150)
    # one pair with network output
    i = 115
    o = np.maximum(np.asarray(ob[i]), 0.05)
    with torch.no_grad():
        out = model(torch.from_numpy(np.asarray(noisy[i:i + 1]).copy())[:, None].to(next(model.parameters()).device))
    out = out.float().cpu().numpy()[0, 0]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for a, (t, img) in zip(ax, (("noisy input", noisy[i]), ("network output", out), ("clean target", clean[i]))):
        show(a, np.asarray(img) / o, title=t, cbar=(t == "clean target"), label="signal / open beam")
    save(fig, "synthetic_net.png", dpi=150)


# ---------------------------------------------------------------- 6. real results
def real_results():
    cols = [("naive", "Naive, 10 × 60 s"), ("median", "Median of 10 frames"),
            ("net", "Network, 10 × 60 s"), ("T_ref", "Reference (long)")]
    zooms = {"water": (850, 1350, 450, 1100), "cd_edge": (760, 1010, 440, 760),
             "psi": (840, 1240, 900, 1300), "furret": (850, 1350, 850, 1350)}
    for name, (y0, y1, x0, x1) in zooms.items():
        d = np.load(REPO / "training" / "output" / f"real_{name}.npz")
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.6 if (x1 - x0) > 1.2 * (y1 - y0) else 4.9))
        for j, (k, t) in enumerate(cols):
            show(ax[j], np.nan_to_num(d[k][y0:y1, x0:x1], nan=0), x0, y0, title=t, cbar=(j == 3))
            if j:
                ax[j].set_ylabel("")
        save(fig, f"real_{name}.png", dpi=140)
    # PSI line-pair profile
    d = np.load(REPO / "training" / "output" / "real_psi.npz")
    rows = slice(880, 930)
    x = np.arange(900, 1300)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for k, t, c, lw in (("median", "median of 10 frames", "#9AA5B1", 1.0), ("T_ref", "reference", "#222222", 1.2),
                        ("net", "network", BLUE, 2.0)):
        ax.plot(x * PX, np.nanmean(d[k][rows, 900:1300], 0), color=c, lw=lw, label=t)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("T (mean over 5 mm of strip)")
    ax.set_title("PSI line pairs: coarser groups kept, finest group (x ≈ 95–100 mm) flattened")
    ax.legend(frameon=False, ncol=3, loc="lower left"); ax.grid(alpha=0.3); ax.set_ylim(0.45, 1.0)
    save(fig, "psi_profile.png", dpi=150)


# ---------------------------------------------------------------- 7. title strip
def title_strip():
    d = np.load(REPO / "training" / "output" / "real_water.npz")
    y0, y1, x0, x1 = 850, 1350, 450, 1100
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    show(ax[0], np.nan_to_num(d["naive"][y0:y1, x0:x1]), x0, y0, title="Measured, 10 × 60 s", cbar=False)
    show(ax[1], np.nan_to_num(d["net"][y0:y1, x0:x1]), x0, y0, title="Denoised", cbar=True)
    ax[1].set_ylabel("")
    save(fig, "title_water.png", dpi=150)
    # exposure series: 1, 10 frames and the 50-frame reference
    st = load_stack("water", 10)
    fm_off = ForwardModel().offset
    obm = masked_mean_var(load_stack("ob_far", 30))[0] - fm_off
    sl = (slice(y0, y1), slice(x0, x1))
    one = (st[0] - fm_off)[sl] / np.maximum(obm[sl], 5)
    ten = (st.sum(0) - NF * fm_off)[sl] / np.maximum(NF * obm[sl], 5)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for j, (t, img) in enumerate((("1 minute", one), ("10 minutes", ten), ("50 minutes (reference)",
                                                                           np.nan_to_num(d["T_ref"][sl])))):
        show(ax[j], img, x0, y0, title=t, cbar=(j == 2))
        if j:
            ax[j].set_ylabel("")
    save(fig, "exposure_series.png", dpi=140)


def main():
    fm = ForwardModel()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(REPO / "training" / "output" / "run" / "best.pt", weights_only=False, map_location=dev)
    model = Dilated2d().to(dev).eval(); model.load_state_dict(ck["model"])
    layer_build(fm)
    noise_sources(fm)
    splash_acf(fm)
    synth_vs_real(fm)
    training_pairs(model)
    real_results()
    title_strip()
    (OUT / "stats.json").write_text(json.dumps(STATS, indent=1))
    print("stats ->", OUT / "stats.json")


if __name__ == "__main__":
    main()
