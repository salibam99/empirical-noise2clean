"""How long must we irradiate to recover the fine line pairs of the PSI test pattern?

Data: NI_02_10_2026, PSI test pattern, 15 x 60 s (far position), own OB and DC (15 x 60 s).

1. Measurement. Along the line-pair strip (rows 800-950) the local pitch and the
   modulation amplitude of the slots are measured in sliding 48 px windows, frame by frame
   (gamma spots masked). Amplitude = fundamental Fourier coefficient at the local pitch;
   its frame-to-frame spread gives the noise of ONE 60 s frame, sigma_1. With N frames
   the noise is sigma_1 / sqrt(N) (checked: independent frames).
2. Model. Fit amplitude(pitch) = (2/pi) * dT * MTF_splash(1/p) * exp(-2 pi^2 s^2 / p^2):
   dT = slot depth in T, s = blur beyond contact (object distance). This predicts the
   contrast of groups too fine to be measured.
3. Synthetic check + network. Gratings of 4-20 px pitch with the fitted depth and blur go
   through the forward model (10 x 60 s, many noise realizations). For the raw pipeline
   (gamma-masked mean) and for the trained network: amplitude kept and its noise.
4. Required exposure for a pitch p, signal amplitude A, noise of one 10-min image s10:
       t = 10 min * (k * s10 / A)^2
   k = 5 on one window (48 px wide x 15 mm of strip): "group detected";
   k = 3 on one line pair over 2 mm of strip length: "each line pair visible".
   With the network, longer exposures = average of the network outputs of successive
   10-min blocks (the network is trained for 10 x 60 s inputs).
5. Pictures: simulated fine groups at 10 min, 1 h, 4 h and 16 h, raw and network.

Run from the repo root:  python fine_structure/psi_fine_structure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage, optimize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "extracted-noise-distribution"))
sys.path.insert(0, str(REPO / "forward_model"))
sys.path.insert(0, str(REPO / "training"))
from common import DATA, STACKS, load_stack, masked_mean_var  # noqa: E402
from forward import ForwardModel, sigma_g  # noqa: E402
from model import Dilated2d, denoise  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
STACKS["psi_obj"] = DATA / "NI_02_10_2026" / "PSI_test_pattern_15x_60spf"
STACKS["psi_ob"] = DATA / "NI_02_10_2026" / "OB_15x_60spf"
STACKS["psi_dc"] = DATA / "NI_02_10_2026" / "DC_15x_60spf"

ROWS = slice(800, 950)            # central 15 mm of the slots (slots span y ~ 785-965)
WIN = 48                          # analysis window along x (px)
PX = 0.1                          # mm per pixel
SCALE = 514.0                     # network units (training/make_dataset.py)
PITCHES = [4, 5, 6, 7, 8, 10, 12, 14, 17, 20]
LINES = []


def log(s=""):
    print(s); LINES.append(s)


# ------------------------------------------------------------------ helpers
def mtf_splash(fm, f):
    lsf = fm.psf.sum(0); n = 4096
    M = np.abs(np.fft.rfft(lsf, n)); M /= M[0]
    return np.interp(f, np.fft.rfftfreq(n), M)


def coeffs(profiles, x0, f):
    """Complex fundamental coefficient (amplitude units) of each profile in the window."""
    xx = np.arange(x0, x0 + WIN); w = np.hanning(WIN)
    seg = profiles[:, x0:x0 + WIN]
    seg = seg - np.nanmean(seg, 1, keepdims=True)
    return 2 * (np.nan_to_num(seg) * w) @ np.exp(-2j * np.pi * f * xx) / w.sum()


def amp_noise(C):
    """Amplitude of the mean coefficient and the per-realization noise of one component."""
    m = C.mean()
    return np.abs(m), np.sqrt((np.abs(C - m) ** 2).mean() / 2)


def strip_profiles(frames, dc, ob):
    """Per-frame T profile along x (rows averaged), gamma spots and their rims masked."""
    med = np.median(frames, 0)
    sd = 1.4826 * np.median(np.abs(frames - med), 0); sd = np.maximum(sd, np.median(sd))
    out = []
    for f in frames:
        m = ndimage.binary_dilation((f - med) > 6 * sd, iterations=2)
        t = (f - dc) / np.maximum(ob, 5); t[m] = np.nan
        out.append(np.nanmean(t, 0))
    return np.array(out)


# ------------------------------------------------------------------ 1. measurement
def measure(fm):
    o = load_stack("psi_obj")[:, ROWS]; b = load_stack("psi_ob")
    dc = np.median(load_stack("psi_dc"), 0)
    ob = (masked_mean_var(b)[0] - dc)[ROWS]
    prof = strip_profiles(o, dc[ROWS], ob)                       # (15, 2048)
    fgrid = np.linspace(1 / 60, 0.33, 700)
    res = []
    for xc in range(800, 1290, 8):
        x0 = xc - WIN // 2
        C = np.array([coeffs(prof, x0, f) for f in fgrid]).T     # (15, nf)
        m = C.mean(0)
        power = np.abs(m) ** 2 - (np.abs(C - m) ** 2).mean(0) / len(C)   # unbiased
        k = np.argmax(power); A, s1 = amp_noise(C[:, k])
        res.append((xc, 1 / fgrid[k], A, s1, A / (s1 / np.sqrt(len(C)))))
    res = np.array(res)
    log("1. Measured on the real PSI pattern (15 x 60 s), window 48 px x 15 mm of slot length")
    log("   x (px)  pitch (px)  amplitude (T)  noise of 1 frame  SNR in 15 min")
    for r in res[::2]:
        log(f"   {r[0]:5.0f}   {r[1]:6.1f}      {r[2]:.4f}         {r[3]:.4f}         {r[4]:5.1f}")
    return res, prof


# ------------------------------------------------------------------ 2. model fit
def fit(fm, res):
    ok = (res[:, 4] > 8) & (res[:, 1] < 22)                     # well-measured windows
    p, A = res[ok, 1], res[ok, 2]

    def model(par, p):
        dT, s = par
        f = 1 / p
        return 2 / np.pi * dT * mtf_splash(fm, f) * np.exp(-2 * np.pi ** 2 * (sigma_g(0) ** 2 + s ** 2) * f ** 2)
    r = optimize.least_squares(lambda q: model(q, p) - A, [0.2, 1.0], bounds=([0.02, 0], [0.5, 6]))
    dT, s = r.x
    z = s / 0.354                                                 # cm, from sigma_g(z) of the Cd edge
    log(f"\n2. Fit amplitude(pitch): slot depth dT = {dT:.3f} (T), extra blur s = {s:.2f} px "
        f"(object ~{z:.1f} cm from the scintillator if purely geometric); rms {np.sqrt(np.mean(r.fun ** 2)):.4f}")
    return dT, s, model, ok


# ------------------------------------------------------------------ 3. synthetic gratings
PLATE_T = 0.75                    # T of the PSI plate around the slots (measured 0.72-0.75)


def grating_T(dT, s, pitch, h=192, w=WIN * 4):
    """Slots (T = PLATE_T + dT) in a plate (T = PLATE_T), 50 % duty, along x; extra blur s applied."""
    x = np.arange(w * 8) / 8.0
    slot = ((x % pitch) < pitch / 2).astype(np.float32)
    row = slot.reshape(w, 8).mean(1)
    T = np.tile(PLATE_T + dT * row, (h, 1)).astype(np.float32)
    return ndimage.gaussian_filter1d(T, s, axis=1, mode="nearest") if s > 0 else T


def simulate(fm, model_net, dT, s, nreal=24, rng=0):
    rng = np.random.default_rng(rng)
    out = {}
    y0, x0 = 900, 900
    for p in PITCHES:
        T = grating_T(dT, s, p)
        clean_ob = None
        Craw, Cnet, Ccl = [], [], []
        for _ in range(nreal):
            sim = fm.simulate(T, 0.0, 10, y0, x0, rng, return_frames=True)
            frames = sim["noisy"]
            if clean_ob is None:
                ob = fm.simulate(np.ones_like(T), 0.0, 1, y0, x0, rng)
                clean_ob = ob["clean"] - fm.offset[y0:y0 + T.shape[0], x0:x0 + T.shape[1]]   # 1 frame, noise-free
                off = fm.offset[y0:y0 + T.shape[0], x0:x0 + T.shape[1]]
                Tcl = (sim["clean"] / 10 - off) / clean_ob
            rows = slice(21, 171)                                     # 150 rows, away from the edges
            prof = strip_profiles(frames[:, rows], off[rows], clean_ob[rows]).mean(0, keepdims=True)
            with torch.no_grad():
                net = denoise(model_net, (frames.sum(0) - 10 * off) / SCALE, tta=8) * SCALE / 10
            pnet = (net / clean_ob)[rows].mean(0, keepdims=True)
            xw = T.shape[1] // 2 - WIN // 2
            Craw.append(coeffs(prof, xw, 1 / p)[0]); Cnet.append(coeffs(pnet, xw, 1 / p)[0])
            Ccl.append(coeffs(Tcl[rows].mean(0, keepdims=True), xw, 1 / p)[0])
        a_cl = np.abs(np.mean(Ccl))
        a_raw, s_raw = amp_noise(np.array(Craw)); a_net, s_net = amp_noise(np.array(Cnet))
        out[p] = dict(clean=a_cl, raw=a_raw, s_raw=s_raw, net=a_net, s_net=s_net)
    return out


# ------------------------------------------------------------------ 4. required exposure
def minutes(A, s10, k, area_factor=1.0):
    """10-min noise s10 on the standard window; area_factor = window area / feature area."""
    return 10.0 * (k * s10 / np.maximum(A, 1e-9)) ** 2 * area_factor


def main():
    fm = ForwardModel()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(REPO / "training" / "output" / "run" / "best.pt", weights_only=False, map_location=dev)
    net = Dilated2d().to(dev).eval(); net.load_state_dict(ck["model"])

    res, prof = measure(fm)
    dT, s, model, ok = fit(fm, res)
    sim = simulate(fm, net, dT, s)

    log("\n3. Synthetic gratings (fitted depth and blur), 10 x 60 s, 24 noise realizations, same window")
    log("   pitch  clean amp | raw: amp   noise(10 min) | network: amp (kept)   noise(10 min)")
    for p in PITCHES:
        d = sim[p]
        log(f"   {p:4d}   {d['clean']:.4f}   |  {d['raw']:.4f}   {d['s_raw']:.4f}      |  "
            f"{d['net']:.4f} ({d['net'] / d['clean']:4.0%})   {d['s_net']:.4f}")
    # check simulation against the real noise (1 frame -> 10 frames)
    real_s10 = np.median(res[ok, 3]) / np.sqrt(10)
    log(f"   check: real noise of a 10-min image on the window {real_s10:.4f}, "
        f"simulated raw {np.median([sim[p]['s_raw'] for p in PITCHES if p >= 8]):.4f}")

    # required time
    line_area = lambda p: (WIN * 150) / (p * 20)                  # noqa: E731  one line pair x 2 mm
    log("\n4. Required exposure (minutes), far position, long open beam")
    log("   pitch (px / mm / lp/mm) | group detected (k=5)  raw   network | each line pair visible over 2 mm (k=3)  raw   network")
    rows = []
    for p in PITCHES:
        d = sim[p]
        A_raw = float(model((dT, s), p))                          # raw pipeline is unbiased: fitted contrast
        # network: amplitude must stand above the error of its own estimate (24 realizations)
        net_ok = d["net"] > 3 * d["s_net"] / np.sqrt(24)
        t_det_raw = minutes(A_raw, d["s_raw"], 5)
        t_det_net = minutes(d["net"], d["s_net"], 5) if net_ok else np.inf
        t_vis_raw = minutes(A_raw, d["s_raw"], 3, line_area(p))
        t_vis_net = minutes(d["net"], d["s_net"], 3, line_area(p)) if net_ok else np.inf
        rows.append((p, t_det_raw, t_det_net, t_vis_raw, t_vis_net, d["net"] / d["clean"]))
        log(f"   {p:4d} / {p * PX:.1f} / {10 / p:4.2f}    | {fmt(t_det_raw):>9s}  {fmt(t_det_net):>9s}   "
            f"| {fmt(t_vis_raw):>12s}  {fmt(t_vis_net):>9s}")
    rows = np.array(rows)
    np.save(OUT / "required_minutes.npy", rows)
    log("\n   Same, raw pipeline, if the pattern were ON the scintillator (no extra blur, s = 0):")
    log("   pitch | group detected | each line pair visible")
    for p in PITCHES:
        d = sim[p]
        gain = np.exp(2 * np.pi ** 2 * s ** 2 / p ** 2)          # amplitude gain without the extra blur
        A0 = float(model((dT, s), p)) * gain
        log(f"   {p:4d}  | {fmt(minutes(A0, d['s_raw'], 5)):>9s}      | {fmt(minutes(A0, d['s_raw'], 3, line_area(p))):>9s}")
    real_net_transfer()

    figures(fm, net, res, ok, model, dT, s, sim, rows)
    (OUT / "psi_fine_structure.txt").write_text("\n".join(LINES) + "\n")


def real_net_transfer():
    """Contrast kept by the network on the REAL PSI image (10-frame input, training/evaluate_real.py)
    vs the 15-frame mean, same windows."""
    d = np.load(REPO / "training" / "output" / "real_psi.npz")
    o = load_stack("psi_obj")[:, ROWS]; b = load_stack("psi_ob")
    dc = np.median(load_stack("psi_dc"), 0)
    ob = (masked_mean_var(b)[0] - dc)[ROWS]
    P = strip_profiles(o, dc[ROWS], ob).mean(0, keepdims=True)
    log("\n5. Network on the REAL PSI image (input frames 0-9) vs the 15-frame mean, same windows")
    log("   x (px)  pitch  15-frame amp  network amp  kept")
    for xc, p in ((960, 8.1), (976, 8.3), (1008, 9.9), (1024, 10.6), (1056, 11.9), (1104, 14.2),
                  (1152, 17.1), (1216, 20.1)):
        x0 = xc - WIN // 2
        a15 = np.abs(coeffs(P, x0, 1 / p)[0])
        an = np.abs(coeffs(np.nanmean(d["net"][ROWS], 0, keepdims=True), x0, 1 / p)[0])
        log(f"   {xc:5d}  {p:5.1f}    {a15:.4f}       {an:.4f}     {an / a15:4.0%}")


def fmt(m):
    if not np.isfinite(m):
        return "not recovered"
    if m < 60:
        return f"{m:.0f} min"
    if m < 48 * 60:
        return f"{m / 60:.1f} h"
    return f"{m / 1440:.0f} d"


# ------------------------------------------------------------------ 5. figures
def figures(fm, net, res, ok, model, dT, s, sim, rows):
    # (a) measured amplitude vs pitch + model + noise floor
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    pp = np.linspace(3.5, 22, 200)
    ax[0].plot(res[:, 1], res[:, 2], "o", color="0.6", ms=4, label="all windows (15 min)")
    ax[0].plot(res[ok, 1], res[ok, 2], "o", color="#1F3864", ms=5, label="well-measured windows")
    ax[0].plot(pp, model((dT, s), pp), "-", color="#C0392B", label=f"model: depth {dT:.2f}, extra blur {s:.1f} px")
    ax[0].plot(pp, 3 * np.median(res[:, 3]) / np.sqrt(15) * np.ones_like(pp), "k--", lw=1, label="3 × noise, 15 min")
    ax[0].set_xlabel("pitch (px; 10 px = 1 mm)"); ax[0].set_ylabel("slot modulation amplitude (T)")
    ax[0].set_title("Real PSI pattern: contrast vs pitch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_xlim(3, 24)
    p = rows[:, 0]
    for j, lab, c, ls in ((1, "group detected, raw", "#9AA5B1", "-"), (2, "group detected, network", "#1F3864", "-"),
                          (3, "each line pair visible, raw", "#9AA5B1", "--"),
                          (4, "each line pair visible, network", "#1F3864", "--")):
        fin = np.isfinite(rows[:, j])
        ax[1].semilogy(p[fin], rows[fin, j], ls, marker="o", color=c, label=lab)
    for t, lab in ((10, "10 min"), (60, "1 h"), (600, "10 h"), (1440 * 7, "1 week")):
        ax[1].axhline(t, color="0.85", lw=0.8); ax[1].text(19.6, t * 1.08, lab, ha="right", fontsize=9, color="0.4")
    ax[1].set_xlabel("pitch (px; 10 px = 1 mm)"); ax[1].set_ylabel("required exposure (min)")
    ax[1].set_title("How long to see a line-pair group (far position)\n(network curves stop where it removes the strips)")
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "psi_required_exposure.png", dpi=110); plt.close(fig)

    # (b) simulated fine groups at several exposures, raw and network
    rng = np.random.default_rng(5)
    pitches = [5, 6, 8, 10]
    h, gw = 96, 96
    T = np.concatenate([grating_T(dT, s, p, h=h, w=gw) for p in pitches], 1)
    Tsharp = np.concatenate([grating_T(dT, 0, p, h=h, w=gw) for p in pitches], 1)
    y0, x0 = 900, 820
    off = fm.offset[y0:y0 + h, x0:x0 + T.shape[1]]
    ob = fm.simulate(np.ones_like(T), 0.0, 1, y0, x0, rng)["clean"] - off
    Tcl = (fm.simulate(T, 0.0, 1, y0, x0, rng)["clean"] - off) / ob
    expos = [(1, "10 min"), (6, "1 h"), (24, "4 h"), (96, "16 h")]
    acc_raw, acc_net, nb, blocks = 0, 0, 0, {}
    for target, lab in expos:
        while nb < target:
            fr = fm.simulate(T, 0.0, 10, y0, x0, rng, return_frames=True)["noisy"]
            med = np.median(fr, 0); sd = np.maximum(1.4826 * np.median(np.abs(fr - med), 0), 3)
            msk = np.array([ndimage.binary_dilation(f - med > 6 * sd, iterations=2) for f in fr])
            raw = np.where(msk, np.nan, fr - off).astype(np.float64)
            acc_raw = acc_raw + np.nan_to_num(np.nanmean(raw, 0), nan=0)
            with torch.no_grad():
                acc_net = acc_net + denoise(net, (fr.sum(0) - 10 * off) / SCALE, tta=8) * SCALE / 10
            nb += 1
        blocks[lab] = (acc_raw / nb / ob, acc_net / nb / ob)
    ext = [x0 * PX, (x0 + T.shape[1]) * PX, y0 * PX, (y0 + h) * PX]
    panels = [[("object: sharp slots", Tsharp), ("clean image, blurred as recorded", Tcl)]]
    for target, lab in expos:
        panels.append([(f"raw (gamma-masked mean), {lab}", blocks[lab][0]),
                       (f"network (mean of 10-min outputs), {lab}", blocks[lab][1])])
    for vmin, vmax, name in ((0, 1, "psi_fine_groups_vs_exposure.png"),
                             (0.6, 1.0, "psi_fine_groups_vs_exposure_stretched.png")):
        fig, ax = plt.subplots(len(panels), 2, figsize=(15, 2.75 * len(panels)), constrained_layout=True)
        for i, row in enumerate(panels):
            for j, (t, img) in enumerate(row):
                im = ax[i, j].imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, extent=ext)
                ax[i, j].set_title(t, fontsize=11)
                ax[i, j].set_xlabel("x (mm)"); ax[i, j].set_ylabel("y (mm)")
                ax[i, j].set_xticks([(x0 + gw / 2 + gw * k) * PX for k in range(len(pitches))])
                ax[i, j].set_xticklabels([f"{(x0 + gw / 2 + gw * k) * PX:.0f}\npitch {p * PX:.1f} mm"
                                          for k, p in enumerate(pitches)], fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01,
                     label="T" if vmin == 0 else f"T (grey range stretched to {vmin}–{vmax})")
        fig.savefig(FIG / name, dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
