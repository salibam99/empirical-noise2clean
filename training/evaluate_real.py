"""Step 6c: apply the trained denoiser to REAL images and compare in transmission.

Per scene: input = sum of the first 10 x 60 s frames (object and OB alike);
reference = gamma-masked mean of the remaining frames (object and OB).
Methods compared, all as T = obj / OB:
  naive   sums of 10 frames (gammas in)
  median  per-pixel median of the 10 frames (user's pipeline)
  net     denoised object / denoised OB (this model)
Metrics in flat regions inside the beam field, per T level: bias and sd of
(T_method - T_ref), with the reference's own noise (split half) given for scale;
10-90 % edge width on the Cd sheet edges (z ~ 0 end); full images and zooms.

Run from the repo root:  python training/evaluate_real.py [--ckpt training/output/run/best.pt]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "extracted-noise-distribution"))
sys.path.insert(0, str(REPO / "forward_model"))
sys.path.insert(0, str(HERE))
from common import DATA, STACKS, load_stack, masked_mean_var  # noqa: E402
from forward import ForwardModel  # noqa: E402
import cd_edge_blur as ceb  # noqa: E402
from model import Dilated2d, denoise  # noqa: E402
from make_dataset import SCALE  # noqa: E402

FIG = REPO / "report" / "images" / "real_denoised"; FIG.mkdir(parents=True, exist_ok=True)
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
STACKS["water"] = DATA / "NI-noise-extraction" / "water_samples"
STACKS["psi_obj"] = DATA / "NI_02_10_2026" / "PSI_test_pattern_15x_60spf"
STACKS["psi_ob"] = DATA / "NI_02_10_2026" / "OB_15x_60spf"
STACKS["psi_dc"] = DATA / "NI_02_10_2026" / "DC_15x_60spf"
STACKS["furret"] = DATA / "NI_02_10_2026" / "Furret_15x_60spf"
STACKS["cd_tilted_close"] = DATA / "NI_12_08_2026" / "Cd_tilted"
STACKS["alu_fine_close"] = DATA / "NI_12_08_2026" / "Alu_fine_steps"
# scene -> (object stack, OB stack, dark: "model" = NI_11_08 offset map, else a DC stack)
SCENES = {"cd_edge": ("cd_edge", "ob_far", "model"), "pe_steps": ("pe_steps", "ob_far", "model"),
          "water": ("water", "ob_far", "model"), "psi": ("psi_obj", "psi_ob", "psi_dc"),
          "furret": ("furret", "psi_ob", "psi_dc"),
          "cd_tilted_close": ("cd_tilted_close", "ob_close", "model"),
          "alu_fine_close": ("alu_fine_close", "ob_close", "model")}
FIELD = (slice(340, 1640), slice(360, 1670))
T_BINS = [(0.06, 0.20, "Cd-like"), (0.20, 0.45, "dark"), (0.45, 0.80, "medium"), (0.80, 0.93, "weak"),
          (0.93, 1.20, "open")]
NIN = 10


def T_of(o, b, floor):
    return np.where(b > floor, o / np.maximum(b, floor), np.nan)


def run_scene(name, obj, ob, off, model, tta):
    floor = 0.2 * np.percentile(masked_mean_var(ob[NIN:])[0] - off, 99)
    o_in, b_in = obj[:NIN].sum(0) - NIN * off, ob[:NIN].sum(0) - NIN * off
    Tn = T_of(o_in, b_in, NIN * floor)
    Tm = T_of(np.median(obj[:NIN], 0) - off, np.median(ob[:NIN], 0) - off, floor)
    o_d = denoise(model, o_in / SCALE, tta=tta) * SCALE
    b_d = denoise(model, b_in / SCALE, tta=tta) * SCALE
    Td = T_of(o_d, b_d, NIN * floor)
    ref_o = masked_mean_var(obj[NIN:])[0] - off; ref_b = masked_mean_var(ob[NIN:])[0] - off
    Tr = T_of(ref_o, ref_b, floor)
    # reference's own noise: split the reference frames in two halves
    k = (len(obj) - NIN) // 2
    TA = T_of(masked_mean_var(obj[NIN:NIN + k])[0] - off, ref_b, floor)
    TB = T_of(masked_mean_var(obj[NIN + k:NIN + 2 * k])[0] - off, ref_b, floor)
    Ts = ndimage.median_filter(np.nan_to_num(Tr), 9)
    inside = np.zeros(Tr.shape, bool); inside[FIELD] = True
    grad = ndimage.gaussian_gradient_magnitude(Ts, 2)
    flat = inside & (ndimage.maximum_filter(grad, 15) < 0.01) & np.isfinite(Tr)
    res = dict(T_ref=Tr, naive=Tn, median=Tm, net=Td, obj_in=o_in, obj_net=o_d, ob_net=b_d, Ts=Ts)
    # reference-free noise: a second, independent 10-frame acquisition (frames 10-19)
    rep = None
    if len(obj) >= 2 * NIN and len(ob) >= 2 * NIN:
        s2 = slice(NIN, 2 * NIN)
        o2, b2 = obj[s2].sum(0) - NIN * off, ob[s2].sum(0) - NIN * off
        rep = dict(naive=T_of(o2, b2, NIN * floor),
                   median=T_of(np.median(obj[s2], 0) - off, np.median(ob[s2], 0) - off, floor),
                   net=T_of(denoise(model, o2 / SCALE, tta=tta) * SCALE, denoise(model, b2 / SCALE, tta=tta) * SCALE,
                            NIN * floor))
    rows = []
    for lo, hi, lab in T_BINS:
        sel = flat & (Ts >= lo) & (Ts < hi)
        if sel.sum() < 2000:
            continue
        ref_sd = 1.4826 * np.nanmedian(np.abs((TA - TB)[sel])) / 2       # sd of the full reference
        r = dict(bin=lab, n=int(sel.sum()), T=float(np.nanmean(Tr[sel])), ref_sd=float(ref_sd))
        for m in ("naive", "median", "net"):
            e = (res[m] - Tr)[sel]; e = e[np.isfinite(e)]
            sd = 1.4826 * np.median(np.abs(e - np.median(e)))
            r[m] = dict(bias=float(np.mean(e)), sd=float(sd), sd_corr=float(np.sqrt(max(sd ** 2 - ref_sd ** 2, 0))),
                        out=float(np.mean(np.abs(e) > 0.1)))
            if rep is not None:
                d = (res[m] - rep[m])[sel]; d = d[np.isfinite(d)]
                r[m]["rep_sd"] = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
        rows.append(r)
    return res, rows


def edge_widths(res):
    out = {}
    for ename, (rs, cs, orient) in ceb.EDGES.items():
        a, b, _, _ = ceb.edge_line(np.nan_to_num(res["T_ref"]), rs, cs, orient)
        for m in ("T_ref", "naive", "median", "net"):
            sub = np.nan_to_num(res[m][rs, cs])
            sub = np.clip(sub, -0.5, 2.0)
            d = ceb.signed_distance(sub.shape, a, b, orient)
            x, e, _ = ceb.esf(sub, d)
            out[(ename, m)] = ceb.width_10_90(x, e)
    return out


def figure(name, res, zoom):
    (y0, y1), (x0, x1) = zoom
    fig, ax = plt.subplots(2, 4, figsize=(26, 13))
    for j, (m, t) in enumerate((("T_ref", "reference (mean of the other frames)"), ("naive", "naive, 10 × 60 s"),
                                ("median", "median of 10 frames"), ("net", "denoised (synthetic-trained net)"))):
        img = res[m]
        ax[0, j].imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1.15); ax[0, j].set_title(f"{name}: {t}")
        ax[1, j].imshow(img[y0:y1, x0:x1], origin="lower", cmap="gray", extent=[x0, x1, y0, y1],
                        vmin=np.nanpercentile(res["T_ref"][y0:y1, x0:x1], 1),
                        vmax=np.nanpercentile(res["T_ref"][y0:y1, x0:x1], 99))
        ax[1, j].set_title("zoom")
    fig.tight_layout(); fig.savefig(FIG / f"real_{name}.png", dpi=70); plt.close(fig)
    # residual maps: method - reference, same scale
    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    for a, m in zip(ax, ("naive", "median", "net")):
        a.imshow((res[m] - res["T_ref"])[y0:y1, x0:x1], origin="lower", cmap="RdBu_r", vmin=-0.15, vmax=0.15,
                 extent=[x0, x1, y0, y1]); a.set_title(f"{name}: {m} − reference (T)")
    fig.tight_layout(); fig.savefig(FIG / f"real_{name}_residual.png", dpi=70); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "output" / "run" / "best.pt"))
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--scenes", default=",".join(SCENES))
    a = ap.parse_args()
    torch.set_num_threads(24)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, weights_only=False, map_location=dev)
    model = Dilated2d().to(dev); model.load_state_dict(ck["model"])
    fm = ForwardModel(); off = fm.offset
    lines = [f"checkpoint {a.ckpt} (step {ck['step']})"]
    zooms = {"cd_edge": ((780, 1000), (450, 750)), "pe_steps": ((700, 1100), (600, 1000)),
             "water": ((850, 1350), (450, 1100))}
    cache = {}
    for name in a.scenes.split(","):
        so, sb, sd = SCENES[name]
        for k in (so, sb):
            if k not in cache:
                cache[k] = load_stack(k)
        obj, ob = cache[so], cache[sb]
        o_off = off if sd == "model" else np.median(load_stack(sd), 0)
        res, rows = run_scene(name, obj, ob, o_off, model, a.tta)
        np.savez_compressed(OUT / f"real_{name}.npz", **{k: v.astype(np.float32) for k, v in res.items()})
        lines.append(f"== {name}: {len(obj)} object / {len(ob)} OB frames; input {NIN}, reference the rest")
        lines.append("   bin        T      ref sd |  bias naive  median     net |  sd naive  median     net "
                     "(sd after removing the reference noise) | |err|>0.1 naive/median/net")
        for r in rows:
            lines.append(f"   {r['bin']:8s} {r['T']:.3f} {r['ref_sd']:.4f} | "
                         + " ".join(f"{r[m]['bias']:+.4f}" for m in ("naive", "median", "net")) + " | "
                         + " ".join(f"{r[m]['sd_corr']:.4f}" for m in ("naive", "median", "net")) + " | "
                         + "/".join(f"{100 * r[m]['out']:.2f}%" for m in ("naive", "median", "net"))
                         + (" | repeat sd " + " ".join(f"{r[m]['rep_sd']:.4f}" for m in ("naive", "median", "net"))
                            if "rep_sd" in r["net"] else ""))
        if name == "cd_edge":
            ew = edge_widths(res)
            for ename in ceb.EDGES:
                lines.append(f"   edge {ename}: 10-90 % width " + ", ".join(
                    f"{m} {ew[(ename, m)]:.2f}" for m in ("T_ref", "naive", "median", "net")) + " px")
        figure(name, res, zooms.get(name, ((824, 1224), (824, 1224))))
        cache.pop(so, None)
        print("\n".join(lines[-len(rows) - 3:]), flush=True)
    txt = "\n".join(lines); print(txt)
    (OUT / "evaluate_real.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
