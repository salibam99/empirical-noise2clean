"""Figures of synthetic training pairs (validation split, never trained on).

One PNG per sample in report/images/training_pairs/: noisy input (10 x 60 s sum),
clean target, both as T (divided by the clean OB of the window), the network
output if a checkpoint exists, and its error. Plus an overview sheet.

Run from the repo root:  python training/make_pair_figures.py [--n 16]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Dilated2d  # noqa: E402

REPO = HERE.parent
DATA = HERE / "output" / "data" / "val"
OUT = REPO / "report" / "images" / "training_pairs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ckpt", default=str(HERE / "output" / "run" / "best.pt"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    noisy, clean, ob = (np.load(DATA / f"{k}.npy", mmap_mode="r") for k in ("noisy", "clean", "ob"))
    meta = np.load(DATA / "meta.npy")
    model = None
    if Path(a.ckpt).exists():
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = Dilated2d().to(dev).eval()
        model.load_state_dict(torch.load(a.ckpt, weights_only=False, map_location=dev)["model"])
    # pick samples inside the beam (ob > 0.3 over most of the window), varied kinds
    good = [i for i in range(len(noisy)) if np.mean(ob[i] > 0.3) > 0.9]
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(good, min(a.n, len(good)), replace=False))
    ncol = 5 if model is not None else 3
    sheet, sax = plt.subplots(len(pick), ncol, figsize=(4 * ncol, 4 * len(pick)))
    for r, i in enumerate(pick):
        x, c, o = np.array(noisy[i]), np.array(clean[i]), np.array(ob[i])
        z, y0, x0, is_ob = meta[i]
        Tn, Tc = x / np.maximum(o, 0.05), c / np.maximum(o, 0.05)
        panels = [(Tn, "noisy input (10 × 60 s) / clean OB"), (Tc, "clean target / clean OB")]
        if model is not None:
            with torch.no_grad():
                y = model(torch.from_numpy(x)[None, None].to(next(model.parameters()).device)).float().cpu().numpy()[0, 0]
            Td = y / np.maximum(o, 0.05)
            panels += [(Td, "network output / clean OB"), (Td - Tc, "output − target (T)")]
        panels.insert(2, (Tn - Tc, "noisy − target (T)"))
        lo, hi = np.percentile(Tc, [0.5, 99.5]); lo, hi = min(lo, 0.0), max(hi, 1.05)
        title = f"val #{i}: {'open beam' if is_ob else 'scene'}, z = {z:.1f} cm, window at (y {int(y0)}, x {int(x0)})"
        fig, ax = plt.subplots(1, ncol, figsize=(5 * ncol, 5.2))
        for axes in (ax, sax[r]):
            for k, (img, t) in enumerate(panels):
                if "−" in t:
                    axes[k].imshow(img, origin="lower", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
                else:
                    axes[k].imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi)
                axes[k].set_title(t, fontsize=9); axes[k].set_xticks([]); axes[k].set_yticks([])
        fig.suptitle(title); fig.tight_layout(); fig.savefig(OUT / f"pair_{i:03d}.png", dpi=80); plt.close(fig)
        sax[r, 0].set_ylabel(f"#{i} z={z:.1f}", fontsize=9)
    sheet.tight_layout(); sheet.savefig(OUT / "overview.png", dpi=55); plt.close(sheet)
    print(f"{len(pick)} pairs -> {OUT}")


if __name__ == "__main__":
    main()
