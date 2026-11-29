"""Step 6d: evaluation on the synthetic validation set (true clean known exactly).

  - error in T units (divided by the clean OB) per clean-T level, inside the beam:
    bias and sd for the noisy input and the network output;
  - transfer of structure per object distance z: for each spatial-frequency band,
    Re<F(out) F(clean)*> / <|F(clean)|^2> on the structure (clean minus its mean).
    1 = structure kept, < 1 = blurred / removed, > 1 = sharpened;
  - residual power of (out - clean) vs frequency (what noise is left).

Run from the repo root:  python training/evaluate_synthetic.py
"""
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
FIG = REPO / "report" / "images"; FIG.mkdir(parents=True, exist_ok=True)
OUT = HERE / "output"
BINS = [(0.0, 0.2), (0.2, 0.45), (0.45, 0.8), (0.8, 0.95), (0.95, 1.5)]
ZG = [(0, 0.01, "z = 0"), (0.01, 3, "0 < z < 3 cm"), (3, 8.1, "3–8 cm")]


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(HERE / "output" / "run" / "best.pt", weights_only=False, map_location=dev)
    model = Dilated2d().to(dev).eval(); model.load_state_dict(ck["model"])
    noisy, clean, ob = (np.load(DATA / f"{k}.npy") for k in ("noisy", "clean", "ob"))
    meta = np.load(DATA / "meta.npy")
    with torch.no_grad():
        out = np.concatenate([model(torch.from_numpy(noisy[i:i + 16])[:, None].to(dev)).float().cpu().numpy()[:, 0]
                              for i in range(0, len(noisy), 16)])
    m = 16                                       # ignore borders (reflect effects)
    sl = (slice(None), slice(m, -m), slice(m, -m))
    obs = np.maximum(ob, 0.05)
    Tc, Tn, To = clean / obs, noisy / obs, out / obs
    inb = (ob > 0.3)
    lines = [f"checkpoint step {ck['step']}, {len(noisy)} validation windows (256², never trained on)"]
    lines.append("clean T bin     pixels   bias noisy   bias net |  sd noisy   sd net  (T units, inside the beam)")
    for lo, hi in BINS:
        s = inb[sl] & (Tc[sl] >= lo) & (Tc[sl] < hi)
        en, eo = (Tn - Tc)[sl][s], (To - Tc)[sl][s]
        rs = lambda e: 1.4826 * np.median(np.abs(e - np.median(e)))  # noqa: E731
        lines.append(f"  {lo:.2f}–{hi:.2f}  {s.sum():9d}   {en.mean():+.4f}    {eo.mean():+.4f} |  {rs(en):.4f}   {rs(eo):.4f}")
    # transfer per z group, on windows fully inside the beam with structure
    n = 256 - 2 * m
    fr = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"))
    edges = np.linspace(0, 0.5, 21); fc = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for zlo, zhi, lab in ZG:
        sel = [i for i in range(len(noisy)) if zlo <= meta[i, 0] < zhi and not meta[i, 3]
               and inb[i].mean() > 0.95 and Tc[i].std() > 0.05]
        num = np.zeros(len(fc)); den = np.zeros(len(fc)); rp = np.zeros(len(fc)); npw = np.zeros(len(fc))
        for i in sel:
            c = Tc[i][m:-m, m:-m]; o = To[i][m:-m, m:-m]; x = Tn[i][m:-m, m:-m]
            Fc, Fo, Fx = (np.fft.fft2(a - a.mean()) for a in (c, o, x))
            for k in range(len(fc)):
                b = (fr >= edges[k]) & (fr < edges[k + 1])
                num[k] += np.real(Fo[b] * np.conj(Fc[b])).sum(); den[k] += (np.abs(Fc[b]) ** 2).sum()
                rp[k] += (np.abs(Fo[b] - Fc[b]) ** 2).mean(); npw[k] += (np.abs(Fx[b] - Fc[b]) ** 2).mean()
        tr = num / np.maximum(den, 1e-12)
        ax[0].plot(fc, tr, "o-", label=f"{lab} ({len(sel)} windows)")
        ax[1].semilogy(fc, npw / len(sel) / n ** 2, "--", label=f"noisy input, {lab}")
        ax[1].semilogy(fc, rp / len(sel) / n ** 2, "-", label=f"network, {lab}")
        lines.append(f"transfer {lab:13s}: " + " ".join(f"{f:.2f}:{t:.2f}" for f, t in zip(fc[::2], tr[::2])))
    ax[0].axhline(1, color="k", lw=0.5); ax[0].set_ylim(0, 1.3)
    ax[0].set_xlabel("spatial frequency (cycles/px)"); ax[0].set_ylabel("structure kept (1 = all)")
    ax[0].set_title("transfer of the clean structure by the network"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].set_xlabel("spatial frequency (cycles/px)"); ax[1].set_ylabel("error power (T², per px)")
    ax[1].set_title("error spectrum: noisy input vs network output"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "synthetic_transfer.png", dpi=80)
    txt = "\n".join(lines); print(txt)
    (OUT / "evaluate_synthetic.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
