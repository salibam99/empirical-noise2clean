"""Reference-free noise of T at several binning scales (real Cd_edge / water / PE, far):
two independent 10 x 60 s acquisitions (frames 0-9 and 10-19, OB likewise), T from
naive / median / net, sd of (T1 - T2)/sqrt(2) after b x b binning, open flat region.
The ratio median/net squared = beam-time factor at that scale.
Run from the repo root:  python training/noise_vs_scale.py"""
import sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "extracted-noise-distribution")); sys.path.insert(0, str(REPO / "forward_model")); sys.path.insert(0, str(HERE))
from common import DATA, STACKS, load_stack  # noqa
from forward import ForwardModel  # noqa
from model import Dilated2d, denoise  # noqa
from make_dataset import SCALE  # noqa
STACKS["water"] = DATA / "NI-noise-extraction" / "water_samples"
REG = {"cd_edge": (slice(1000, 1400), slice(450, 1050)), "water": (slice(1350, 1650), slice(400, 1600)),
       "pe_steps": (slice(400, 600), slice(500, 1500))}
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = Dilated2d().to(dev); m.load_state_dict(torch.load(HERE / "output/run/best.pt", weights_only=False, map_location=dev)["model"])
off = ForwardModel().offset; ob = load_stack("ob_far")
lines = ["open-beam region, sd of T (repeat), per binning b x b: naive / median / net | beam-time factor (median/net)^2"]
for name, reg in REG.items():
    obj = load_stack(name); Ts = {}
    for k, s in enumerate((slice(0, 10), slice(10, 20))):
        o, b = obj[s].sum(0) - 10 * off, ob[s].sum(0) - 10 * off
        Ts[("naive", k)] = o / b
        Ts[("median", k)] = (np.median(obj[s], 0) - off) / (np.median(ob[s], 0) - off)
        Ts[("net", k)] = denoise(m, o / SCALE) / denoise(m, b / SCALE)
    for bsz in (1, 2, 4, 8, 16):
        sd = {}
        for meth in ("naive", "median", "net"):
            d = (Ts[(meth, 0)] - Ts[(meth, 1)])[reg]
            h, w = (d.shape[0] // bsz) * bsz, (d.shape[1] // bsz) * bsz
            d = d[:h, :w].reshape(h // bsz, bsz, w // bsz, bsz).mean((1, 3))
            sd[meth] = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        lines.append(f"  {name:8s} b={bsz:2d}: {sd['naive']:.4f} / {sd['median']:.4f} / {sd['net']:.4f} | x{(sd['median'] / sd['net']) ** 2:.1f}")
    del obj
print("\n".join(lines)); (HERE / "output" / "noise_vs_scale.txt").write_text("\n".join(lines) + "\n")
