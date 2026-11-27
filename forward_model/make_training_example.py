"""Training-format examples: noisy/clean open beam and noisy/clean object.

Exactly what the network would see (format still to be finalized in Step 6):
    input  = (noisy  - 10 x dark offset) / SCALE
    target = (clean  - 10 x dark offset) / SCALE
SCALE = 10 x beam level at the chip centre, so an open beam is ~1 in the centre.
The open beam is just another training sample (T = 1); the same net denoises both.

Run from the repo root:  python forward_model/make_training_example.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forward import ForwardModel, BEAM_FIELD, sigma_g  # noqa: E402
from objects import random_scene, random_z  # noqa: E402

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output" / "examples"; OUT.mkdir(parents=True, exist_ok=True)
P = 256
fm = ForwardModel()
SCALE = 10 * float(np.median(fm.beam[924:1124, 924:1124]))

for i, seed in enumerate((7, 21), start=1):
    rng = np.random.default_rng(seed)
    sc, desc = random_scene(rng, P, P)
    T = sc.transmission()
    z = random_z(rng)
    ys, xs = BEAM_FIELD
    m = 30
    y0 = int(rng.integers(ys.start + m, ys.stop - P - m)); x0 = int(rng.integers(xs.start + m, xs.stop - P - m))
    p = fm.pair(T, z_cm=z, n_frames=10, y0=y0, x0=x0, rng=rng)
    d = p["dark"]
    x_obj, y_obj = (p["noisy"] - d) / SCALE, (p["clean"] - d) / SCALE
    x_ob, y_ob = (p["noisy_ob"] - d) / SCALE, (p["clean_ob"] - d) / SCALE
    np.savez_compressed(OUT / f"training_example_{i}.npz", input_object=x_obj, target_object=y_obj,
                        input_ob=x_ob, target_ob=y_ob, T=T, T_clean=p["T_clean"], T_noisy=p["T_noisy"],
                        z_cm=z, y0=y0, x0=x0, scale=SCALE)

    fig, ax = plt.subplots(2, 3, figsize=(19, 12.5))
    lo, hi = 0.0, 1.25
    for a, img, t in ((ax[0, 0], x_ob, "open beam — NOISY (network input)"),
                      (ax[0, 1], y_ob, "open beam — CLEAN (network target)"),
                      (ax[1, 0], x_obj, "object — NOISY (network input)"),
                      (ax[1, 1], y_obj, "object — CLEAN (network target)")):
        im = a.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi); a.set_title(t, fontsize=12)
        plt.colorbar(im, ax=a, fraction=0.046, label="(ADU − dark) / scale")
    for a, img, t in ((ax[0, 2], p["T_noisy"], "T from the noisy pair (object / OB)"),
                      (ax[1, 2], p["T_clean"], "T from the clean pair (what we want)")):
        im = a.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1.15); a.set_title(t, fontsize=12)
        plt.colorbar(im, ax=a, fraction=0.046, label="T")
    fig.suptitle(f"Training sample {i}: 256 × 256 px patch at (row {y0}, col {x0}), 10 × 60 s, far position, "
                 f"object distance z = {z:.1f} cm (σ_g {sigma_g(z):.2f} px); scale = {SCALE:.0f} ADU\n"
                 + "; ".join(desc), fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"training_example_{i}.png", dpi=80)
    print(f"sample {i}: z={z:.1f} cm, window ({y0},{x0}), T {T.min():.2f}-{T.max():.2f}, "
          f"input range {x_obj.min():.2f}-{x_obj.max():.1f}, target range {y_obj.min():.2f}-{y_obj.max():.2f}")
    print("   " + "; ".join(desc))
