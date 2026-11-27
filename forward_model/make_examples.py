"""A few example (noisy, clean) pairs to look at before building the training set.

Each example: object + open beam, 10 x 60 s, far position. Shown:
true T, clean T (target, blurred), naive noisy normalization (sums, gammas in),
median-over-frames normalization (usual pipeline), noisy raw object, clean raw object.

Run from the repo root:  python forward_model/make_examples.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forward import ForwardModel, sigma_g  # noqa: E402
from objects import Scene  # noqa: E402

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output" / "examples"; OUT.mkdir(parents=True, exist_ok=True)
N = 512


def scene_shapes():
    s = Scene(N, N)
    s.disc(110, 400, 60, "Cd", 2.0)
    s.disc(260, 420, 35, "PE", 3.0)
    s.disc(370, 430, 20, "steel", 5.0)
    s.disc(450, 440, 10, "B4C", 1.0)
    s.disc(470, 370, 5, "Cd", 2.0)
    s.rect(120, 190, 140, 90, 3.0, "Al", 20.0)
    s.rect(300, 230, 110, 110, -2.0, "PE", 6.0)
    s.rect(430, 150, 60, 160, 1.0, "steel", 10.0)
    s.rect(200, 70, 260, 40, 0.8, "PE", 1.5)
    return s, "shapes, contact (z = 0)", 0.0


def scene_line_pairs():
    s = Scene(N, N)
    s.line_pairs(256, 360, [20, 14, 10, 8, 6, 5, 4, 3, 2], 3, 110, 1.5, "Gd", 0.1)
    s.line_pairs(256, 140, [20, 14, 10, 8, 6, 5, 4, 3, 2], 3, 110, -2.0, "PE", 2.0)
    return s, "line-pair groups 20 → 2 px pitch, contact (z = 0); top Gd, bottom PE", 0.0


def scene_star_steps():
    s = Scene(N, N)
    s.star(150, 330, 120, 18, "Cd", 2.0, angle_deg=4.0)
    for i, t in enumerate([1, 2, 4, 8, 16]):
        s.rect(320 + 0 * i, 470 - 85 * i, 140, 70, 1.2, "PE", t * 0.5)
    s.rect(130, 90, 200, 80, -1.0, "Al", 30.0)
    return s, "Siemens-star–like (Cd) + PE steps, distance z = 4 cm", 4.0


fm = ForwardModel()
for i, make in enumerate((scene_shapes, scene_line_pairs, scene_star_steps), start=1):
    sc, title, z = make()
    T = sc.transmission()
    rng = np.random.default_rng(100 + i)
    y0, x0 = 768, 768
    obj = fm.simulate(T, z_cm=z, n_frames=10, y0=y0, x0=x0, rng=rng, return_frames=True)
    ob = fm.simulate(np.ones_like(T), z_cm=0.0, n_frames=10, y0=y0, x0=x0, rng=rng, return_frames=True)
    off = fm.offset[y0:y0 + N, x0:x0 + N]
    noisy, noisy_ob = obj["noisy"].sum(0), ob["noisy"].sum(0)
    clean, clean_ob = obj["clean"], ob["clean"]
    T_clean = (clean - 10 * off) / (clean_ob - 10 * off)
    T_naive = (noisy - 10 * off) / np.maximum(noisy_ob - 10 * off, 1)
    T_med = (np.median(obj["noisy"], 0) - off) / np.maximum(np.median(ob["noisy"], 0) - off, 1)
    np.savez_compressed(OUT / f"example_{i}.npz", T=T, z_cm=z, noisy=noisy, clean=clean, noisy_ob=noisy_ob,
                        clean_ob=clean_ob, dark=10 * off, T_clean=T_clean, T_naive=T_naive, T_median=T_med)

    fig, ax = plt.subplots(2, 4, figsize=(24, 12.5))
    panels = [(T, "true T (before blur)"), (T_clean, f"clean T = target (blur σ_g {sigma_g(z):.2f} px + splash PSF)"),
              (T_naive, "noisy T, naive (10-frame sums, gammas in)"), (T_med, "noisy T, median over 10 frames")]
    for a, (img, t) in zip(ax[0], panels):
        im = a.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1.15); a.set_title(t, fontsize=10)
        plt.colorbar(im, ax=a, fraction=0.046)
    raw = [(noisy - 10 * off, "noisy raw object − dark (ADU, 10 × 60 s)"), (clean - 10 * off, "clean raw object − dark (target)")]
    lo, hi = np.percentile(clean - 10 * off, [0.5, 99.5])
    for a, (img, t) in zip(ax[1, :2], raw):
        im = a.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi * 1.1); a.set_title(t, fontsize=10)
        plt.colorbar(im, ax=a, fraction=0.046)
    # zoom on a detailed region
    zy, zx = (slice(300, 430), slice(150, 400)) if i == 2 else (slice(250, 450), slice(30, 280)) if i == 3 else (slice(330, 480), slice(330, 500))
    for a, (img, t) in zip(ax[1, 2:], [(T_clean, "zoom: clean T"), (T_naive, "zoom: noisy T (naive)")]):
        im = a.imshow(img[zy, zx], origin="lower", cmap="gray", vmin=0, vmax=1.15,
                      extent=[zx.start, zx.stop, zy.start, zy.stop]); a.set_title(t, fontsize=10)
        plt.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(f"Example {i}: {title} — 512 × 512 px (51 mm), far position", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / f"example_{i}.png", dpi=80)
    print(f"example {i}: T range {T.min():.3f}–{T.max():.3f}, figure -> {FIG / f'example_{i}.png'}")
