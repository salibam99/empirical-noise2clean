"""Step 6a: synthetic training set (far position, 10 x 60 s), written as .npy memmaps.

Each sample is a 256 x 256 window of the 2048 x 2048 chip:
  - 15 % open beams (T = 1), 85 % random scenes (objects.random_scene);
  - 35 % of scenes get a smooth background modulation (large plates / gradients,
    T down to ~0.1), so dark flat regions are well represented;
  - 40 % of scenes get a mild sample-scatter halo  T + a * G_s * (1 - T)
    (a <= 0.4, s = 15-80 px): it is signal, so it is in both noisy and clean;
  - object distance z from objects.random_z (half at contact);
  - window position: 70 % inside the beam field, 30 % anywhere on the chip
    (beam fall-off, field edge, dark + gammas only outside).

Stored per sample, all as (ADU - 10 x dark offset) / SCALE:
  noisy    sum of 10 noisy frames (gammas, gain pattern, read noise)
  clean    noise-free blurred target
  ob       noise-free open beam on the same window (for the T-unit loss weight)

Run from the repo root:  python training/make_dataset.py [--n 12000] [--val 400]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from numpy.lib.format import open_memmap  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "forward_model"))
from forward import ForwardModel  # noqa: E402
from objects import random_scene, random_z  # noqa: E402

P = 256
N_FRAMES = 10
SCALE = 514.0                     # 10 x beam centre (net ADU per 60 s frame ~ 51.4)
OUT = Path(__file__).resolve().parent / "output" / "data"
_fm = None


def _init():
    global _fm
    _fm = ForwardModel()


def make_T(rng):
    if rng.random() < 0.15:
        return np.ones((P, P), np.float32), "ob"
    s, _ = random_scene(rng, P, P)
    T = s.transmission().astype(np.float32)
    if rng.random() < 0.35:
        lo = rng.uniform(0.1, 0.9)
        f = gaussian_filter(rng.standard_normal((P, P)), rng.uniform(30, 120), mode="wrap")
        f = (f - f.min()) / max(f.max() - f.min(), 1e-9)
        if rng.random() < 0.5:                       # uniform slab instead of a gradient
            f[:] = 0.0
        T = T * (lo + (1 - lo) * f).astype(np.float32)
    if rng.random() < 0.4:
        a, sg = rng.uniform(0, 0.4), rng.uniform(15, 80)
        T = T + a * gaussian_filter(1 - T, sg, mode="reflect")
    return np.clip(T, 0, 1.4).astype(np.float32), "scene"


def make_sample(seed):
    rng = np.random.default_rng(seed)
    T, kind = make_T(rng)
    z = 0.0 if kind == "ob" else random_z(rng)
    if rng.random() < 0.7:
        y0, x0 = rng.integers(320, 1660 - P), rng.integers(330, 1690 - P)
    else:
        y0, x0 = rng.integers(0, 2048 - P), rng.integers(0, 2048 - P)
    fm = _fm
    o = fm.simulate(T, z, N_FRAMES, int(y0), int(x0), rng)
    off = N_FRAMES * fm.offset[y0:y0 + P, x0:x0 + P]
    m = fm.margin
    ob = N_FRAMES * fm.expected(np.ones((P + 2 * m, P + 2 * m), np.float32), int(y0), int(x0), m)[m:m + P, m:m + P]
    return ((o["noisy"] - off) / SCALE, (o["clean"] - off) / SCALE, ob / SCALE,
            np.array([z, y0, x0, kind == "ob"], np.float32))


def _work(args):
    split, i, seed = args
    noisy, clean, ob, meta = make_sample(seed)
    d = OUT / split
    for name, a in (("noisy", noisy), ("clean", clean), ("ob", ob)):
        mm = np.load(d / f"{name}.npy", mmap_mode="r+")
        mm[i] = a
        mm.flush()
    mm = np.load(d / "meta.npy", mmap_mode="r+"); mm[i] = meta; mm.flush()
    return i


def build(split, n, base_seed, workers):
    d = OUT / split; d.mkdir(parents=True, exist_ok=True)
    for name in ("noisy", "clean", "ob"):
        open_memmap(d / f"{name}.npy", "w+", np.float32, (n, P, P))
    open_memmap(d / "meta.npy", "w+", np.float32, (n, 4))
    t0 = time.time()
    with Pool(workers, initializer=_init) as pool:
        for k, _ in enumerate(pool.imap_unordered(_work, [(split, i, base_seed * 10_000_000 + i) for i in range(n)],
                                                   chunksize=8)):
            if (k + 1) % 1000 == 0:
                print(f"{split}: {k + 1}/{n} ({time.time() - t0:.0f} s)", flush=True)
    print(f"{split}: {n} samples in {time.time() - t0:.0f} s -> {d}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    build("val", a.val, 2, a.workers)
    build("train", a.n, 1, a.workers)
