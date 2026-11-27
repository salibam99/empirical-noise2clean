"""Step 2 checks of the forward model (far position).

1. Bias: mean of many noisy acquisitions vs the clean image, per T region of a
   test object; also T from the noisy normalization vs the clean T.
2. End-to-end open beam: synthetic vs real sums of 10 x 60 s frames, identical
   pipeline (residual = 10-frame sum - 10 x mean of the other 50 frames, gamma
   spots masked in that mean). Variance, noise power spectrum, histogram tails,
   autocorrelation, example images.
3. Speed.

Run from the repo root:  python forward_model/check_forward.py
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "extracted-noise-distribution"))
from forward import ForwardModel, sigma_g  # noqa: E402
from common import load_stack, masked_mean_var  # noqa: E402

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
fm = ForwardModel()
lines = []


def say(s):
    print(s); lines.append(s)


# ---------------------------------------------------------------- 1. bias
def test_object(n=256, angle_deg=1.5):
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    a = np.radians(angle_deg)
    u = (xx - n / 2) * np.cos(a) + (yy - n / 2) * np.sin(a)
    w = -(xx - n / 2) * np.sin(a) + (yy - n / 2) * np.cos(a)
    T = np.ones((n, n), np.float32)
    T[(u > -100) & (u < -10) & (np.abs(w) < 90)] = 0.70   # Al-like plate
    T[(u > 10) & (u < 100) & (np.abs(w) < 90)] = 0.12     # Cd-like sheet (measured plateau)
    return T


T = test_object()
N_ACQ = 40
y0 = x0 = 896
acc_noisy = acc_tn = 0
t0 = time.time()
for i in range(N_ACQ):
    p = fm.pair(T, z_cm=1.0, n_frames=10, y0=y0, x0=x0, rng=i)
    acc_noisy = acc_noisy + p["noisy"]; acc_tn = acc_tn + p["T_noisy"]
t_pair = (time.time() - t0) / N_ACQ
mean_noisy, mean_tn = acc_noisy / N_ACQ, acc_tn / N_ACQ
clean, Tc, dark = p["clean"], p["T_clean"], p["dark"]
bank = fm.bank
gamma_mean_per_frame = float(bank["total"].sum() / (len(bank["total"]) / float(bank["rate"])) / 2048 ** 2)
say(f"1. bias, test object 256x256, z = 1 cm (sigma_g {sigma_g(1.0):.2f} px), {N_ACQ} acquisitions of 10 x 60 s")
say(f"   expected gamma mean in a 10-frame sum: {10 * gamma_mean_per_frame:.1f} ADU (core spot ADU only)")
inner = np.zeros_like(T, bool); inner[20:-20, 20:-20] = True
from scipy.ndimage import binary_erosion  # noqa: E402
for lab, val in (("open (T=1)", 1.0), ("Al-like (T=0.70)", 0.70), ("Cd-like (T=0.12)", 0.12)):
    reg = binary_erosion(np.isclose(T, val), iterations=12) & inner
    d = (mean_noisy - clean)[reg]
    say(f"   {lab:18s}: clean {np.mean(clean[reg] - dark[reg]):7.1f} ADU above dark | "
        f"mean(noisy) - clean {d.mean():+6.1f} ADU | T clean {Tc[reg].mean():.4f} | T noisy {mean_tn[reg].mean():.4f}")

# ---------------------------------------------------------------- 2. open beam end to end
C = (slice(768, 1280), slice(768, 1280))
h = w = 512
off = load_stack("dcbeam_far")
off = np.median(off, axis=0)
real = load_stack("ob_far")[(slice(None),) + C]
syn = fm.simulate(np.ones((h, w), np.float32), z_cm=0.0, n_frames=60, y0=768, x0=768, rng=123,
                  return_frames=True)["noisy"]


def residual_10(stack):
    s10 = stack[:10].sum(0)
    m50 = masked_mean_var(stack[10:])[0]
    return s10 - 10 * m50


res = {"real": residual_10(real), "synthetic": residual_10(syn)}
fr = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
edges = np.arange(0, 0.71, 0.025)
say("2. open beam, central 512x512, residual of a 10 x 60 s sum")
stats = {}
for k, r in res.items():
    r = r - np.median(r)
    sd = 1.4826 * np.median(np.abs(r))
    core = r[np.abs(r) < 5 * sd]
    P = np.abs(np.fft.fft2(np.where(np.abs(r) < 5 * sd, r - core.mean(), 0))) ** 2 / r.size
    prof = np.array([P[(fr >= a) & (fr < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    f = np.where(np.abs(r) < 5 * sd, r - core.mean(), 0)
    F = np.fft.fft2(f); ac = np.real(np.fft.ifft2(np.abs(F) ** 2)); ac /= ac[0, 0]
    stats[k] = dict(r=r, sd=sd, prof=prof)
    say(f"   {k:9s}: robust sd {sd:6.2f} ADU | core var {core.var():7.1f} | "
        f"autocorr x/y lag1 {ac[0, 1]:.3f}/{ac[1, 0]:.3f} lag2 {ac[0, 2]:.3f}/{ac[2, 0]:.3f} | "
        f">5 sd {np.mean(r > 5 * sd) * 100:.2f} % | >20 sd {np.mean(r > 20 * sd) * 100:.3f} % | <-5 sd {np.mean(r < -5 * sd) * 100:.3f} %")

# ---------------------------------------------------------------- 3. speed
t0 = time.time(); fm.pair(np.ones((1024, 1024), np.float32), z_cm=1.0, n_frames=10, y0=512, x0=512, rng=0)
t_big = time.time() - t0
say(f"3. speed: pair (object + OB, 10 frames each) 256x256 {t_pair:.2f} s, 1024x1024 {t_big:.1f} s")
(OUT / "check_forward.txt").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(2, 4, figsize=(22, 10))
p = fm.pair(T, z_cm=1.0, n_frames=10, y0=y0, x0=x0, rng=999)
for a, img, t, lim in ((ax[0, 0], T, "true T", (0, 1.1)), (ax[0, 1], p["T_clean"], "clean T (blurred)", (0, 1.1)),
                       (ax[0, 2], p["T_noisy"], "noisy normalization (10 x 60 s)", (0, 1.1)),
                       (ax[0, 3], p["noisy"] - p["dark"], "noisy raw object − dark (ADU)", None)):
    kw = dict(vmin=lim[0], vmax=lim[1]) if lim else dict(vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
    im = a.imshow(img, origin="lower", cmap="gray", **kw); a.set_title(t); plt.colorbar(im, ax=a)
cc = 0.5 * (edges[1:] + edges[:-1])
for k, st in (("real", "o-"), ("synthetic", "--")):
    ax[1, 0].semilogy(cc, stats[k]["prof"], st, label=k)
    b = np.linspace(-6, 40, 200)
    hh, _ = np.histogram(stats[k]["r"] / stats["real"]["sd"], bins=b, density=True)
    ax[1, 1].semilogy(0.5 * (b[1:] + b[:-1]), hh, st, label=k)
ax[1, 0].set_title("noise power spectrum, 10 x 60 s OB sum"); ax[1, 0].set_xlabel("cycles/px"); ax[1, 0].legend()
ax[1, 1].set_title("histogram of residual (units of real robust sd)"); ax[1, 1].legend(); ax[1, 1].set_ylim(1e-7, 1)
lo, hi = np.percentile(stats["real"]["r"], [1, 99])
for a, k in ((ax[1, 2], "real"), (ax[1, 3], "synthetic")):
    a.imshow(stats[k]["r"][:200, :200], origin="lower", cmap="gray", vmin=lo, vmax=hi)
    a.set_title(f"{k}: 10 x 60 s OB residual (same window)")
fig.tight_layout(); fig.savefig(FIG / "check_forward.png", dpi=95)
print("figure ->", FIG / "check_forward.png")
