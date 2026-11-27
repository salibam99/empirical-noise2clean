"""Neutron splash model: two-stage (cascade) compound Poisson.
Replaces the per-pixel Poisson of 01.

Stage 1, neutrons: each neutron lands in a pixel and makes a light splash of
total brightness A, spread by a smooth PSF p (sum p = 1):

    N(x, y) ~ Poisson(s_frame * rate(x, y) * t / 60)      neutrons per pixel
    A       ~ v(x, y) * Gamma(k, theta)                    ADU per neutron
    E       = p * (sum of the A's landing in each pixel)   expected light (ADU)

Stage 2, detection: the light is counted as photo-electrons, c_w ADU each:

    OB_net  = c_w * Poisson(E / c_w)

Why two stages: the measured noise power spectrum is a smooth bump (the
splash, correlated) on top of a flat floor (white). The floor is ~31 % of the
neutron variance and equals c_w * mean with the same c_w ≈ 0.31 ADU at both
positions: shot noise of independently detected photo-electrons. A one-stage
model (one fixed kernel per neutron) is more skewed than the data.

Per-pixel moments: mean = mu, var = mu * (c_w + v * (c_ref - c_w)) = mu * c(x, y).
The sum of N iid Gamma(k, theta) is Gamma(N k, theta), so no per-event loop.

Full synthetic OB frame = dark (02) + OB_net + gamma layer (03).
"""
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

OUT = Path(__file__).resolve().parent / "output"


def load(session):
    """session: 'far' or 'close'."""
    d = np.load(OUT / f"splash_model_{session}.npz")
    return {k: d[k] for k in d.files}


def sample(rate, v, psf, k, theta, c_w, n=1, t=60.0, rng=None, frame_rel_std=0.0):
    """Return (n, H, W) float32 neutron signal above dark, in ADU."""
    rng = np.random.default_rng(rng)
    s = np.clip(1 + frame_rel_std * rng.standard_normal(n), 0, None)
    N = rng.poisson(s[:, None, None] * np.clip(rate, 0, None)[None] * (t / 60.0))
    S = rng.gamma(N * k + 1e-12, theta) * (N > 0) * v[None]
    E = np.clip(fftconvolve(S, psf[None], mode="same", axes=(1, 2)), 0, None)
    return (c_w * rng.poisson(E / c_w)).astype(np.float32)


def sample_from(params, n=1, t=60.0, rng=None, sl=(slice(None), slice(None))):
    """Convenience: sample with a loaded parameter dict, optionally on a crop."""
    p = params
    return sample(p["rate"][sl], p["v"][sl], p["psf"], float(p["k"]), float(p["theta"]),
                  float(p["c_w"]), n=n, t=t, rng=rng, frame_rel_std=float(p["frame_rel_std"]))
