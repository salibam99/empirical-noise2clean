"""Open-beam neutron model (most basic): per-pixel scaled Poisson.

    OB_net(x, y) = c(x, y) * Poisson(s_frame * lam(x, y) * t / 60)
    s_frame ~ Normal(1, frame_rel_std)      (beam power, common to the frame)

lam(x, y) = mu_net(x, y) / c(x, y) is the per-pixel expected count in a 60 s
frame, mu_net the measured per-pixel mean above dark (gammas clipped), c(x, y)
the local variance-vs-mean slope (ADU per count; it falls from the centre to
the edge, optics). t lets you mimic more or less beam time.

Full synthetic OB frame = dark sample (02) + OB_net + gamma layer (03).
This model is pixel-independent: it does NOT contain the neutron splash
correlation (see README for the autocorrelation check).
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "output"


def load(session):
    """session: 'far' (NI_03_07 OB) or 'close' (NI_12_08 OB_vacuum)."""
    d = np.load(OUT / f"ob_model_{session}.npz")
    return {k: d[k] for k in d.files}


def sample(lam, c, n=1, t=60.0, rng=None, frame_rel_std=0.0):
    """Return (n, H, W) float32 neutron signal above dark, in ADU.

    c may be a scalar or a map with the shape of lam.
    """
    rng = np.random.default_rng(rng)
    lam_t = np.clip(lam, 0, None) * (t / 60.0)
    s = np.clip(1 + frame_rel_std * rng.standard_normal(n), 0, None)
    counts = rng.poisson(s[:, None, None] * lam_t[None])
    return (np.asarray(c, np.float32) * counts).astype(np.float32)
