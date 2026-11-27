"""Dark-current model: per-pixel offset + Gaussian read noise (per-pixel sigma).

    DC(x, y) = round(offset(x, y) + Normal(0, sigma(x, y)))

`offset` and `sigma` are maps measured by measure.py on the clean dark
(NI_11_08 DC_no_power) and saved to output/dc_model.npz.
"""
from pathlib import Path

import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / "output" / "dc_model.npz"


def load():
    d = np.load(MODEL_FILE)
    return d["offset"], d["sigma"]


def sample(offset, sigma, n=1, rng=None, quantize=True):
    """Draw n synthetic dark frames, shape (n, H, W), in raw ADU."""
    rng = np.random.default_rng(rng)
    x = offset[None] + rng.standard_normal((n,) + offset.shape, dtype=np.float32) * sigma[None]
    return np.round(x) if quantize else x
