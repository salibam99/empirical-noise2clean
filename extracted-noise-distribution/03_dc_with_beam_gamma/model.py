"""Gamma-spot model: additive layer of sparse bright spots on top of the dark.

    G(x, y) = sum over N spots of a real spot pasted at a random position
    N ~ Poisson(rate)   (rate = mean spots per 60 s frame, measured)

Spots are real cut-outs (pixel offsets + ADU values above the dark), so their
shape and brightness distribution are the measured ones. Positions are drawn
from the measured hit-density map (uniform if `density` is None).

Full synthetic "shutter closed, beam on" frame = dark model sample + G, but the
cut-outs (core + 2 px rim) already contain real read noise, so under a pasted
spot the dark adds only its offset: use `sample_with_dark`.
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "output"


def load(session):
    """session: 'far' (NI_03_07) or 'close' (NI_12_08)."""
    d = np.load(OUT / f"gamma_bank_{session}.npz")
    return {k: d[k] for k in d.files}


def sample(bank, shape=(2048, 2048), n=1, rng=None, rate=None, use_density=True, return_mask=False):
    """Return (n, H, W) float32 additive gamma layers in ADU.

    With return_mask=True also return the (n, H, W) bool mask of pixels covered by
    a pasted cut-out (where the layer already carries real read noise).
    """
    rng = np.random.default_rng(rng)
    rate = float(bank["rate"]) if rate is None else rate
    starts, dy, dx, val = bank["starts"], bank["dy"], bank["dx"], bank["val"]
    n_spots = len(starts) - 1
    H, W = shape
    out = np.zeros((n, H, W), np.float32)
    cov = np.zeros((n, H, W), bool) if return_mask else None
    dens = bank["density"] if use_density else None
    for i in range(n):
        k = rng.poisson(rate)
        ids = rng.integers(0, n_spots, k)
        if dens is not None:
            # density map is on a coarse grid: pick a cell, then a uniform point in it
            p = dens.ravel() / dens.sum()
            cells = rng.choice(p.size, k, p=p)
            gy, gx = np.divmod(cells, dens.shape[1])
            cy = ((gy + rng.random(k)) * H / dens.shape[0]).astype(int)
            cx = ((gx + rng.random(k)) * W / dens.shape[1]).astype(int)
        else:
            cy, cx = rng.integers(0, H, k), rng.integers(0, W, k)
        for s, y0, x0 in zip(ids, cy, cx):
            a, b = starts[s], starts[s + 1]
            yy, xx = y0 + dy[a:b], x0 + dx[a:b]
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            np.add.at(out[i], (yy[ok], xx[ok]), val[a:b][ok])
            if return_mask:
                cov[i, yy[ok], xx[ok]] = True
    return (out, cov) if return_mask else out


def sample_with_dark(bank, offset, sigma, n=1, rng=None, rate=None, use_density=True, quantize=True):
    """Dark + gamma layer, (n, H, W), with read noise only where no cut-out was pasted.

    offset, sigma: dark maps (02) for the region; their shape sets the frame shape.
    `rate` is per full 2048x2048 frame; it is scaled to the region area.
    """
    rng = np.random.default_rng(rng)
    shape = offset.shape
    r = float(bank["rate"]) if rate is None else rate
    r *= shape[0] * shape[1] / 2048 ** 2
    g, cov = sample(bank, shape=shape, n=n, rng=rng, rate=r,
                    use_density=use_density and shape == (2048, 2048), return_mask=True)
    noise = rng.standard_normal((n,) + shape, dtype=np.float32) * sigma[None]
    x = offset[None] + np.where(cov, 0, noise) + g
    return np.round(x) if quantize else x
