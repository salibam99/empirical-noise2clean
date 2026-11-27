"""Shared helpers for the Step 1 noise-distribution scripts.

Read-only access to the raw FITS stacks. Outputs (figures, arrays) go to
`<subfolder>/figures` and `<subfolder>/output`, both ignored by git.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data_ni_crocus"

# Stacks used in Step 1. All frames: 2048x2048, 60 s, -70 C, 1x1 binning.
# "far" = NI_03_07 position (~52 ADU net in the beam centre),
# "close" = August position (~184 ADU net, ~3.5x higher).
STACKS = {
    # clean dark: reactor off
    "dc_no_power": DATA / "NI_11_08_2026" / "DC_no_power",
    # dark taken right after shutdown (may still hold decay gammas)
    "dc_justshutdown": DATA / "NI-noise-extraction" / "DC_justshutdown",
    # shutter closed, reactor on: gammas on the chip, no neutrons
    "dcbeam_far": DATA / "NI-noise-extraction" / "closed_shutter_DC_with_beam",
    "dcbeam_close": DATA / "NI_12_08_2026" / "DC_with_power",
    # open beam
    "ob_far": DATA / "NI-noise-extraction" / "OB",
    "ob_close": DATA / "NI_12_08_2026" / "OB_vacuum",
    # samples (far position, NI_03_07), used for blur check / validation
    "cd_edge": DATA / "NI-noise-extraction" / "Cd_edge",            # 30 x 60 s
    "pe_steps": DATA / "NI-noise-extraction" / "PE_Steps",          # 60 x 60 s
}

EXPOSURE_S = 60.0


def load_stack(name, n_max=None):
    """Return a (n, 2048, 2048) float32 stack in raw ADU (BZERO already applied)."""
    files = sorted(p for p in STACKS[name].glob("*.fits") if "Copy" not in p.name)
    if n_max is not None:
        files = files[:n_max]
    frames = []
    for f in files:
        d = fits.getdata(f)
        frames.append((d[0] if d.ndim == 3 else d).astype(np.float32))
    return np.stack(frames)


def out_dirs(script_file):
    here = Path(script_file).resolve().parent
    fig, out = here / "figures", here / "output"
    fig.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    return fig, out


def clipped_mean_var(stack, nsigma=5.0, iters=3):
    """Per-pixel mean/variance over frames, rejecting high outliers (gamma spots).

    Only positive outliers are rejected (gammas only add charge). The threshold
    uses a robust centre/width (per-pixel median and MAD over frames): a plain
    std cannot flag a single outlier in a short stack, because the outlier
    inflates its own std. Returns mean, var (ddof=1 on kept samples), keep mask.
    `iters` is kept for API compatibility and unused.
    """
    med = np.median(stack, axis=0)
    mad = 1.4826 * np.median(np.abs(stack - med), axis=0)
    # floor the width with the image-wide median width (MAD is coarse for ints)
    mad = np.maximum(mad, np.median(mad))
    keep = (stack - med) < nsigma * mad
    n = keep.sum(0)
    mean = np.where(keep, stack, 0).sum(0) / n
    var = (np.where(keep, (stack - mean) ** 2, 0).sum(0)) / np.maximum(n - 1, 1)
    return mean.astype(np.float32), var.astype(np.float32), keep


def masked_mean_var(stack, nsigma=6.0, dilate=2):
    """Per-pixel mean/variance over frames with gamma spots *and their rims* removed.

    clipped_mean_var only drops the bright core of a spot; the dimmer rim pixels
    stay and inflate the variance (~10 % of the neutron variance at the far
    position). Here: (1) clipped stats, (2) flag samples > nsigma above the
    clipped mean, (3) grow each flagged spot by `dilate` px in its own frame,
    (4) mean / var (ddof=1) over the remaining samples.
    Returns mean, var, keep mask (n, H, W).
    """
    from scipy.ndimage import binary_dilation
    mean, var, _ = clipped_mean_var(stack)
    sd = np.sqrt(var + 1e-6)
    keep = np.empty(stack.shape, bool)
    for i, f in enumerate(stack):
        keep[i] = ~binary_dilation((f - mean) > nsigma * sd, iterations=dilate)
    n = keep.sum(0)
    mean = np.where(keep, stack, 0).sum(0) / np.maximum(n, 1)
    var = np.where(keep, (stack - mean) ** 2, 0).sum(0) / np.maximum(n - 1, 1)
    return mean.astype(np.float32), var.astype(np.float32), keep


def autocorr2d(residuals, half=7, clip=None):
    """Mean normalized 2D autocorrelation of zero-mean residual frames, central window.

    clip: if given, residual values above `clip` (gamma/cosmic hits) are set to 0
    so a few bright hits do not dominate the correlation.
    """
    acc = None
    for r in residuals:
        if clip is not None:
            r = np.where(r > clip, 0.0, r)
        r = r - r.mean()
        F = np.fft.rfft2(r)
        ac = np.fft.irfft2(F * np.conj(F), s=r.shape)
        ac = np.fft.fftshift(ac) / ac.flat[0]
        acc = ac if acc is None else acc + ac
    acc /= len(residuals)
    c0, c1 = acc.shape[0] // 2, acc.shape[1] // 2
    return acc[c0 - half:c0 + half + 1, c1 - half:c1 + half + 1]
