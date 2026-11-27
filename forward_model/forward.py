"""Forward model: transmission map T(x, y) -> (noisy raw image, clean raw image).

Far position (NI_03_07), raw ADU, sum of n_frames frames of 60 s.

    T_blur  = G(sigma_g(z)) * T          extra blur: contact + geometric (cd_edge_blur.py)
    rate    = T_blur * rate_OB            neutrons per pixel per frame (only neutrons see T)
    noisy   = sum_frames [ gain * splash_neutrons(rate)          (01b)
                           + dark + gammas (sample_with_dark) ]  (02, 03)
    clean   = n_frames * ( p * (T_blur * beam) + offset )         (expected image, no
                                                                   gammas, no gain pattern)

- beam: 60-frame OB mean (gamma spots masked) smoothed over BEAM_SMOOTH px.
- gain: pixel gain pattern (~1.3 % rms): Wiener-damped fine structure of the OB
  mean, present in real images, applied to the noisy image only.
- p: splash PSF (01b). The splash sampler applies p to the neutrons itself.
- sigma_g(z) = sqrt(S0^2 + (K z)^2), z = object distance to the scintillator (cm).
- Dark offset and gammas do not depend on T.

Usage:
    fm = ForwardModel()
    out = fm.pair(T, z_cm=1.0, n_frames=10, y0=700, x0=700, rng=0)
    out["noisy"], out["clean"], out["noisy_ob"], out["clean_ob"]
T has the shape of the window; any window on the 2048 x 2048 chip, incl. the full frame.
Outside the beam field there is only dark + gammas (beam ~ 0), as in real images.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

REPO = Path(__file__).resolve().parents[1]
END = REPO / "extracted-noise-distribution"
sys.path.insert(0, str(END))


def _mod(sub):
    spec = importlib.util.spec_from_file_location(f"fm_{sub}", END / sub / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


spm, dcm, gm = _mod("01b_neutron_splash"), _mod("02_dark_current"), _mod("03_dc_with_beam_gamma")

S0_PX, K_PX_PER_CM = 1.05, 0.354      # from cd_edge_blur.py (top edge of the tilted Cd sheet)
BEAM_SMOOTH = 8.0                     # px (inside profile, see beam_map.py)
GAIN_WIENER = 0.40                    # signal/(signal+noise) of the fine structure (half-split test)
BEAM_FIELD = (slice(320, 1660), slice(330, 1690))   # inside the square beam field, with margin
CACHE = Path(__file__).resolve().parent / "output" / "forward_far.npz"


def sigma_g(z_cm):
    return float(np.sqrt(S0_PX ** 2 + (K_PX_PER_CM * z_cm) ** 2))


def _build_cache():
    """beam: smooth inside profile x free-form field edge, *before* the splash PSF
    (beam_map.py). gain: Wiener-damped pixel structure of the real OB mean relative
    to the expected OB (beam blurred by the PSF)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import beam_map
    ob01 = np.load(END / "01_open_beam" / "output" / "ob_model_far.npz")
    offset, mu = ob01["offset"], ob01["mu"]
    beam = np.clip(beam_map.build(save=True)["beam"], 0, None)
    psf = spm.load("far")["psf"]
    expected = fftconvolve(beam, psf, mode="same")
    inside = expected > 0.5 * np.percentile(expected, 99)
    fine = np.where(inside, (mu - expected) / np.maximum(expected, 1e-3), 0)
    gain = (1 + GAIN_WIENER * fine).astype(np.float32)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, beam=beam.astype(np.float32), gain=gain, offset=offset.astype(np.float32))


class ForwardModel:
    def __init__(self):
        if not CACHE.exists():
            _build_cache()
        c = np.load(CACHE)
        self.beam, self.gain, self.offset = c["beam"], c["gain"], c["offset"]
        _, self.sigma_read = dcm.load()
        self.sp = spm.load("far")
        self.k, self.theta = float(self.sp["k"]), float(self.sp["theta"])
        self.psf = self.sp["psf"]
        self.v = self.sp["v"]
        self.c_w = float(self.sp["c_w"])
        self.frs = float(self.sp["frame_rel_std"])
        self.bank = gm.load("far")
        self.margin = self.psf.shape[0] // 2 + 1
        # padded copies of the per-pixel maps, so windows may touch the chip edge
        # (full 2048 x 2048 frames); PAD covers the PSF + blur margin
        self.PAD = 64
        self._beam_p = np.pad(self.beam, self.PAD, mode="edge")
        self._v_p = np.pad(self.v, self.PAD, mode="edge")
        self._gain_p = np.pad(self.gain, self.PAD, mode="constant", constant_values=1.0)

    # -- pieces ---------------------------------------------------------------
    def blur(self, T, z_cm):
        return gaussian_filter(T.astype(np.float32), sigma_g(z_cm), mode="nearest")

    def _window(self, a, y0, x0, h, w, m):
        return a[y0 - m:y0 + h + m, x0 - m:x0 + w + m]

    def neutrons(self, T_blur_pad, y0, x0, m, n_frames, rng):
        """(n, h+2m, w+2m) neutron signal above dark, gain applied."""
        h2, w2 = T_blur_pad.shape
        a, b = y0 - m + self.PAD, x0 - m + self.PAD
        beam = self._beam_p[a:a + h2, b:b + w2]
        v = self._v_p[a:a + h2, b:b + w2]
        gain = self._gain_p[a:a + h2, b:b + w2]
        rate = T_blur_pad * beam / (v * self.k * self.theta)
        x = spm.sample(rate, v, self.psf, self.k, self.theta, self.c_w, n=n_frames, rng=rng,
                       frame_rel_std=self.frs)
        return x * gain[None]

    def expected(self, T_blur_pad, y0, x0, m):
        h2, w2 = T_blur_pad.shape
        a, b = y0 - m + self.PAD, x0 - m + self.PAD
        beam = self._beam_p[a:a + h2, b:b + w2]
        return fftconvolve(T_blur_pad * beam, self.psf, mode="same")

    # -- main -----------------------------------------------------------------
    def simulate(self, T, z_cm=1.0, n_frames=10, y0=None, x0=None, rng=None, return_frames=False):
        """One acquisition of the object T. Returns dict(noisy, clean, T_blur)."""
        rng = np.random.default_rng(rng)
        h, w = T.shape
        if y0 is None:
            y0, x0 = (2048 - h) // 2, (2048 - w) // 2
        sg = sigma_g(z_cm)
        m = self.margin + int(np.ceil(4 * sg))
        if m > self.PAD or y0 < 0 or x0 < 0 or y0 + h > 2048 or x0 + w > 2048:
            raise ValueError("window outside the chip, or blur margin larger than PAD")
        Tp = np.pad(T.astype(np.float32), m, mode="edge")
        Tb = self.blur(Tp, z_cm)
        neut = self.neutrons(Tb, y0, x0, m, n_frames, rng)[:, m:m + h, m:m + w]
        off = self.offset[y0:y0 + h, x0:x0 + w]
        sig = self.sigma_read[y0:y0 + h, x0:x0 + w]
        dg = gm.sample_with_dark(self.bank, off, sig, n=n_frames, rng=rng, use_density=False)
        frames = neut + dg
        clean1 = self.expected(Tb, y0, x0, m)[m:m + h, m:m + w] + off
        out = dict(noisy=np.round(frames).sum(0) if not return_frames else np.round(frames),
                   clean=(n_frames * clean1).astype(np.float32),
                   T_blur=Tb[m:m + h, m:m + w], z_cm=z_cm, sigma_g=sg, y0=y0, x0=x0, n_frames=n_frames)
        return out

    def pair(self, T, z_cm=1.0, n_frames=10, y0=None, x0=None, rng=None):
        """Object and open-beam acquisitions on the same window (independent noise)."""
        rng = np.random.default_rng(rng)
        obj = self.simulate(T, z_cm, n_frames, y0, x0, rng)
        ob = self.simulate(np.ones_like(T), 0.0, n_frames, obj["y0"], obj["x0"], rng)
        off = n_frames * self.offset[obj["y0"]:obj["y0"] + T.shape[0], obj["x0"]:obj["x0"] + T.shape[1]]
        return dict(noisy=obj["noisy"], clean=obj["clean"], noisy_ob=ob["noisy"], clean_ob=ob["clean"],
                    dark=off.astype(np.float32), T=T, T_blur=obj["T_blur"],
                    T_clean=(obj["clean"] - off) / np.maximum(ob["clean"] - off, 1e-3),   # undefined outside the beam
                    T_noisy=(obj["noisy"] - off) / np.maximum(ob["noisy"] - off, 1),
                    z_cm=z_cm, sigma_g=obj["sigma_g"], y0=obj["y0"], x0=obj["x0"], n_frames=n_frames)
