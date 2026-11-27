# Forward model (Step 2): T(x, y) → (noisy, clean), far position

`forward.py` (the model), `cd_edge_blur.py` (blur calibration), `beam_map.py` (beam
map), `objects.py` (shapes, two-group transmission, random scenes), `check_forward.py`
(checks), `make_*example*.py` (example figures). Figures in `figures/`, numbers in
`output/` (both generated, not committed).

On a fresh clone, first run the noise scripts (they write the fitted parameters the
forward model loads), from the repo root:

    python extracted-noise-distribution/02_dark_current/measure.py
    python extracted-noise-distribution/03_dc_with_beam_gamma/measure.py
    python extracted-noise-distribution/01_open_beam/measure.py
    python extracted-noise-distribution/01b_neutron_splash/measure.py
    python forward_model/cd_edge_blur.py        # blur calibration (constants already in forward.py)
    python forward_model/check_forward.py       # builds the beam map cache on first use

    T_blur = G(σ_g(z)) ∗ T                    σ_g(z) = √(1.05² + (0.354·z[cm])²) px
    noisy  = Σ_10 frames [ gain · splash_neutrons(T_blur · beam) + dark + gammas ]
    clean  = 10 · ( p ∗ (T_blur · beam) + dark offset )
    T_clean = (clean − dark)/(clean_OB − dark),  T_noisy = same with the noisy images

```python
from forward import ForwardModel
fm = ForwardModel()
p = fm.pair(T, z_cm=1.0, n_frames=10, y0=700, x0=700, rng=0)
# p["noisy"], p["clean"], p["noisy_ob"], p["clean_ob"], p["dark"], p["T_clean"], p["T_noisy"]
```

The window must lie inside the beam field (rows 320–1660, cols 330–1690).

## Blur calibration (`cd_edge_blur.py`)

- The splash PSF alone is too sharp for real edges.
- The "Cd square" of `NI-noise-extraction/Cd_edge` is the L/D sheet, tilted along the
  beam: left end at the scintillator, right end at 8 cm (`LoverD.py`). Its top edge
  gives the extra blur as a function of distance:

  | z (cm) | 0.6 | 2.0 | 4.0 | 6.0 | 7.4 |
  |---|---|---|---|---|---|
  | extra σ_g (px) | 1.00 | 1.16 | 2.09 | 2.18 | 2.75 |

  Fit: σ_g² = 1.05² + (0.354 z)² → ~1 px extra blur at contact, L/D ≈ 280 (Gaussian-σ
  convention). The Al plate edges (σ_g ≈ 0.9 px) agree with "near contact".
- The left/right ends of the tilted sheet are not clean edges (oblique sheet), so they
  are not used.

## Beam map and gain pattern (`beam_map.py`)

- beam = smooth inside profile × field edge, stored **before** the splash PSF (the
  forward model applies the PSF itself; using the measured mean directly would blur
  the field edge twice).
  - Inside profile: 60-frame OB mean (gamma spots masked), smoothed over 8 px using
    field pixels only.
  - Field edge: per side, the edge position per row/column (sides are slightly
    curved, up to ~4.5 px), and a free-form cross-edge profile fitted as PSF ∗ f. It
    keeps the real overshoot just inside the edge and the slow tail of the bottom side.
  - Clean OB vs real 60-frame mean: whole field +0.001 ADU mean, 0.09 ADU rms after
    8 px smoothing; near the field edge 0.57 ADU max (the plain 8 px smoothing was
    off by up to 8 ADU and smeared the edge over ~20 px).
- Full 2048² frames are supported (maps padded at the chip edge); outside the beam
  field there is only dark + gammas.
- The OB has real pixel-level structure (~1.3 % rms; two independent half-stacks share
  it). It is put in the **noisy** image only, as a gain map (Wiener-damped estimate),
  because it cannot be recovered from one image and cancels in the normalization.

## Checks (`check_forward.py`)

1. **No bias except the gammas.** 40 acquisitions of a test object (T = 1, 0.70, 0.12):
   mean(noisy) − clean = +37 ADU in every region = the gamma signal of a 10-frame sum.
   Consequence for the noisy normalization (gammas left in):

   | true T | 1.00 | 0.70 | 0.12 |
   |---|---|---|---|
   | T from noisy normalization | 1.027 | 0.738 | 0.186 |

2. **Open beam end to end, real vs synthetic** (10 × 60 s sum, central 512²):

   | | real | synthetic |
   |---|---|---|
   | robust sd (ADU) | 33.50 | 33.58 |
   | neighbour correlation x / y | 0.395 / 0.401 | 0.385 / 0.397 |
   | pixels > 5 sd / > 20 sd | 5.81 % / 0.747 % | 5.85 % / 0.742 % |

   Noise power spectrum, histogram and example residual images overlap.
3. **Speed:** object + OB pair, 10 frames each: 0.2 s at 256², 2.8 s at 1024².
