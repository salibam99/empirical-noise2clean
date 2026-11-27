# 01b Neutron splash model (open beam, spatially correlated)

Replaces the per-pixel Poisson of `01_open_beam` for generating images.
Data: same OB stacks as 01 (far = NI_03_07 `OB`, close = NI_12_08 `OB_vacuum`), central
512 × 512 crop for fitting; uses `mu`, `c(x,y)` and `offset` from 01.
Script: `measure.py`. Sampler: `model.py` (`sample`, `sample_from`).
Figures: `figures/splash_{far,close}.png`, `figures/splash_frames_{far,close}.png`.

## Model (two-stage compound Poisson)

    neutrons:   N(x,y) ~ Poisson(s_frame · rate(x,y) · t/60)
    brightness: A ~ v(x,y) · Gamma(k, θ)            ADU per neutron
    light:      E = p ∗ (sum of A per pixel)        p = splash PSF, sum 1
    detection:  OB_net = c_w · Poisson(E / c_w)     c_w = ADU per photo-electron

    frame = OB_net + gm.sample_with_dark(...)   (dark + gammas, 03)

Parameters in `output/splash_model_{far,close}.npz`.

## How each part was measured

- **c_w (white part):** the neutron noise power spectrum (read noise removed, gamma
  spots + 2 px rims masked) is a smooth bump on a flat floor. The floor is 31 % of the
  neutron variance and equals c_w · mean.
- **PSF p:** zero-phase kernel whose power spectrum is the bump above the floor.
- **v(x,y):** from the slope map of 01, `c(x,y) = c_w + v · (c_ref − c_w)`. Only the
  splash brightness is vignetted; c_w is a camera constant.
- **k:** forward simulation (neutrons + dark + gammas) compared to real frames on
  the skewness and the left tail (median − q0.1 %) of 1×1 … 8×8 binned residuals;
  θ then follows from the variance: (k+1) θ = c_ref − c_w divided by Σp².

## Measured

| | far (NI_03_07) | close (NI_12_08) |
|---|---|---|
| c_w, centre / edge crop (ADU per e⁻) | 0.310 / 0.317 | 0.300 / 0.303 |
| white fraction of neutron variance | 0.32 | 0.31 |
| PSF effective area 1/Σp² | 36 px | 37 px |
| splash correlation at 1 px, centre / edge | 0.84 / 0.84 | 0.84 / 0.83 |
| k (Gamma shape of A), used / best fit | 4 / 4 | 4 / 1000 |
| mean ADU per neutron (centre) | 21 ADU (~69 e⁻) | 23 ADU (~75 e⁻) |
| neutrons per pixel per 60 s (centre) | 2.4 | 8.1 |

Same camera constant, PSF and splash brightness at both positions; only the neutron
rate changes (×3.3, close to the ×3.5 of the mean signal). k is only weakly
constrained: the fit score is flat for any k ≥ 1 (differences at the level of the
simulation noise), so the data say "brightness per neutron is not very skewed" and
no more. One shared value, k = 4 (the far optimum, 60 frames), is used for both.

## Checks (centre crop, real vs model, gammas and dark included)

| | far real | far model | close real | close model |
|---|---|---|---|---|
| pixel variance, masked (ADU²) | 55.6 | 55.4 | 175.7 | 177.2 |
| var of 2×2 sums / independent | 2.52 | 2.44 | 2.68 | 2.62 |
| var of 4×4 sums / independent | 6.38 | 6.05 | 7.02 | 6.79 |
| var of 8×8 sums / independent | 12.35 | 11.52 | 13.87 | 13.30 |

- Noise power spectrum, autocorrelation and the histograms of 1×1 and 4×4 sums
  (core, left tail and gamma tail) overlap with the real ones.
- Example residual frames look alike (blotchy texture plus gamma spots); the 01
  per-pixel model looks like salt-and-pepper.
- **Small remaining gap:** binned variance is 4–7 % low at 4×4 / 8×8 (a little
  low-frequency power is lost in the PSF taper), and the model spectrum is slightly
  high around 0.35–0.5 cycles/px. Small next to what the per-pixel model misses
  (×1.0 vs ×12).

## Why not one stage (one fixed kernel per neutron)

Tried first: it reproduces the correlation but is more skewed than the data at every
k, because all variance, including the sharp lag-0 spike, then comes from a few bright
events. Splitting off the white photo-electron noise fixes this.
