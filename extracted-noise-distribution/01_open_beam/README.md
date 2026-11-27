# 01 Open beam (neutrons), per-pixel model

> For generating images use **`01b_neutron_splash`**: this per-pixel model gets the
> distribution of each pixel right but has no spatial correlation. 01 still provides
> the per-pixel mean `mu` (beam shape) and slope map `c(x,y)` that 01b uses.

Data: far = `NI-noise-extraction/OB` (NI_03_07, 60 × 60 s); close =
`NI_12_08_2026/OB_vacuum` (20 × 60 s). Dark offset per session = per-pixel median of
that session's shutter-closed stack; read-noise map from 02.
Script: `measure.py`. Sampler: `model.py`. Figures: `figures/ob_distribution_*.png`,
`figures/ob_var_ratio_*.png`, `figures/ob_frames_*.png`.

## Model (most basic, per pixel)

    OB(x, y) = dark (02)
             + c(x, y) · Poisson(s_frame · lam(x, y) · t/60)
             + gamma layer (03)
    s_frame ~ Normal(1, frame_rel_std)

- `mu(x, y)`: per-pixel mean above dark, gamma spots masked (`common.masked_mean_var`:
  clip at 5 robust σ, then mask every sample > 6σ plus a 2 px rim around it in that
  frame). This holds the beam shape.
- `c(x, y)`: local slope of variance vs mean (ADU per count), smoothed over 24 px.
- `lam = mu / c`: expected counts per pixel in 60 s. `t` scales the counts.

Saved in `output/ob_model_{far,close}.npz` (`lam`, `c_map`, `mu`, `var`, `offset`,
`frame_rel_std`).

## Measured

| | far (NI_03_07) | close (NI_12_08) |
|---|---|---|
| centre mean above dark | 52 ADU | 183 ADU |
| global slope c (bad fit, see below) | 1.09, intercept −4 | 1.11, intercept −26 |
| c(x, y) centre / p95 / p5 | 1.05 / 1.00 / 0.73 | 1.06 / 1.05 / 0.82 |
| centre counts lam per 60 s | 49 | 174 |
| beam power fluctuation per frame | ~0.5–1 % (rough) | ~0.7 % (rough) |
| samples masked as gamma spots + rims | 10 % | 3.6 % |

Note: a first version only clipped the bright core of each gamma spot. The dimmer rim
pixels stayed in and made c(x,y) ~10 % too high at the far position (they were then
counted twice: in c and again in the gamma layer). Fixed by the rim masking above.

### 1. Variance per pixel follows the beam shape, but not with one c

With a single global c, measured/predicted variance is 0.75 at the edge and ~1 in the
centre. The pattern is radial around the chip centre, not around the beam (clearest
in the round close beam), and at equal mean c differs between r = 0 and r = 200 px.
So c is a property of position (most likely lens vignetting: fewer ADU per neutron at
the edge). With `c(x, y)` the ratio is **1.00 ± 0.01** over the whole beam, at both
positions. Note: `c(x, y)` is fitted on the same frames, but only as a 24 px smooth
map, so it cannot absorb pixel noise.

### 2. Per-pixel histogram: passes

Pooled over pixels of equal mean, the real distribution (no clipping) matches
dark + `c·Poisson` + gamma layer over 5 decades, core and tail, at both positions.
Without the gamma layer the tail above ~+45 ADU is missing entirely.

### 3. Spatial correlation: fails (expected)

| | far real | far model | close real | close model |
|---|---|---|---|---|
| neighbour correlation (1 px) | 0.43 | 0.14 | 0.49 | 0.06 |
| var of 4×4 sums / independent | 4.9 | 1.8 | 5.8 | 1.4 |

The model's small correlation comes from gamma spots below the mask threshold. The
real neutron noise is correlated out to ~5 px (splashes), so on 4×4 binned images it
is ~5× noisier than independent pixels. The basic model is pixel-independent and
misses this completely; in `ob_frames_*.png` the real background is blotchy and the
model background is salt-and-pepper.

## What is still needed

The per-pixel marginal is right; the joint (spatial) structure is not. Done in
`01b_neutron_splash` (two-stage compound Poisson: neutron splashes + photo-electron
shot noise).
