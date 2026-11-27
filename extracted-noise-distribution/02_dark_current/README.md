# 02 Dark current

Data: `NI_11_08_2026/DC_no_power` (reactor off, 20 × 60 s), the clean dark.
Script: `measure.py`. Sampler: `model.py`. Figure: `figures/dc_distribution.png`.

## Model

    DC(x, y) = round(offset(x, y) + Normal(0, sigma(x, y)))

`offset` and `sigma` are per-pixel maps (`output/dc_model.npz`).

## Measured

| Quantity | Value |
|---|---|
| offset, median | 552.4 ADU |
| offset, spatial spread | 0.6 ADU (with faint ~256 px block pattern, kept in the map) |
| read noise σ, median (p5–p95) | 2.48 ADU (1.85–3.19) |
| hot pixels (offset > 10 robust σ) | 36 |
| cosmic hits (> 8σ) per frame | ~77 pixels (~19 spots) |
| neighbour correlation, cosmics masked | < 0.02 (white) |

## Check

Per-pixel Gaussian matches the real residual histogram over 4 decades; autocorrelation
is a delta in both. **Passes.** The only extra in real darks is ~19 cosmic spots per
frame, negligible next to the gammas (see 03).

## `DC_justshutdown` (NI_03_07) is not a dark

Same offset (+0.8 ADU) and σ (2.6 ADU), but ~22,600 bright pixels per frame (~3,400
spots), decaying frame by frame: decay gammas after shutdown. Do not use it as a dark.
The session offset for NI_03_07 is taken instead from the per-pixel median of
`closed_shutter_DC_with_beam` (median removes the gamma spots).
