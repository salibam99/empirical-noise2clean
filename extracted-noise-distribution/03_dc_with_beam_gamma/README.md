# 03 Gamma rays on the chip (shutter closed, reactor on)

Data: far = `NI-noise-extraction/closed_shutter_DC_with_beam` (NI_03_07, 30 × 60 s);
close = `NI_12_08_2026/DC_with_power` (20 × 60 s).
Scripts: `measure.py` (rate, size, brightness, bank), `check_correlation.py` (spatial
correlation / bleeding). Sampler: `model.py`.
Figures: `figures/gamma_distribution.png`, `figures/gamma_spot_examples.png`,
`figures/gamma_correlation_{far,close}.png`.

Position from the open beam: NI_03_07 centre ≈ 52 ADU net, August ≈ 184 ADU net
(×3.5), so NI_03_07 = far, August = close.

## Model

    G(x, y) = sum of N real spot cut-outs pasted at random positions,  N ~ Poisson(rate)
    shutter-closed frame = model.sample_with_dark(bank, offset, sigma)

- **Cut-out** = detected spot (seed > 8σ_read = 20 ADU, grown over connected pixels
  > 3σ_read) **plus a 2 px rim** around it, with the real pixel values. The rim keeps
  the faint halo and the column trail that lie below the detection threshold.
- Cut-outs carry real read noise, so `sample_with_dark` adds dark *noise* only where
  no cut-out was pasted (the offset everywhere). Plain dark + `sample()` would count
  read noise twice under every spot.
- **Bank** = the session's own spots (`output/gamma_bank_{far,close}.npz`).
- **Rate** = detected spots per frame. The bank already contains spots that merged in
  the real frames, so pasting at the detected rate keeps the total gamma signal.

## Measured

| | far (NI_03_07) | close (NI_12_08) | no power (cosmics) |
|---|---|---|---|
| spots / 60 s frame | 14,470 | 5,450 | 19 |
| var/mean of the count | 1.03 | 1.29 | 1.3 |
| size, median (p99) | 8 px (47) | 8 px (37) | 5 px |
| total ADU, median (p99) | 570 (6,700) | 550 (6,000) | 270 |
| spatial density | uniform | uniform | |

- Spot size and brightness are the same at both positions; the far position sees
  **2.7× more** gammas while getting 3.5× fewer neutrons.
- Count per frame is Poisson (var/mean ≈ 1) and stable over the stack.
- The brightest spots saturate (peak ≈ 33,000 ADU) and bleed along columns; a few are
  long cosmic tracks.

## Spatial correlation / bleeding into neighbours (`check_correlation.py`)

Real vs model, 20 shutter-closed frames each, 1536² central crop:

| | far real | far model | close real | close model |
|---|---|---|---|---|
| mean excess 1 px outside a detected spot (ADU) | 1.30 | 1.31 | 1.36 | 1.38 |
| variance 1 px outside (ADU²) | 8.29 | 8.62 | 7.89 | 8.16 |
| variance far from spots (ADU²) | 6.65 | 6.49 | 6.44 | 6.49 |
| column bias, y − x autocorr at lag 2, values capped at 300 ADU | +0.025 | +0.023 | +0.009 | +0.012 |
| same, capped at 60 ADU | +0.017 | +0.016 | 0.000 | +0.002 |

(± 0.001–0.002 on the column bias.)

- **Halo:** real spots have a faint ~1 px rim (~1.3 ADU mean) below the detection
  threshold. The first bank (detected pixels only) missed it (0.14 ADU); the 2 px rim
  fixes it.
- **Column bias:** at the far position faint spot pixels are slightly elongated along
  columns (y), in every frame. Not at the close position, so it is likely the gamma
  incidence direction rather than the CCD. It is reproduced because each session
  uses its own spots (a far model built from close spots lost it: +0.010 / 0.000).
- **Mean spot profile** (stacked on the peak, 4 brightness classes, out to 15 px):
  real and model overlap.
- **Spot positions are not clustered**: pair correlation along a column equals that
  along a row (0.91 vs 0.89 far, 0.96 vs 0.97 close). Bleeding is within spots, not
  chains of separate spots.
- **The uncapped autocorrelation** is set by a few giant saturated events and scatters
  ±0.06 between frames, so it cannot show the column bias; hence the capped test.

## Remaining differences (known, small)

- Merging: pasted spots overlap and merge again, so the model shows ~12 % (far) /
  6 % (close) fewer separate spots and ~20 % / ~11 % more bright (> 5,000 ADU)
  composites. Total gamma ADU per frame matches within ~2 %. (Raising the rate to
  restore the count was tried first: +13 % gamma signal and +32 % bright spots.)
- Overlapping rims double their read noise (variance 1 px outside spots 8.6 vs 8.3).
