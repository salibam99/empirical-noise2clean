# Step 3: validation gate on real sample images (far position, NI_03_07)

`validate_samples.py`. Figures in `figures/`, numbers in `output/` (generated, not
committed). Needs the noise scripts and the forward model to have been run first.

Method: the real 30/60-frame reference T (gamma spots masked, 9 px median filter) is
used as the object, so real T levels, shapes and sample scatter are included. The
same number of frames is simulated, and real and simulated stacks go through the
identical pipeline. Statistics only away from edges.

## Result: noise passes

Cd sheet sample (`Cd_edge`, 30 × 60 s), residual of a 10-frame sum:

| T level | sd real / sim (ADU) | > 5 sd real / sim | naive T real / sim | median-of-10 T real / sim |
|---|---|---|---|---|
| Cd-like 0.11 | 18.67 / 18.36 | 9.75 / 9.88 % | 0.199 / 0.201 | 0.116 / 0.116 |
| medium 0.70 | 28.71 / 28.44 | 7.07 / 7.10 % | 0.763 / 0.764 | 0.708 / 0.708 |
| weak 0.83 | 31.32 / 30.20 | 6.57 / 6.34 % | 0.873 / 0.863 | 0.831 / 0.826 |
| open 1.02 | 33.38 / 33.24 | 6.03 / 5.92 % | 1.063 / 1.059 | 1.030 / 1.025 |

- Noise power spectrum per T level: real and simulated overlap.
- Histogram of naive T − reference T (whole field, incl. the gamma tail): overlap.
- Gamma spots per frame in the beam field: real 6647, simulated 6352 (−4 %, the known
  merging of overlapping pasted spots). No visible excess from Cd capture gammas.
- PE steps (60 × 60 s): open/steps 29.35 / 29.28 ADU. The few flat pixels with
  T ≈ 0.92 (5.7 k px) read 1.3 % higher T in the simulation; small region, to recheck
  with a step-wise analysis.
- The naive 10-frame normalization is biased by gammas the same way in real and
  simulated images (T 0.11 → 0.20). The median of 10 frames removes most of it.

## Finding: sample scatter halo under strong absorbers

T under the Cd sheet is not flat: 0.133 at 5–10 px inside the edge, 0.120 at 20–40 px,
0.107 at 150–300 px. A halo fit (fraction ε of the signal spread by exp(−r/λ)) gives
ε = 4.2 %, λ ≈ 43 px, true T under Cd = 0.109.

The open beam does **not** show this halo outside the beam field (left/right/bottom:
≤ 0.004 where 0.011–0.018 would be expected), so it is not a detector property: it
comes from the sample (neutrons scattered by the Al/steel/Zn plates and holder). It is
real signal of the object, not noise. Consequence: the two-group floor is set to
F_FAST = 0.11 (`objects.py`).

## Not covered yet

- Edge widths are calibrated on the same Cd sheet (Step 2); no independent edge test.
- The fast fraction (two-group model) needs known PE step thicknesses.

## Water step wedges: sample scatter (`scatter_water.py`)

Water cells in an Al casing, on the scintillator (z = 0), 60 × 60 s. Halo outside the
cells (T up to 1.10–1.13, ~150 px), dome inside the uniform cell (0.68 at the walls,
0.84 centre). One kernel fits both: fraction a ≈ 1.0 of the removed signal spread over
~77 px (exponential) / a point scatterer ~1 cm from the scintillator; without scatter
the cell would read T ≈ 0.60 instead of 0.78. Cell thicknesses unknown, so absorption
and scattering cannot be separated yet. Figures in `report/images/scatter/`.
