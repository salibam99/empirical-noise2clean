# Fine structure: how long to irradiate to recover the PSI line pairs

    python fine_structure/psi_fine_structure.py      # ≈ 1 min with GPU

Results go to `output/psi_fine_structure.txt`, figures to `figures/`.

## Data

The PSI test pattern was measured on 2 Oct 2026 (folder `NI_02_10_2026`) at the far position,
with 52.5 ADU per frame at the beam centre.

| Set | Frames | Total exposure |
|---|---|---|
| `PSI_test_pattern_15x_60spf` | 15 × 60 s | **15 min** (our longest) |
| `PSI_test_pattern_20x_10spf` | 20 × 10 s | 200 s |

There is no 20 × 60 s set. The network evaluation used 10 of the 15 frames as input and only
5 as the reference.

## Method

1. **Measure.**
   - Along the slot strip (rows 800–950, 15 mm of slot length), the local pitch and the slot
     modulation (fundamental Fourier amplitude) are measured in 48 px windows, frame by frame,
     with gamma spots masked.
   - The spread between frames gives the noise of a single 60 s frame. It is measurable even
     where the strips are not visible.
2. **Fit** contrast vs pitch with the measured splash MTF plus an extra Gaussian blur.
   - Result: slot depth ΔT = 0.18, extra blur 1.4 px.
   - So the pattern sat about 4 cm from the scintillator, or had equivalent blur.
   - The fit predicts the contrast of groups too fine to measure.
3. **Simulate** gratings of 0.4–2.0 mm pitch with the forward model, for both the raw
   pipeline and the network. The simulated noise matches the real noise: 0.0030 vs 0.0028
   for a 10-min image.
4. **Required time.** With A = contrast and s₁₀ = noise of a 10-min image:
   t = 10 min × (k·s₁₀/A)² × (window area / feature area). Two criteria:
   - **group detected:** k = 5 on the whole group (48 px × 15 mm);
   - **each line pair visible:** k = 3 on one line pair over 2 mm of strip length.

## Answer (far position, as mounted)

| Pitch | Group detected (raw) | Each line pair visible (raw) | Same, pattern on the scintillator |
|---|---|---|---|
| 2.0 mm | < 1 min | 3 min | 2 min |
| 1.4 mm | 1 min | 7 min | 5 min |
| 1.0 mm | 2 min | 20 min | 9 min |
| 0.8 mm | 2 min | 40 min | 11 min |
| 0.7 mm | 7 min | 2 h | 24 min |
| 0.6 mm | 15 min | 5.5 h | 34 min |
| 0.5 mm | 1 h | 27 h | 1 h |
| 0.4 mm | 44 h | 60 days | 9 h |

- **The 15-min data is consistent with this table.**
  - Groups down to about 0.75–0.8 mm pitch are detected.
  - Nothing is detected left of x ≈ 930 px, so the finest PSI groups have a pitch of
    ≲ 0.6 mm. Their exact pitches need the PSI pattern datasheet.
- **Below about 0.5 mm, the blur sets the limit, not the noise.**
  - Contrast falls roughly as exp(−2π²σ²/p²). Each 0.1 mm finer costs one to two orders of
    magnitude in beam time.
- **The cheapest gain is mounting.** With the pattern on the scintillator (no extra 1.4 px
  blur), a 0.5 mm group needs about 1 h instead of 27 h to show every line pair, and a
  0.6 mm group about 30 min instead of 5.5 h.

## The current network does not help for fine, low-contrast gratings

| Pitch | Contrast kept, real PSI image | Contrast kept, isolated synthetic grating |
|---|---|---|
| 2.0 mm | 89 % | 73 % |
| 1.4 mm | 83 % | 46 % |
| 1.0 mm | 58–69 % | 14 % |
| 0.8 mm | 27–32 % | 7 % |
| ≤ 0.6 mm | — | ≤ 5 % (removed) |

- **On a grating with nothing around it, the network removes more.** On the real pattern it
  can also see the coarser slots and the slot ends; an isolated fine grating gives it no
  context.
- **Averaging network outputs over a longer run does not restore contrast it has removed.**
  In `figures/psi_fine_groups_vs_exposure*.png`, the 0.8 mm group stays flat in the network
  column even after 16 h, while the raw mean shows it after about 1 h.
- **For fine structure, the right tool today is a long raw acquisition (gamma-masked mean).**
- **This quantifies issue 1 in `report/report.md`.**
  - The retrained network needs fine, low-contrast gratings in its training scenes.
  - This analysis then serves as the test: the network's contrast-kept curve should approach
    100 % down to about 0.7 mm, and nothing should appear where the strips cannot be detected.

## Figures

- `figures/psi_required_exposure.png`
  - left: measured contrast vs pitch, with the fitted model;
  - right: required exposure vs pitch, raw and network, for both criteria.
- `figures/psi_fine_groups_vs_exposure.png`
  - simulated 0.5–1.0 mm groups after 10 min, 1 h, 4 h and 16 h, raw vs network;
  - grey scale 0–1.
- `figures/psi_fine_groups_vs_exposure_stretched.png`
  - the same, with the grey range stretched to 0.6–1.0 so the strips can be judged by eye.
