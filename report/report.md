# Synthetic noise-to-clean denoiser for CROCUS neutron radiography: first full run

Date: 29 November 2026. Far position (NI_03_07 beam, 10 × 60 s per image).

## 1. Summary

- A supervised denoiser (R6 architecture: dilated CNN, 333 k parameters) was trained
  **only on synthetic pairs**. The noise is sampled from our own CROCUS images:
  - neutron splashes;
  - photo-electron noise;
  - dark offset and read noise;
  - real gamma spots;
  - pixel gain pattern;
  - beam shape.

  It works on **real** images it has never seen: Cd sheet, PE steps, water step wedge,
  PSI test pattern, Furret, and even the close position.
- **Noise.** On real far-position images, the T noise of a 10 × 60 s acquisition drops
  from 0.085 (median of 10 frames, the current pipeline) or 0.135 (naive sum) to
  **0.013**. In beam time at equal noise this is about **×40 at pixel scale** and
  **×3–4 at 1.6 mm scale**. These numbers come from two independent acquisitions, with
  no reference needed.
- **Quantitative T is kept.** The bias is ≤ 0.007 in T on every real scene, ≤ 0.002 on
  synthetic data. The naive sum is biased by +0.03…+0.09 because of the gammas.
- **Edges are kept.** On the real Cd sheet the 10–90 % width is 7.02 px for the net
  against 7.12 px for the reference (top edge), and 9.32 against 9.56 px (right edge).
  There is no blur like R6 Noise2Noise had (10.75 px vs 5.3 px on PSI).
- **Main weakness: fine low-contrast structure.** Strips with a pitch of 6–9 px keep
  only 75–85 % of their contrast. The finest PSI group keeps about 25 %. Texture inside
  dark objects (Furret) is smoothed into a "watercolour" look (section 7).
- Step 5 (exposure map) is done. It answers "how long to irradiate to see a feature",
  checked by Monte Carlo (section 5).
- Sample scatter is real and strong for water. It is analysed but **not** modelled
  yet, as you asked (section 3.2).

## 2. Pipeline (Steps 1–6)

| Step | What | Where | Status |
|---|---|---|---|
| 1 | Noise components measured on real stacks: dark, gammas, open-beam neutron splash model | `extracted-noise-distribution/` | done |
| 2 | Forward model T(x,y) → (noisy, clean): blur σ_g(z) from the tilted Cd sheet, beam map with real field edges, two-group T | `forward_model/` | done |
| 3 | Validation gate: simulated vs real noise on sample images; scatter check on water | `validation/` | noise passes; scatter found |
| 4 | Object library: discs, tilted rectangles, line-pair groups, Siemens stars, plates and gradients, scatter halos, materials incl. water | `forward_model/objects.py`, `training/make_dataset.py` | first version |
| 5 | Exposure map | `exposure_map/` | done |
| 6 | Training, evaluation on synthetic and real data | `training/` | first full run |

The forward model:

    T_blur = G(σ_g(z)) ∗ T,       σ_g(z) = √(1.05² + (0.354·z[cm])²) px   (L/D ≈ 70 in the 4σ convention)
    noisy  = Σ_10 frames [ gain · splash_neutrons(T_blur · beam) + dark + gammas ]
    clean  = 10 · ( PSF ∗ (T_blur · beam) + dark offset )

The target is **clean but blurred**, as a noise-free detector would record it. There is
no deconvolution, so no hallucination.

## 3. Validation of the simulator (Step 3)

### 3.1 Noise: passes

![Cd sheet: real vs simulated noise](images/noise_model/validate_Cd_edge.png)

The real object is used as the input to the simulator, then the same pipeline is
applied to the real and the simulated frames. The 10-frame noise sd matches at every
T level (Cd sample):

| T | 0.11 | 0.70 | 0.83 | 1.0 |
|---|---|---|---|---|
| sd, ADU (real / sim) | 18.7 / 18.4 | 28.7 / 28.4 | 31.3 / 30.2 | 33.4 / 33.2 |

- The noise spectra match.
- The gamma tails match.
- The gamma bias of the naive normalization matches (T 0.11 reads 0.20 in both).

More figures:
- `images/noise_model/validate_PE_Steps.png`, `splash_far.png`, `gamma_spot_examples.png`;
- `check_forward.png` (open beam, real vs synthetic);
- `blur_vs_distance.png` (blur vs z);
- `fullframe_example.png`, `siemens_star.png`.

### 3.2 Scatter: real, strong for water, not modelled yet

| | |
|---|---|
| ![water profiles](images/scatter/water_profiles.png) | ![water fit](images/scatter/water_scatter_fit.png) |

Data: water step wedges in an Al casing, placed on the scintillator (z = 0).

- **Halo outside the cells.** T reaches 1.10–1.13 next to the cells and decays over
  about 150 px (15 mm).
- **Dome inside the uniform cell.** T is 0.68 at the walls and 0.84 at the centre.
- **One kernel explains both** (`validation/scatter_water.py`): a fraction a ≈ 1.0 of
  the removed signal, spread over about 77 px. An exponential kernel and a point
  scatterer ≈ 1 cm from the scintillator give the same fit.
- **Without scatter** the right cell would read T ≈ 0.60. It reads 0.78. An
  absorption-only interpretation would therefore **underestimate the water thickness
  by about 2×**.
- **Cd sheet** (Step 3): a weak halo, ε ≈ 4 % over 43 px, from the plates and the holder.
- The split into absorption and scattering needs the cell thicknesses. They are
  unknown, and a measurement at a second distance is planned.

What the training does for now:
- 40 % of the scenes carry a mild random halo, T + a·G_s ∗ (1 − T) with a ≤ 0.4 and
  s = 15–80 px;
- the halo is put in **both** the noisy and the clean image, because it is signal;
- the denoiser keeps the halo; scatter correction is a separate later step.

## 4. Training data (Steps 4 and 6)

![synthetic pairs](images/training_pairs/overview.png)

The folder `images/training_pairs/` holds 16 example pairs from the validation split
(never trained on). Each image shows five panels:
- noisy input (10 × 60 s), as T;
- clean target, as T;
- noisy − target;
- network output, as T;
- output − target.

Dataset (`training/make_dataset.py`): 16,000 train and 400 validation windows of
256² px, each cut from a simulated 2048² chip.
- **Content:**
  - 15 % are open beams;
  - 85 % are random scenes, of which 35 % lie on large dark plates or gradients
    (T down to 0.1) and 40 % carry a scatter halo.
- **Object distance:** 57 % at z = 0, the rest uniform over 0–8 cm.
- **Position:** 30 % of the windows lie anywhere on the chip (beam fall-off, field
  edge, the dark region outside the beam with only dark and gammas).
- **Units:** (ADU − 10 × dark offset) / 514, i.e. 1 ≈ the beam centre.
- **Loss:** L2 in **transmission units**, ((out − clean) / clean OB)², so dark regions
  count as much as bright ones.
- **Training:** 30,000 steps, batch 16, 256² crops, rotation and flips, on the
  RTX 5070 (48 min).

## 5. Exposure map (Step 5)

![exposure map](images/exposure/exposure_map.png)

**Method:**
- an ideal observer (prewhitened matched filter) detecting a disc of diameter D with
  contrast ΔT;
- the noise is the measured splash noise spectrum plus read noise, with the OB taken
  at the same exposure;
- the blur is the splash PSF plus σ_g(z);
- the gammas are assumed removed, as the denoiser or the median does;
- threshold d′ = 5 (Rose criterion).

The **Monte-Carlo check** with the full splash simulation gives d′ = 4.2, 5.2, 5.2 and
5.0 where 5.0 was predicted.

Selected values (beam centre, object and OB each exposed this long):

| feature | ΔT = 0.01 | ΔT = 0.05 | ΔT = 0.2 |
|---|---|---|---|
| D = 0.5 mm (5 px), T_b = 1, z = 0 | 19 days | 18 h | 78 min |
| D = 1 mm, T_b = 1, z = 0 | 3.4 days | 3.2 h | 14 min |
| D = 2 mm, T_b = 1, z = 0 | 14 h | 34 min | 2.5 min |
| D = 5 mm, T_b = 1, z = 0 | 2.4 h | 6 min | < 1 min |
| D = 1 mm, T_b = 0.3, z = 0 | 16 h | 39 min | 3 min |
| D = 1 mm, T_b = 1, z = 4 cm | 4.2 days | 4.1 h | 18 min |

- **Rule of thumb.** The required time scales as 1/ΔT² and roughly as 1/D² for large
  features. Below about 3 px it rises steeply, because of the blur.
- **Where blur, not noise, limits.** The MTF falls to 0.1 at a pitch of 5.3 px at z = 0
  (strips of 0.27 mm), 7.1 px at 4 cm and 10.2 px at 8 cm. Finer strips need
  impractical beam time at any exposure (`images/exposure/mtf.png`).
- **The map is for an ideal observer.** It assumes no denoiser. The denoiser does not
  beat this limit for a known feature; it reaches it without knowing the feature.
  Redoing the map with the denoiser in the loop is listed in section 7.

## 6. Results

### 6.1 Synthetic validation (truth known exactly)

| clean T | bias, noisy input | bias, net | sd, noisy input | sd, net |
|---|---|---|---|---|
| 0.00–0.20 | +0.088 | +0.001 | 0.036 | 0.009 |
| 0.20–0.45 | +0.087 | +0.002 | 0.044 | 0.013 |
| 0.45–0.80 | +0.088 | +0.001 | 0.055 | 0.015 |
| 0.80–0.95 | +0.089 | +0.001 | 0.062 | 0.015 |
| 0.95–1.5 | +0.090 | −0.000 | 0.065 | 0.011 |

![transfer](images/synthetic_transfer.png)

**Structure transfer** (left panel: how much clean structure the net keeps, per
spatial frequency):
- about 1.0 at low frequencies;
- a dip to **0.82–0.85 at 0.11–0.16 cycles/px** (pitch 6–9 px), for z < 3 cm;
- about 1.0 again above 0.25 cycles/px, where the blur has already removed almost all
  structure.

The remaining error (right panel) is at low frequencies.

### 6.2 Real images

![gallery](images/real_denoised/gallery.png)

Each row of the gallery shows:
- the naive sum of 10 × 60 s (gammas in);
- the median of the same 10 frames (the current pipeline);
- **the network output**;
- the reference (mean of the other 5–50 frames).

Full-frame figures and residual maps (method − reference) are in
`images/real_denoised/real_<scene>.png` and `real_<scene>_residual.png`.

**Noise without a reference.** Two independent 10 × 60 s acquisitions (frames 0–9 and
10–19), open flat region, sd of T after b × b binning:

| scene | binning | naive | median of 10 | **net** | beam-time factor vs median |
|---|---|---|---|---|---|
| Cd sheet | 1 px | 0.126 | 0.081 | **0.012** | ×45 |
| Cd sheet | 4 px | 0.106 | 0.045 | **0.011** | ×16 |
| Cd sheet | 16 px (1.6 mm) | 0.041 | 0.019 | **0.009** | ×4 |
| water | 1 px | 0.132 | 0.083 | **0.013** | ×42 |
| water | 16 px | 0.047 | 0.020 | **0.010** | ×3.6 |
| PE steps | 1 px | 0.155 | 0.092 | **0.015** | ×39 |
| PE steps | 16 px | 0.056 | 0.020 | **0.012** | ×3.1 |

The net's remaining noise is low-frequency: it hardly drops with binning. At large
scales the gain over the median comes only from rejecting the gammas and averaging
better than a median.

**Bias against the reference** (flat regions, T units):

| scene | T level | naive | median | net |
|---|---|---|---|---|
| Cd sheet | 0.11 (Cd) | +0.087 | +0.003 | −0.004 |
| Cd sheet | 0.70 | +0.061 | +0.006 | +0.002 |
| Cd sheet | 1.02 | +0.039 | +0.007 | +0.003 |
| water | 0.71 | +0.041 | +0.001 | −0.001 |
| water | 1.01 | +0.034 | −0.003 | −0.007 |
| PE steps | 0.92 | +0.048 | +0.027 | +0.029 |
| Furret | 0.18 | +0.071 | +0.011 | +0.006 |
| Furret | 0.49 | +0.046 | −0.009 | −0.016 |
| Al steps, close | 0.70 | +0.012 | +0.008 | +0.009 |

The +0.03 on the PE step and the +0.008 at the close position are shared by the median
and the net, so they come from the reference (drift, edge pixels), not from the net.
The −0.016 on Furret is discussed in section 7.

**Edges** (real Cd sheet, 10–90 % width):

| edge | reference | naive | median | net |
|---|---|---|---|---|
| top | 7.12 px | 7.64 px | 7.19 px | **7.02 px** |
| right | 9.56 px | 9.53 px | 9.64 px | **9.32 px** |

**PSI line pairs** (2 Oct, 10 × 60 s):

![PSI profiles](images/real_denoised/psi_line_profiles.png)

- **Single rows:** the net separates strips that are buried in noise in the median
  and the reference.
- **Averaged over 60 rows:**
  - the medium and coarse groups keep about 70–85 % of the reference contrast;
  - the finest group (x ≈ 950–1000) keeps about 25 %.

**Close position** (12 Aug, 3.5× more counts, never seen in training): the net still
works. Repeat sd is 0.007 against 0.041 for the median. Edges and the Cd plateau are
correct, and the bias is the same as the median's.

**No invented structure.**
- **Residual maps:** they show only low-frequency blotches and slight smoothing at
  thin walls, with no strips or edges where there are none.
- **Siemens star** (synthetic replica of the real star, 10 × 60 s):

  ![star](images/synthetic_star.png)

  - With 128 spokes the net gives a grey disc and invents no spokes. It also erases
    the faint outer-rim spokes that the clean target still shows (the ring in the
    error map).
  - With 24 spokes they are reproduced cleanly down to a radius of about 40 px. Closer
    to the centre (spacing below about 10 px) they fade to grey earlier than in the
    target. This is the same fine-structure loss as issue 1.

## 7. Issues and ways to improve

| # | Issue | Evidence | Way to improve |
|---|---|---|---|
| 1 | **Fine strips lose contrast** (pitch 6–9 px: 75–85 % kept; finest PSI group about 25 %) | transfer dip at 0.11–0.16 cycles/px; PSI profiles | (a) more fine structure in training: line pairs in every scene, more pitches of 4–10 px, random textures; (b) a loss term on high frequencies, or SSIM / a perceptual term; (c) a bigger model (U-Net, more channels; it is only 333 k parameters now); (d) longer training (30 k steps with a one-cycle schedule; validation loss had flattened at 3.2e-4) |
| 2 | **"Watercolour" look in dark, textured regions** (Furret, PE steps at low ΔT) and a −0.016 bias at T ≈ 0.5 on Furret | gallery rows 2 and 5; bias table | the training scenes are piecewise flat; add **textured objects** (random fields, porous media, biological-like structure, real T maps from long acquisitions as objects, as in Step 3) |
| 3 | **Remaining low-frequency noise** (sd 0.01 at 1.6 mm), blotchy look in flat regions | noise-vs-binning table | partly fundamental (counts). Options: give the net **all 10 frames** instead of their sum (gammas are easier to reject frame by frame, so the net can come closer to the Poisson limit); use a denoised **long OB** (60 frames) instead of a 10-frame OB in the normalization |
| 4 | **Faint rims at object edges** in synthetic output − target (about 0.02 T) | `training_pairs/pair_243.png` | train longer; add a gradient-matching loss; check the T-unit weighting at edges, where the OB floor dominates |
| 5 | **Scatter not physical** in training (random halo only) | section 3.2 | after the second-distance water measurement: per-material (Σ_abs, Σ_scat, a, kernel(z)) model and a scatter-correction step |
| 6 | **Two-group T and material values are illustrative** | F_FAST 0.11 from Cd only | PE step thicknesses, then fit μ_th and μ_fast; a Siemens star datasheet (spoke count) |
| 7 | **Only the far position** was simulated | close position works, but untrained | build the close-position forward model (bank and rate already measured in Step 1) and train on both, or condition on the beam level |
| 8 | **Small evaluation references** (PSI and Furret: 5 frames) | ref sd 0.07–0.08 | for PSI and Furret, use the repeat-noise metric only, or acquire long reference stacks (≥ 60 frames) of the PSI pattern |
| 9 | **No head-to-head with R6 Noise2Noise** on the same protocol | — | run `n2nni` R6 (`best.pt`) on the same scenes and metrics (5-frame input, PSI edge and g1–g3 contrast) |
| 10 | **Edge-of-field masking**: corners where OB < 20 % of the peak are blank | full-frame figures | cosmetic; lower the floor or show raw denoised counts there |
| 11 | **Exposure map without the denoiser** | section 5 | redo the map by simulation with the trained net (detectability of discs and strips vs exposure), to give the beam-time gain per feature size |
| 12 | The PE region at T ≈ 0.92 reads 1.3 % high in the simulator; the blur was calibrated on the same Cd sheet it was tested on | Step 3 | independent edge test (e.g. the Al steps or the PSI edge) |

Suggested next iteration, cheapest first:
1. **Issues 1 and 2.** Change the training content: more line pairs and textures, plus
   real T maps as objects. Retrain, about 1 h.
2. **Issue 3.** Give the net all 10 frames as input.
3. **Issue 9.** Compare head-to-head with R6.

## 8. Reproduce

Run from the repo root, after the Step 1–2 scripts (see `forward_model/README.md`):

    python validation/validate_samples.py        # Step 3 noise gate
    python validation/scatter_water.py           # water scatter analysis
    python exposure_map/exposure_map.py          # Step 5
    python training/make_dataset.py              # Step 6 data (≈ 10 min, 24 cores, 13 GB)
    python training/train.py --steps 30000       # GPU, ≈ 50 min
    python training/evaluate_synthetic.py
    python training/evaluate_real.py
    python training/noise_vs_scale.py
    python training/make_pair_figures.py
    python report/make_gallery.py

Images are generated into `report/images/` and are not committed (`.gitignore`); the
checkpoint is `training/output/run/best.pt`.
