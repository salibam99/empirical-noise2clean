# Research plan: synthetic noise-to-clean training

Goal: build (noisy, clean) training pairs from synthetic transmission images, with noise
taken from our own CROCUS radiographs, then train a supervised denoiser and test it on
real neutron images. Background and baseline numbers are in
`NEXT_synthetic_noise2clean.md`.

Status (2026-11-29): first full run of Steps 1–6 done; results, figures and the list
of issues in `report/report.md`. Next: iterate on the issues there (fine structure,
textured objects, 10-frame input, R6 head-to-head).

## 1. Main risk (resolved): Option A is not possible as written

The brief's preferred route (Option A) was to paste real splashes cut out of low-flux
frames. That needs single neutron events to be sparse and bright enough to isolate.

Measured in Step 1: ~2–8 neutrons land per pixel per 60 s at the far position, each
spread over ~36 px (~20 ADU per neutron), so ~90–300 splashes overlap at any point.
Single splashes cannot be cut out. Replaced by a fitted splash model (01b), validated
against real open beams.

## 2. Plan

### Step 1: the three basic noise distributions — done 2026-11-27

Results, scripts and samplers: `extracted-noise-distribution/` (one subfolder per
component, each with its own README).

Decisions (user):

- Clean dark = `NI_11_08_2026/DC_no_power` (reactor off). `DC_justshutdown` is not a dark
  (full of decay gammas).
- Gammas from both shutter-closed sets: NI_03_07 `closed_shutter_DC_with_beam` and
  NI_12_08 `DC_with_power`. Position from the OB centre counts (all 60 s): NI_03_07
  ≈ 52 ADU net = **far**, August ≈ 184 ADU net (×3.5) = **close**.
- No test of other exposure times; `t` in `Poisson(lam·t)` only scales counts.
- The `*_dupplicated` folders are byte-identical copies; never used.

| # | Component | Model | Result |
|---|---|---|---|
| 02 | Dark | per-pixel offset + Normal(0, σ(x,y)), σ ≈ 2.5 ADU | passes (histogram, white noise) |
| 03 | Gammas | N ~ Poisson(rate) real spot cut-outs incl. a 2 px rim, uniform positions; far 14.5 k, close 5.5 k spots/frame, same spot shape/brightness | passes: brightness histogram, total gamma ADU (2 %), halo, column bleed; merging gives ~12 % fewer separate / ~20 % more bright spots |
| 01 | Open beam, per pixel | dark + c(x,y)·Poisson(lam(x,y)) + gammas, ~0.5–1 % per-frame beam fluctuation | per-pixel histogram and variance pass; spatial correlation fails (kept for comparison) |
| 01b | Open beam, splash | neutrons ~ Poisson(rate(x,y)), brightness v(x,y)·Gamma(k, θ), spread by a measured PSF, then photo-electron shot noise c_w·Poisson(E/c_w) | **passes**: spectrum, autocorrelation, 1×1 and 4×4 histograms; binned variance 4–7 % low at 4×4–8×8 |

Main findings:

- Variance per pixel follows the beam shape only with a **position-dependent slope**
  c(x,y) (1.05 centre → 0.73 edge, radial around the chip centre, likely vignetting).
- Gammas are a large part of the OB noise at the far position. Their dim rims must be
  masked when measuring neutron noise (otherwise c is ~10 % too high).
- Gamma spots bleed into neighbours: a faint ~1 px halo (~1.3 ADU) below the detection
  threshold, and at the far position a slight elongation along columns. Both kept by
  storing each cut-out with a 2 px rim; read noise is not added again under pasted
  spots. Spot positions are not clustered.
- Neutron noise = **two stages**: splashes (PSF effective area ~36 px, correlation over
  ~5 px) + white photo-electron noise (0.31 ADU per e⁻, 31 % of the variance). Same
  camera constant, PSF and splash brightness (~20 ADU, ~65 e⁻ per neutron) at both
  positions; only the rate changes (2.4 vs 8.1 neutrons/pixel/60 s at the centre).
  The brightness shape k is weakly constrained (any k ≥ 1 fits); k = 4 shared.

### Step 2: forward model T(x,y) → (noisy, clean), far position — done 2026-11-27

Code and results: `forward_model/` (README there).

    T_blur = G(σ_g(z)) ∗ T,  σ_g(z) = √(1.05² + (0.354·z[cm])²) px   (from the tilted Cd sheet)
    noisy  = Σ_10 [ gain · splash neutrons(T_blur · beam) + dark + gammas ]
    clean  = 10 · ( p ∗ (T_blur · beam) + dark offset )

- Extra blur beyond the splash PSF: ~1 px at contact (intrinsic, together with the
  splash PSF), + geometric blur growing with the object distance z.
- L/D ≈ 280 in the Gaussian-σ convention = **≈ 70 in the full-width (4σ) convention**
  of `LoverD.py`, inside the user's real-life 60–80.
- Beam: smoothed OB mean (clean); real pixel gain pattern (~1.3 %) only in the noisy image.
- Checks: no bias except the gammas (+37 ADU per 10-frame sum, everywhere); synthetic
  vs real 10 × 60 s open beam match (sd 33.6 vs 33.5 ADU, correlation, tails, spectrum).
- Gammas bias the naive noisy normalization: T 0.12 → 0.186, 0.70 → 0.738, 1 → 1.027.
- Speed: 0.2 s per 256² object+OB pair.

### Step 3: validation gate — noise passes (2026-11-27)

Code and results: `validation/` (README there). Real reference T used as the object,
same frames simulated, identical pipeline.

- Noise of 10 × 60 s sums matches at every T level (Cd sheet: sd 18.7/18.4 ADU at
  T 0.11, 28.7/28.4 at 0.70, 33.4/33.2 at 1.0, real/sim), incl. noise spectrum, gamma
  tails and the gamma bias of the naive normalization (T 0.11 → 0.20 in both).
- **Sample scatter halo** under strong absorbers (ε ≈ 4 %, λ ≈ 43 px): not seen in the
  open beam, so it belongs to the sample. True T under Cd = 0.109 → F_FAST = 0.11.
- Open: how to treat scatter in training (section 3); PE step thicknesses to test the
  fast fraction; PE region with T ≈ 0.92 reads 1.3 % high in the simulation (small).

### Step 4: object library

Transmission from thickness × attenuation, in **two energy groups** (the 2 mm Cd sheet
plateaus at T ≈ 0.12: thermal neutrons are absorbed, the epithermal/fast part of the
LWR-like spectrum passes):

    T = (1 − f_fast)·exp(−Σ μ_th·t) + f_fast·exp(−Σ μ_fast·t),   f_fast ≈ 0.11

- Thermal absorbers (Cd-, B-, Gd-like): large μ_th, ~0 μ_fast → floor at ~0.11.
- Hydrogenous (PE, water): also attenuate the fast group → can go below 0.11.
- Weak absorbers (Al): small μ in both.
- Shapes: discs and squares of many sizes (in mm, 0.1 mm/px), slightly tilted; strip
  groups whose spacing shrinks step by step (line-pair groups, like the PSI test
  pattern); a Siemens-star–like pattern; all tilted by small random angles.
- **Siemens star** (`objects.py`: `siemens_star`, `real_star`). Real CROCUS star,
  measured on 15 April 2026 (Eljen): 30 mm square plate, star disc 20 mm diameter,
  centred, tilted ~4°; plate T ≈ 0.73, disc ≈ 0.84 = half open / half plate, so the
  star is cut into the plate. **Spoke count not resolved** in any neutron image
  (128 used as placeholder; user to provide the datasheet). Training: random stars,
  16–128 spokes, radius 3–15 mm, optional plate, random material. Evaluation: the real
  star replica; with many spokes the clean target is a grey disc, so it also tests
  that the net does not invent spokes.
- Object distance z: 0–8 cm, **weighted towards contact** (e.g. half the objects at
  z = 0, the rest uniform in 0–8 cm).

### Step 5: exposure map ("how long to irradiate to see a feature")

With the validated forward model, compute for each feature size × contrast (ΔT) ×
background T the exposure needed to see it:

- detectability d′ of a feature against the measured noise (correlated splash noise
  via the NPS, + dark and gamma noise that grow with the number of frames);
- the exposure where d′ reaches a threshold (e.g. 5, Rose criterion), checked by
  simulation;
- where blur (PSF + geometric) and not noise limits: beyond that exposure, more beam
  time does not reveal finer features;
- frame length trade-off: fewer long frames (less read noise) vs more short frames
  (better gamma rejection).

Output: a chart / lookup of required exposure per feature size and contrast. After
training, redo it with the denoiser to give its gain in beam time.

### Step 6: train and evaluate

Workflow (user): noisy OB → denoise; noisy object → denoise; normalize
T = (obj − DC)/(OB − DC); compare with the clean T and with the noisy normalization.

- One net on **raw** images (input: sum of 10 × 60 s frames, dark offset removed,
  one global scale); the OB is just an image with T = 1, so the same net denoises both.
- Target: **fully clean** (no noise, no gammas, no gain pattern) but **blurred** as a
  noise-free detector records it; no deconvolution.
- Loss: L2 on (output − clean) / clean OB, i.e. in transmission units, so dark regions
  (low counts) weigh as much as bright ones.
- Training pairs: synthetic object and synthetic OB from the same beam map, so the
  normalization can be checked end to end on every sample.
- Patches (e.g. 256²) cut from **full 2048² simulated frames, anywhere on the chip**:
  beam centre, beam fall-off, the edge of the beam field and the dark region outside
  it (dark + gammas only). The net is convolutional and is applied to full 2048² frames.
- Evaluate in T: bias (mean T per region), noise, edge width, line-pair contrast,
  against **both** baselines: naive noisy normalization (gammas in) and the user's
  median-over-frames pipeline.
- R6 architecture. Same validation/test protocol and metrics as n2nni (ncmse, bias,
  edge FWHM, PSI line-pair contrast, 5σ outliers).
- Check that the model does not invent strips in flat areas.
- Check that the blur is kept: edge width of the output = edge width of the clean
  target, separately per object distance z (no sharpening or softening at any z).
- Deblurring is **not** part of this model. If wanted, it is a separate later step with
  the known PSF and σ_g(z) (classical deconvolution or a second net given z), applied
  after denoising.
- Baseline to beat: R6 (VAL ncmse 1.44e-4; PSI 60 s edge 10.75 px; g2 0.013, g3 0.029).

## 3. Decisions

| Decision | Choice | Status |
|---|---|---|
| Gammas and noise | Only in the noisy input; the target is fully clean | decided |
| Target blur | Blurred as a noise-free detector records it; no deconvolution | decided |
| Exposure | 10 frames × 60 s per image (object and OB alike) | decided |
| Raw or normalized images | Raw: one net denoises object and OB; normalize after; loss and evaluation in T units | decided |
| Position | Far (NI_03_07) first; close later as a test of generalisation | decided |
| Object distance z | 0–8 cm, weighted towards z = 0 | decided |
| Intrinsic resolution | As measured: splash PSF + ~1 px extra blur at contact | decided |
| Lowest T | Two-group model, f_fast ≈ 0.11 (true T under Cd after removing the scatter halo) | decided; PE thicknesses needed to verify |
| Sample scatter (smooth halo near absorbers) | Random mild halo in both noisy and clean (signal); physical scatter model later, after the second-distance water measurement (user) | decided for now |
| Baseline for comparison | Both: naive sum (gammas in) and the median-over-frames pipeline | decided |
| Pixel gain pattern (~1.3 %) | Noisy image only; cancels in the normalization | decided (default) |
| Reader and manifest | Own small loader (`common.py`) | decided |
| Raw data copy | This repo's `data_ni_crocus` | decided |

## 4. Next action

See `report/report.md`, section 7 (issues and ways to improve). Waiting for: PE step
thicknesses, water cell thicknesses / second distance, Siemens star datasheet.
