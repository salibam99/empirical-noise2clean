# empirical-noise2clean

Denoising low-flux neutron radiographs from the CROCUS reactor with a network trained only on
**synthetic** image pairs. The noise in those pairs is **measured** from our own CROCUS data.

## What we do

1. **Measure the noise** (`extracted-noise-distribution/`). The sources come from dark frames,
   shutter-closed frames and open-beam frames:
   - camera offset and read noise;
   - gamma spots, kept as a library of real cut-outs;
   - neutron "splashes" (~36 px each), with photo-electron noise;
   - the pixel gain pattern.
2. **Simulate** (`forward_model/`, `objects.py`). A transmission map T becomes a noisy
   10 × 60 s image plus its clean, blurred target. Objects: discs, plates, line pairs,
   Siemens stars and materials in a two-group model; object distance 0–8 cm.
3. **Validate** (`validation/`). Simulated noise matches real CROCUS images at every T level
   (noise level, spectrum, gamma tails, bias). Water scatter is analysed, but not modelled yet.
4. **Exposure map** (`exposure_map/`). Estimates how long to irradiate to see a feature of a
   given size and contrast.
5. **Train and evaluate** (`training/`).
   - Data: 16 000 synthetic pairs.
   - Network: a small dilated CNN (R6, 333 k parameters).
   - Usage: the same net denoises the object and the open beam; T = obj / OB afterwards.

## Results (far position, 10 × 60 s input)

- About **6× lower noise per pixel** than the median-over-frames pipeline.
- Bias below 0.01 in T, and edge width kept.
- The net also works at the close position, which it was never trained on.
- Beam-time saving vs the median pipeline: **≈ 4× for 1.6 mm structures, ≈ 15× for 0.4 mm,
  ≈ 40× per pixel**.
- Limits:
  - strips finer than ~1 mm pitch lose contrast;
  - textured samples look smooth;
  - scatter is not physical yet.

## Where to look

- **Full write-up:** `report/report.md` (section 7 lists the issues and the next steps).
- **Slides:** `presentation/noise2clean_crocus.pptx`, with a PDF copy next to it.
  Rebuild with `presentation/make_figures.py` and `make_deck.py`.

Raw data (`data_ni_crocus/`), images, arrays and weights are not in git.
