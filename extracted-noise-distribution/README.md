# Extracted noise distributions (Step 1)

One subfolder per noise component, each with `measure.py` (reads real frames, makes
figures), `model.py` (a `sample(...)` function) and a `README.md` with the results.
Figures go to `figures/`, fitted arrays to `output/` (not committed).

Run from the repo root with the `n2nni-env` environment, in this order (each step uses the
outputs of the ones before):

    python extracted-noise-distribution/02_dark_current/measure.py
    python extracted-noise-distribution/03_dc_with_beam_gamma/measure.py
    python extracted-noise-distribution/03_dc_with_beam_gamma/check_correlation.py   (check only)
    python extracted-noise-distribution/01_open_beam/measure.py
    python extracted-noise-distribution/01b_neutron_splash/measure.py

| Folder | Data | Model | Result |
|---|---|---|---|
| `02_dark_current` | NI_11_08 `DC_no_power` | per-pixel offset + Gaussian, σ ≈ 2.5 ADU | passes |
| `03_dc_with_beam_gamma` | far: NI_03_07 `closed_shutter_DC_with_beam`; close: NI_12_08 `DC_with_power` | Poisson number of real spot cut-outs (+2 px rim: halo and column bleed), uniform positions | passes: rate, size, brightness, halo, column bias (`check_correlation.py`) |
| `01_open_beam` | far: NI_03_07 `OB`; close: NI_12_08 `OB_vacuum` | dark + c(x,y)·Poisson(lam(x,y)) + gammas | per-pixel histogram and variance pass; spatial correlation fails |
| `01b_neutron_splash` | same OB stacks | neutron splashes (PSF ~36 px², Gamma brightness) + photo-electron shot noise (0.31 ADU/e⁻) | passes: spectrum, correlation, histograms, binned variance (within 4–7 %) |

Synthetic OB frame (use this one):

    frame = splash neutron signal(01b) + dark and gammas(03 sample_with_dark)

`sample_with_dark` adds read noise only where no gamma cut-out was pasted (the
cut-outs carry real read noise).

The per-pixel model of 01 is kept for comparison; it has no spatial correlation.

Do not use the `*_dupplicated` folders (byte-identical copies) or `DC_justshutdown`
as a dark (full of decay gammas).
