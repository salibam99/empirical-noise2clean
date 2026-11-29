# Step 6: supervised denoiser trained on synthetic pairs

Run from the repo root, in this order:

    python training/make_dataset.py            # 16 000 train + 400 val windows (≈ 10 min on 24 cores, 13 GB)
    python training/train.py --steps 30000     # R6 architecture, GPU ≈ 50 min
    python training/evaluate_synthetic.py      # bias / noise per T level, structure transfer per z
    python training/evaluate_real.py           # real CROCUS images: naive vs median vs net
    python training/make_pair_figures.py       # figures of synthetic pairs (report/images/training_pairs)

| File | Content |
|---|---|
| `make_dataset.py` | 256² windows from the forward model: 15 % open beams, random scenes (objects.py), 35 % with large dark plates / gradients, 40 % with a mild scatter halo (in noisy and clean), z half at contact, 30 % of windows anywhere on the chip |
| `model.py` | R6 `Dilated2d` (64 ch, dilations 1-2-4-8-16-8-4-2-1, 333 k parameters); tiled full-frame `denoise` with 8-fold rot/flip averaging |
| `train.py` | L2 in T units: ((out − clean) / max(clean OB, 0.25))², random rot/flip, Adam + one-cycle, bf16 on GPU |
| `evaluate_synthetic.py` | exact errors on the validation windows |
| `evaluate_real.py` | input = sum of 10 × 60 s frames; reference = gamma-masked mean of the other frames; a second independent 10-frame set gives a reference-free noise estimate ("repeat sd") |

Network units: (ADU − 10 × dark offset) / 514 (514 = 10 × beam centre per 60 s frame, far
position). Object and OB are denoised by the same network, then T = obj / OB.

Results and discussion: `report/report.md`.
