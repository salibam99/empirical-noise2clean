# Step 5: exposure map

`exposure_map.py`: exposure needed to detect a disc of diameter D and contrast ΔT on a
background T_b (object distance z), far position, beam centre. Ideal observer
(prewhitened matched filter) with the measured splash noise spectrum + read noise,
OB at the same exposure, blur = splash PSF + σ_g(z), gammas assumed removed;
threshold d′ = 5. d′² grows linearly with the number of frames. A Monte-Carlo check
with the full splash simulation confirms d′ (4.2–5.2 for a predicted 5.0).

Output: `figures/exposure_map.png`, `figures/mtf.png`, `output/exposure_map.txt`.
Table and discussion: `report/report.md`, section 5.
