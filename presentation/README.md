# Presentation (group meeting, ~20 min, 16 slides)

    python presentation/make_figures.py    # figures -> presentation/output/figures, numbers -> output/stats.json
    python presentation/make_deck.py       # -> presentation/output/noise2clean_crocus.pptx

Needs `python-pptx`. Uses the outputs of `training/evaluate_real.py`, the trained
`training/output/run/best.pt`, the validation set and the Step 1 splash summary.

- **Image style:** every image is grey scale with black = 0 and white = 1, never stretched. Axes are in mm (0.1 mm/px).
- **Builds:** click-by-click fade-ins. Slide 6 adds the noise sources one per click.
- **Speaker notes:** every slide has them.

Output is in `output/` (gitignored).
