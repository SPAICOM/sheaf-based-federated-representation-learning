"""Seeds of the paper's tables and figures: the one place to extend them.

The ablation / benchmark scripts check that every cell holds exactly these seeds and print them in
their captions. Add the new seeds here once their runs are trained and scored.
"""

PAPER_SEEDS = [42, 43, 44]
SEEDS_TEXT = '/'.join(str(s) for s in PAPER_SEEDS)
