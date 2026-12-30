# Supplementary Information: Comparison Against Brute-Force Sampling, MSA Subsampling, and Diffusion Noise

A natural question for any training-free steering method is whether the same hidden pockets can be found simply by spending more sampling compute, subsampling the MSA, or increasing diffusion noise.

We tested all three non-steering baselines directly against our training-free steering on three canonical multi-pocket and cryptic systems (**HSA + Ibuprofen `2BXG`**, **HSA + Diflunisal `2BXE`**, and **TEM-1 β-Lactamase + CBT `1PZO`**) using identical OpenBind-0 weights and scoring gates (`steering/results/stage7_baseline_comparison.json`):

1. **Brute-Force Sampling (`Unsteered N=100`, `3.3×` more folds than our `N=30` runs)**: Fails completely on secondary pockets (`0/100` on `2BXG` Site FA6, `0/100` on `2BXE` Site FA6, `0/100` clean on `2BXE` Sudlow I) and reaches only `1/100` (`1.0%`) clean cryptic opening on `1PZO`.
2. **MSA Subsampling Alone (`shallow-16`, `N=30`, unsteered)**: Improves `1PZO` slightly (`2/30` = `6.7%` clean) but stays at `0/30` clean across all secondary pockets on `2BXG` and `2BXE`.
3. **Elevated Diffusion Noise (`--step-scale=1.0` and `0.75` vs default `1.5`, `N=30`)**: Achieves `0/30` clean across all three targets while causing severe steric clash explosions (`50%–93%` clashes at `step-scale=0.75`).
4. **Training-Free Cross-Entity Steering (Locked Holdout `s56..s61`, `N=30`)**: Unlocks every secondary and cryptic site at `0.80–1.40 Å` clean accuracy (`20×` higher clean discovery on `1PZO` holdout: `6/30 = 20.0%` vs `1/100 = 1.0%`), with low clashes on `2BXG`/`2BXE` R3 (`3.3%–6.7%`) and `1PZO` blind `Mode 2` (`0.0%`), while `1PZO` `diff150_r12` (`20.0%` clean) incurs `26.7%` holdout clashes (`20.0%` discovery) — still substantially lower than high diffusion noise (`50%–93%` clashes at `step-scale=0.75`).

![Figure S4: Comparison of Training-Free Steering Against Brute-Force N=100, MSA Subsampling, and High Diffusion Noise](../figures/fig_si_baselines.png)

*Figure S4. Locked holdout (`s56..s61`, `N=30`) pocket discovery rates (**Panel A**) and protein–ligand steric clash rates (**Panel B**) from the exact same arm, comparing training-free steering against brute-force unsteered sampling (`N=100`), MSA subsampling (`shallow-16`), and elevated diffusion noise (`--step-scale 1.0` and `0.75`).*
