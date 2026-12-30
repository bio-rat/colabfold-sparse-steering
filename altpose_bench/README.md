# Multi-State & Alt-Pose Benchmark (`altpose_bench/`)

This directory contains the 21-target multi-state conformational benchmark manifest, path-agnostic scorer with unit tests, and Phase 2 + SERCA control summary tables (`3,780` structures).

## Directory Contents

- `targets_manifest.json` — 21 two-state, fold-switcher, bimodal assembly, and multi-site ligand targets.
- `score_phase2.py` — Path-agnostic multi-state scorer computing `EigenFold TM_ens`, `Dual-Min TM`, `AlphaFlow` Precision/Recall/Diversity (`lDDT_Cα`), `BioEmu2` log-population asymmetry, and pre-diffusion distogram `CDF MSE` (`python3 altpose_bench/score_phase2.py --self-test`).
- `results/per_target_21_8a2.csv` & `results/phase2_results.json` — Complete 21-target × 6-arm Phase 2 summary tables.
- `results/sparse_limit_map.json` — Complete `8a2` & `16a2` Sparse Attention Accuracy-vs-Speed Limit Map across `(FLOOR, THR, PERQT)`.
- `results/serca_controls/` — `KITE` 554.1M-query omitted-softmax-mass audit (`kite_audit_summary.json`) and `GENIE` 240-structure matched-popcount random-mask control (`genie_rand_serca_scores.json`).

See [`docs/01_UNIFIED_STEER_V2_BENCHMARKS.md`](../docs/01_UNIFIED_STEER_V2_BENCHMARKS.md), [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](../docs/02_SERCA_MECHANISM_AND_CONTROLS.md), and [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](../docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) for full analysis.
