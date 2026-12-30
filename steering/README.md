# Legacy Stage 0–10 Exploratory Archive (`steering/`)

> **Important**: For the current **`Steer v2-Final`** CUDA add-on, CLI wrapper, and post-bugfix unified benchmarks (`S1` exact Kabsch `P@R+t` & `S2` homomer-aware scoring), use [`../code/colabfold_cuda_addon/`](../code/colabfold_cuda_addon/), [`../code/steer_af3.py`](../code/steer_af3.py), and [`../data/unified_v2final_results.json`](../data/unified_v2final_results.json). The stale v1 patch (`patch/colabfold_cuda_steering.patch`) has been removed to prevent accidental conflicts with `Steer v2-Final`.

This directory archives reproducible evaluation scripts, target manifests, historical Stage 0–10 prototype summary JSONs, and `Mol*`/`PyMOL`-ready showcase `.cif` structures.

## Directory Contents

- `scripts/score_ligand_steering.py` — Exact molecular-graph automorphism `BiSyRMSD`, `lDDT-PLI`, steric clash gate, and `Top-1` / `Top-3` cluster medoid scorer (`python3 steering/scripts/score_ligand_steering.py --self-test`).
- `scripts/iterative_pocket_discover.py` — Earlier sequential pocket discovery driver (`Mode 1-Auto`, Rounds 1 → 2 → 3).
- `scripts/prepare_ligand_panel.py` — Reproducible panel builder downloading RCSB PDB crystal references and preparing AF3 v2 JSONs.
- `manifests/ligand_panel_manifest.json` — Complete 8-system, 19-pose crystallographic target manifest.
- `results/` — Archived Stage 0–10 prototype summary JSONs (superseded for `Steer v2-Final` claims by [`../data/unified_v2final_results.json`](../data/unified_v2final_results.json), [`../data/smoke_gate_scores.json`](../data/smoke_gate_scores.json), and [`../data/stage14_v2_scores.json`](../data/stage14_v2_scores.json)).
- `showcase_structures/` — Representative `.cif` structures ready to open directly in Mol* or PyMOL.

## Installing `Steer v2-Final`

Follow [`../code/colabfold_cuda_addon/INSTALL_CUDA.md`](../code/colabfold_cuda_addon/INSTALL_CUDA.md) to drop the current `Steer v2-Final` CUDA hooks into `sokrypton/colabfold-cuda`, or see [`../docs/HOW_TO_STEER.md`](../docs/HOW_TO_STEER.md), [`../docs/01_UNIFIED_STEER_V2_BENCHMARKS.md`](../docs/01_UNIFIED_STEER_V2_BENCHMARKS.md), and [`../docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](../docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md) for usage and verified benchmarks.
