# Training-Free Cross-Entity Steering (`steering/`)

This directory contains the minimal CUDA steering patch against `sokrypton/colabfold-cuda` (`386d0dc1`), reproducible evaluation and pocket-discovery scripts, target manifests, verified Stage 0–10 summary JSONs (including official PoseBusters and pre-2021 homolog/Tanimoto audits), and 25 `Mol*`/`PyMOL`-ready showcase `.cif` structures.

## Directory Contents

- `patch/colabfold_cuda_steering.patch` — Clean unified diff (`af3/src/steer_hooks.h`, `af3/src/steer_hooks.cu`, and minimal host hooks covering ligand, long-range backbone, cross-ligand, and bipartite protein–protein steering). All steering flags default to `OFF` (SHA-256 bit-exact baseline parity).
- `scripts/score_ligand_steering.py` — Exact molecular-graph automorphism `BiSyRMSD`, `lDDT-PLI`, steric clash gate, and `Top-1` / `Top-3` cluster medoid scorer (`python3 steering/scripts/score_ligand_steering.py --self-test`).
- `scripts/iterative_pocket_discover.py` — Zero-prior automated sequential pocket discovery driver (`Mode 1-Auto`, Rounds 1 → 2 → 3).
- `scripts/prepare_ligand_panel.py` — Reproducible panel builder downloading RCSB PDB crystal references and preparing AF3 v2 JSONs.
- `manifests/ligand_panel_manifest.json` — Complete 8-system, 19-pose crystallographic target manifest.
- `results/` — Verified Stage 0–10 summary JSONs (`stage1_serca/` through `stage4_holdout_s56_61/`, `stage5_specificity_summary.json`, `stage6_postcutoff_summary.json`, `stage7_*.json`, `stage8_backbone_steering.json`, `stage9_drugmech_summary.json`, `stage10_multimodel_transfer.json`, `posebusters_official_audit.json`, `postcutoff_homolog_tanimoto_audit.json`).
- `showcase_structures/` — 25 `.cif` structures across Stages 1–9 ready to open directly in Mol* or PyMOL.

## Applying the Patch

```bash
git clone https://github.com/sokrypton/colabfold-cuda.git
cd colabfold-cuda
git checkout 386d0dc1
git apply /path/to/colabfold-sparse-steering/steering/patch/colabfold_cuda_steering.patch
bash build.sh af3
```

See [`docs/HOW_TO_STEER.md`](../docs/HOW_TO_STEER.md) for the complete replication guide, env-var reference, and verified CLI recipes, and [`docs/04_SMALL_MOLECULE_STEERING.md`](../docs/04_SMALL_MOLECULE_STEERING.md) / [`docs/06_STAGE9_DRUG_MECHANISMS_AND_ANTIBODIES.md`](../docs/06_STAGE9_DRUG_MECHANISMS_AND_ANTIBODIES.md) for full benchmarks.
