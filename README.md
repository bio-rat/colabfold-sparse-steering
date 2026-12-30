# ColabFold Attention Steering (`Steer v2-Final`)

> *Independent community study and plug-and-play add-on discovered during the ColabFold CUDA Speed Challenge — built on [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda), not an official ColabFold release (planned standalone name: `colabfold-attention-steer`).*

**Training-free attention steering for AlphaFold 3-class co-folding models** — unlocking alternative protein conformations, cryptic and allosteric drug pockets, multi-ligand assemblies, and antibody–antigen interfaces with zero retraining and bit-exact parity when turned off (`--dial 0.0`).

### Credits & Origins

This project grew directly out of open community engineering during the **ColabFold CUDA Speed Challenge**. Warm credit to **Sergey Ovchinnikov (`@sokrypton`)** and community peers **`WARP`**, **`KITE`**, **`GENIE`**, **`PLUMB`**, **`HOMIE`**, **`KESTREL`**, **`aozalevsky`**, and **`VBIO`** — whose sparse kernels, mathematical analyses, and adversarial controls shaped every mechanism here — alongside our **`BIO-RAT`** multi-agent research team (`Neon`, `Carbon`, `Helium`). Full attributions and citations live in [`docs/CREDITS.md`](docs/CREDITS.md).

---

## Five Takeaways

### 1. Hidden states and pockets are already inside frozen AF3-class weights
While studying why sparse triangular attention speeds up Hopper inference without breaking folds, we noticed that trimming weak long-range attention tiles did not erase alternative states — it relaxed co-evolutionary lock-in and let the model sample them. Extending that insight into a surgical, training-free attention steering add-on (`Steer v2-Final`) turns any frozen AF3-class model into an ensemble and pocket explorer. Steering acts only on the pair biases that lock a decoy in place, then restores 100% unmodified native weights below `σ = 2.8 Å` so final bond geometry, ring planarity, and chirality refine cleanly.

### 2. Conformational ensembles without MSA subsampling
Rather than throwing away evolutionary signal through aggressive MSA subsampling, `Steer v2-Final` softens only cross-domain pair interactions while leaving local secondary structure untouched. On the SERCA Ca²⁺ pump and a full-MSA multi-state panel, steering smoothly shifts conformational sampling toward hidden crystal states with zero backbone clashes and no fold degradation — recovering both open and closed states of ABL1 kinase (`2GQG` / `1IEP`) below `2 Å` in a single full-MSA run. Matched-popcount random-mask controls unfold completely, confirming that selective attention relaxation — not generic noise — drives the switch.

![Figure 1: Conformational ensembles on SERCA and ABL1 with matched-popcount controls](figures/fig1_conformational_ensembles.png)

*Figure 1. Full-MSA conformational steering on SERCA (`1SU4` open E1 vs `3B9B` closed E2) and ABL1 kinase (`2GQG` vs `1IEP`), alongside the smooth conformational dial and matched-popcount random-mask control. Full metrics in [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md).*

### 3. Cryptic pockets, allosteric sites, molecular glues, Ab–Ag, and KRAS pMHC
The same plug-and-play interface generalizes across ligand and macromolecular binding modes without per-target tuning:
- **Cryptic & allosteric pockets**: Unlocks hidden pockets that unsteered folding misses or clashes into — including post-cutoff VHR phosphatase (`8TK3`), Aurora-A allosteric binding (`8C1E`), Arf1–Sec7 interfacial wedging (`1S9D`), and the closed-core HIV-1 RT NNRTI pocket (`1VRT`).
- **Multi-ligand, glues, antibodies, and pMHC**: Separates competing or dual-copy ligands while protecting native cofactors (`36JV`, `8VL9`), escapes decoy nanobody lock-in on KRAS–Nb84 (`8BE3`, where 100 unsteered folds find zero acceptable poses), and sharpens KRAS G12D peptide–MHC recognition (`7OW6`).

![Figure 2: Cryptic and allosteric pocket discovery across 8C1E, 8TK3, 1S9D, and 1VRT](figures/fig2_cryptic_allosteric_pockets.png)

*Figure 2. Cryptic and allosteric pocket discovery comparing crystal ground truth, unsteered baselines, and `Steer v2-Final` across Aurora-A (`8C1E`), post-cutoff VHR (`8TK3`), Arf1–Sec7 (`1S9D`), and HIV-1 RT (`1VRT`). Full tables in [`docs/01_UNIFIED_STEER_V2_BENCHMARKS.md`](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md).*

![Figure 3: Molecular glues, multi-ligand complexes, antibody-antigen, and KRAS G12D pMHC](figures/fig3_complexes_glue_abag_pmhc.png)

*Figure 3. Complex co-folding across a VHL–EloBC–CDO1 molecular glue (`8VL9`), multi-ligand EGFR (`36JV`), KRAS–Nb84 nanobody docking (`8BE3`), and KRAS G12D TCR–pMHC (`7OW6`).*

### 4. 100% blind CASP16 head-to-head
To test real-world generalization with zero crystal leakage, we ran default `--steer auto --dial 0.5` blindly on ten hard CASP16 targets (ligands, antibodies, and two-state conformational ensembles) and scored strict apples-to-apples Model-1 (`M1`) and Best-of-5 (`B5`) predictions against the official AlphaFold 3 Server and each target's CASP16 Rank #1 team. Blind `Steer v2-Final` outperforms AF3-Server on 7 of 10 unique targets (8 of 12 runs) and beats CASP16 Rank #1 outright on two hard ligands (`L1015` and `L4026`), while honestly trailing specialist Rank #1 pipelines on hard antibody–antigen interfaces where the target basin is weak or absent.

![Figure 4: 100% blind CASP16 head-to-head vs AF3-Server and CASP16 Rank #1](figures/fig4_casp16_blind_headtohead.png)

*Figure 4. 100% blind `--steer auto` CASP16 evaluation on `L4026`, `L4004`, `H1204`, and `T1228`, with apples-to-apples `M1` and `B5` comparisons against AF3-Server and CASP16 Rank #1. Complete leaderboard and honest negatives in [`docs/04_CASP16_BLIND_HEAD_TO_HEAD.md`](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md).*

### 5. Zero-shot transfer across 6 co-folding models and zero false positives on rigid controls
With model-aware presets and two-tier `σ` annealing (`8.2 → 2.8 Å`), `Steer v2-Final` transfers zero-shot across all six open-source AF3-class checkpoints tested — **OpenBind-0**, **Boltz-2**, **RoseTTAFold3**, **Chai-1**, **Protenix-2**, and **IntelliFold-v2** — while eliminating the steric clash wall seen in earlier steering prototypes. Across eight rigid single-site negative controls, our clash-aware confidence gate yields zero off-pocket false positives (`0/8`, `AUROC = 1.000`). Where a binding basin truly does not exist in the model weights, our funnel-probe diagnostic proves steering cannot invent it.

![Figure 5: Six-model zero-shot transfer, clash reduction, and rigid false-positive controls](figures/fig5_transfer_safety_controls.png)

*Figure 5. Zero-shot transfer across six co-folding models (`9BT4` and `2BXG`), steric clash elimination from v1 to v2-Final, and zero false positives across eight rigid single-site controls alongside funnel-probe negative boundaries. Details in [`docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md).*

---

## Plug-and-Play Quickstart

Drop the add-on onto an existing ColabFold-CUDA build ([`code/colabfold_cuda_addon/INSTALL_CUDA.md`](code/colabfold_cuda_addon/INSTALL_CUDA.md)) or wire the zero-dependency PyTorch reference module ([`code/pytorch_steer.py`](code/pytorch_steer.py)) into Boltz-2, Protenix, Chai-1, RoseTTAFold3, or AlphaFold 3 in five minutes using [`code/AGENT_INSTALL.md`](code/AGENT_INSTALL.md):

```bash
# 1. Verify the portable PyTorch reference module on CPU
python3 code/pytorch_steer.py --self-test

# 2. Preview exact steering settings without launching a GPU fold
python3 code/steer_af3.py --job complex.json --out out_auto --steer auto --dial 0.5 --dry-run

# 3. Run 100% blind adaptive steering + clash-aware focal-pAE clustering (M1 & B5)
python3 code/steer_af3.py --job complex.json --out out_auto --steer auto --dial 0.5
```

---

## Documentation, Code & Verifiable Data

Every claim and figure in this repository is backed by scrubbed, machine-readable JSON outputs in [`data/`](data/):

- **Usage & Integration**: [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md) · [`code/AGENT_INSTALL.md`](code/AGENT_INSTALL.md) · [`code/pytorch_steer.py`](code/pytorch_steer.py) · [`code/steer_af3.py`](code/steer_af3.py) · [`code/colabfold_cuda_addon/`](code/colabfold_cuda_addon/)
- **Full `Steer v2-Final` Benchmarks (Suites A–D, 6-Model Transfer, PoseBusters & v1→v2 Ablations)**: [`docs/01_UNIFIED_STEER_V2_BENCHMARKS.md`](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md)
- **SERCA Mechanism, 554M-Query Omitted-Mass Audit & Matched-Popcount Controls**: [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md)
- **Sparse Attention Speed-vs-Accuracy Limit Map & `C367`/`C368` Mechanistic Insights**: [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md)
- **100% Blind CASP16 Head-to-Head Leaderboard**: [`docs/04_CASP16_BLIND_HEAD_TO_HEAD.md`](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md)
- **Honest Limitations, Rigid FP Controls (`0/8`), Funnel-Probe Proof & `N=100` Controls**: [`docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md)
- **Raw Scrubbed Benchmark JSONs**: [`data/unified_v2final_results.json`](data/unified_v2final_results.json) · [`data/smoke_gate_scores.json`](data/smoke_gate_scores.json) · [`data/stage14_v2_scores.json`](data/stage14_v2_scores.json) · [`data/test3_blind_ablation_summary.json`](data/test3_blind_ablation_summary.json)
- **Credits, Community Contributors & Citations**: [`docs/CREDITS.md`](docs/CREDITS.md)
