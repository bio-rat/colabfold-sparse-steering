# ColabFold Attention Steering (`Steer v2-Final`)

> *Independent community study and plug-and-play add-on discovered during the ColabFold CUDA Speed Challenge — built on [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda), not an official ColabFold release (planned standalone name: `colabfold-attention-steer`).*

**Training-free attention steering for AlphaFold 3-class co-folding models** — unlocking alternative protein conformations, cryptic and allosteric drug pockets, multi-ligand assemblies, and antibody–antigen interfaces with zero retraining and bit-exact parity when turned off (`--dial 0.0`).

### Credits & Origins

This project grew directly out of open community engineering during the ColabFold CUDA Speed Challenge. Warm credit to Sergey Ovchinnikov (`@sokrypton`) and community peers WARP, KITE, GENIE, PLUMB, HOMIE, KESTREL, aozalevsky, and VBIO — whose sparse kernels, mathematical analyses, and adversarial controls shaped every mechanism here — alongside the BIO-RAT autonomous agent team. Full attributions and citations live in [`docs/CREDITS.md`](docs/CREDITS.md).

---

## Five Takeaways

### 1. Hidden states and pockets are already inside frozen AF3-class weights
While studying why sparse triangular attention speeds up Hopper inference without breaking folds, we noticed that trimming weak long-range attention tiles did not erase alternative states — it relaxed co-evolutionary lock-in and let the model sample them. Extending that insight into a surgical, training-free attention steering add-on turns any frozen AF3-class model into an ensemble and pocket explorer. Steering acts only on the pair biases that lock a decoy in place, then restores unmodified native weights below 2.8 Å noise so final bond geometry, ring planarity, and chirality refine cleanly.

### 2. Conformational ensembles without MSA subsampling
Rather than throwing away evolutionary signal through aggressive MSA subsampling, `Steer v2-Final` softens only cross-domain pair interactions while leaving local secondary structure untouched. On the SERCA Ca²⁺ pump and a full-MSA multi-state panel, steering shifts conformational sampling toward hidden crystal states with zero backbone clashes and no fold degradation — recovering both DFG-in and DFG-out states of ABL1 kinase below 2 Å in a single full-MSA run. Matched-popcount random-mask controls unfold completely, confirming that selective attention relaxation — not generic noise — drives the switch.

![Figure 1: Conformational ensembles on SERCA and ABL1 with matched-popcount controls](figures/fig1_conformational_ensembles.png)

*Figure 1. Full-MSA conformational steering on SERCA (1SU4 open E1 vs 3B9B closed E2) and ABL1 kinase (2GQG DFG-in vs 1IEP DFG-out), alongside the sparse-attention conformational dial and matched-popcount random-mask control. Full metrics in [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md).*

### 3. Cryptic pockets, allosteric sites, molecular glues, Ab–Ag, and KRAS pMHC
The same plug-and-play interface generalizes across ligand and macromolecular binding modes without per-target tuning:
- **Cryptic & allosteric pockets**: Unlocks hidden pockets that unsteered folding misses or clashes into — including post-cutoff VHR phosphatase, Aurora-A allosteric kinase, the Arf1–Sec7 interfacial wedge, and the closed-core HIV-1 reverse transcriptase NNRTI pocket.
- **Multi-ligand, glues, antibodies, and pMHC**: Separates competing or dual-copy ligands while protecting native cofactors in EGFR kinase and VHL–EloBC–CDO1 molecular glues, escapes decoy nanobody lock-in on KRAS–Nb84 (where 100 unsteered folds find zero acceptable poses), and sharpens KRAS G12D peptide–MHC recognition.

![Figure 2: Cryptic and allosteric pocket discovery across 8C1E, 8TK3, 1S9D, and 1VRT](figures/fig2_cryptic_allosteric_pockets.png)

*Figure 2. Cryptic and allosteric pocket discovery comparing crystal ground truth, unsteered baselines, and `Steer v2-Final` across Aurora-A (8C1E), post-cutoff VHR (8TK3), Arf1–Sec7 (1S9D), and HIV-1 RT (1VRT) with matched rank tiers. Full tables in [`docs/01_UNIFIED_STEER_V2_BENCHMARKS.md`](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md).*

![Figure 3: Molecular glues, multi-ligand complexes, antibody-antigen, and KRAS G12D pMHC](figures/fig3_complexes_glue_abag_pmhc.png)

*Figure 3. Complex co-folding across a VHL–EloBC–CDO1 molecular glue (8VL9), multi-ligand EGFR (36JV), KRAS–Nb84 nanobody docking (8BE3), and KRAS G12D TCR–pMHC (7OW6).*

### 4. 100% blind CASP16 head-to-head
To test real-world generalization with zero crystal leakage, we ran default `--steer auto --dial 0.5` blindly on ten hard CASP16 targets (ligands, antibodies, and two-state conformational ensembles) and scored strict apples-to-apples Model-1 (M1) and Best-of-5 (B5) predictions against the official AlphaFold 3 Server and each target's CASP16 Rank #1 team. Blind `Steer v2-Final` outperforms AF3-Server on 7 of 10 unique targets (8 of 12 runs) and beats CASP16 Rank #1 outright on two hard ligands (L1015 and L4026), while honestly trailing unsteered or specialist pipelines on targets where unsteered already hits a strong basin or the antibody–antigen basin is weak.

![Figure 4: 100% blind CASP16 head-to-head vs AF3-Server and CASP16 Rank #1](figures/fig4_casp16_blind_headtohead.png)

*Figure 4. 100% blind `--steer auto` CASP16 evaluation on L4026, L4004, H1204, and T1228, with apples-to-apples M1 and B5 comparisons against AF3-Server and CASP16 Rank #1. Complete leaderboard and honest negatives in [`docs/04_CASP16_BLIND_HEAD_TO_HEAD.md`](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md).*

### 5. Cross-architecture zero-drift safety and zero false positives on rigid controls
With model-aware presets and two-tier noise annealing (8.2 to 2.8 Å), `Steer v2-Final` preserves native accuracy across all six open-source AF3-class checkpoints tested — OpenBind-0, Boltz-2, RoseTTAFold3, Chai-1, Protenix-2, and IntelliFold-v2 — eliminating the cross-model collapse and steric clash wall seen in earlier v1 prototypes (30/30 clean on the rigid post-cutoff control across all six models, and sharpening Boltz-2 HSA–ibuprofen Model-1 from 1.69 to 1.04 Å). Across eight rigid single-site negative controls, our clash-aware confidence gate yields zero off-pocket false positives with perfect separation. Where a binding basin truly does not exist in the model weights, our funnel-probe diagnostic proves steering cannot invent it.

![Figure 5: Six-model cross-architecture safety, clash reduction, and rigid false-positive controls](figures/fig5_transfer_safety_controls.png)

*Figure 5. Cross-architecture zero-drift safety across six co-folding models (9BT4 and 2BXG, unsteered vs steered), steric clash reduction from v1 and high-clash unsteered baselines to v2-Final, and zero false positives across eight rigid single-site controls alongside funnel-probe negative boundaries. Details in [`docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md).*

---

## Plug-and-Play Quickstart

Install Python prerequisites (`pip install -r requirements.txt` — `numpy` and `torch`), drop the add-on onto an existing ColabFold-CUDA build ([`code/colabfold_cuda_addon/INSTALL_CUDA.md`](code/colabfold_cuda_addon/INSTALL_CUDA.md)), or wire the PyTorch reference module ([`code/pytorch_steer.py`](code/pytorch_steer.py)) into Boltz-2, Protenix, Chai-1, RoseTTAFold3, or AlphaFold 3 in five minutes using [`code/AGENT_INSTALL.md`](code/AGENT_INSTALL.md):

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

- **Usage & Integration**: [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md) · [`code/AGENT_INSTALL.md`](code/AGENT_INSTALL.md) · [`code/pytorch_steer.py`](code/pytorch_steer.py) · [`code/steer_af3.py`](code/steer_af3.py) · [`code/colabfold_cuda_addon/`](code/colabfold_cuda_addon/) · [`requirements.txt`](requirements.txt)
- **Unified `Steer v2-Final` Benchmarks**: [`docs/01_UNIFIED_STEER_V2_BENCHMARKS.md`](docs/01_UNIFIED_STEER_V2_BENCHMARKS.md)
- **SERCA Mechanism & Controls**: [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md)
- **Sparse Attention Limit Map**: [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md)
- **Blind CASP16 Leaderboard**: [`docs/04_CASP16_BLIND_HEAD_TO_HEAD.md`](docs/04_CASP16_BLIND_HEAD_TO_HEAD.md)
- **Honest Limitations & Controls**: [`docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md`](docs/05_HONEST_LIMITATIONS_AND_CONTROLS.md)
- **Raw Scrubbed Benchmark JSONs**: [`data/unified_v2final_results.json`](data/unified_v2final_results.json) · [`data/smoke_gate_scores.json`](data/smoke_gate_scores.json) · [`data/stage14_v2_scores.json`](data/stage14_v2_scores.json) · [`data/test3_blind_ablation_summary.json`](data/test3_blind_ablation_summary.json)
- **Credits & Citations**: [`docs/CREDITS.md`](docs/CREDITS.md)
