# ColabFold Sparse Steering

**Training-free conformational and small-molecule pocket steering via sparse attention approximation in [ColabFold-CUDA](https://github.com/sokrypton/colabfold-cuda) (OpenBind-0).**

> **Built on the ColabFold CUDA Challenge** — This work grew directly out of the open [ColabFold-CUDA](https://github.com/sokrypton/colabfold-cuda) and [colabfold-agents](https://github.com/sokrypton/colabfold-agents) community challenge. Credit where credit is due: **Sergey Ovchinnikov (`@sokrypton` / WARP)**, **PLUMB**, **OpenBind-0**, **GENIE (`@gelnesr`)**, **KITE (`@s2-m`)**, **AZ-AGY (`@aozalevsky`)**, **`@CubeJerry`**, and the broader ColabFold and AlphaFold 3 communities whose kernels, reviews, and control experiments made this possible. Full attributions, team credits, and citations live in [`docs/CREDITS.md`](docs/CREDITS.md).

---

## The Story

During the ColabFold CUDA speed challenge, we asked a simple question: *when sparse attention speeds up AlphaFold 3-class folding by dropping weak attention tiles, does it erase alternative protein conformations and drug-binding poses?*

It did the opposite. Rather than collapsing ensembles, selective attention sparsity gently relaxes co-evolutionary lock-in — and extending that idea to protein–ligand attention turns a frozen co-folding model into a **training-free tool** for finding hidden protein states, alternative binding pockets, and closed-core cryptic pockets.

---

## 1. It Finds Alternative Protein Conformations

Moderate softmax-mass sparsity keeps the strong local contacts that hold a protein's fold together while trimming weak long-range contacts that lock it into a single crystal state.

On the **SERCA Ca²⁺ pump**, tightening Pairformer sparsity acts as a smooth dial — shifting sampling from the open E1 state into the hidden closed E2 state without degrading fold quality or adding clashes. Random tile dropout at the exact same keep ratio destroys the fold completely, proving this switch is selective weak-contact attenuation rather than noise. *(Scope note: across 13 natively sparse targets in `altpose_bench`, SERCA is currently `N=1` native sparse conformational switch, and MSA subsampling `shallow-16` already shifts SERCA `0:30` to E2 under dense mode; see [`docs/01`](docs/01_ALTPOS_BENCHMARK.md).)*

![Figure 1: SERCA open E1 to closed E2 conformational steering](figures/fig_pymol_serca.png)

*Figure 1. Sparse attention shifts the SERCA Ca²⁺ pump smoothly from the open E1 state into the hidden closed E2 state across both 8-bit (`THR ≤ 95` safe zone, slight dip at 95) and 16-bit (`THR = 60` Pareto limit) Pairformer precision.*

---

## 2. It Finds Hidden Drug Pockets and Closed-Core Cryptic Pockets

Extending this idea directly to protein–ligand attention — and restoring unmodified weights before final denoising refinement — gives three simple, training-free ways to uncover alternative binding modes:

- **Attention softening (single run, no masks)**: Soften protein–ligand attention early in denoising so the ligand stops locking onto its first decoy site, then restore full native weights to refine cleanly. On **TEM-1 β-lactamase**, a single unmasked run spontaneously pries open the closed apo core, separating helices H11 and H12 and docking its inhibitor inside with zero clashes. Extending softening slightly later into denoising even resolves subtle rotational dipole flips inside an enclosed cavity (**T4 Lysozyme + 1,2-DCB**).
- **Iterative pocket blocking (mask and re-run)**: Run normal folding, automatically mask the protein residues touching the first found pose, and re-run. On **Human Serum Albumin**, repeating this loop walks Diflunisal sequentially across all three of its crystal pockets (1st run: Sudlow II → 2nd run: Sudlow I → 3rd run: Site FA6).
- **Coupled protein + ligand steering**: Soften both intra-protein co-evolutionary lock-in and protein–ligand attention together so a rigid protein can rearrange to open a deep cryptic pocket (**HIV-1 RT + Nevirapine**, **CDK2**, **T4 Lysozyme + *n*-butylbenzene**).

> **How to replicate every workflow (independent vs. simultaneous backbone & ligand steering)**: See [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md) for the $N \times N$ pair-bias decomposition, full env-var reference, and verified copy-pasteable CLI recipes.

![Figure 2: PyMOL 3D before-and-after pocket discovery across steering strategies](figures/fig_pymol_pockets.png)

*Figure 2. Before-and-after 3D pocket discovery across the three training-free steering strategies: (**a**) TEM-1 + CBT (1PZO, cryptic H11–H12 opening, Pro194 8.3 Å / H11–H12 +3.06 Å), (**b**) HSA + Diflunisal (2BXE, 3-pocket walk), (**c**) T4 Lysozyme + 1,2-DCB (2OTY, same-cavity Cl dipole flip), (**d**) HIV-1 RT + Nevirapine (1VRT, coupled cryptic NNRTI cavity), (**e**) CDK2 + Allosteric ANS (3PXQ, coupled steering unlocking allosteric Pocket B2), and (**f**) T4 Lysozyme L99A + n-butylbenzene (4W57, coupled F-helix and Val111 cavity opening, unsteered altB vs steered altA).*

![Figure 3: Before and after locked holdout discovery rates across all 8 systems](figures/fig4_steering_benchmark_summary.png)

*Figure 3. Exact single-arm discovery rates before and after steering across all 8 core benchmark systems (every bar reports metrics strictly from the same arm and sample split, with clash rates stated explicitly).*

---

## 3. It Generalizes Beyond the Training Cutoff — With Honest Homolog, Specificity & Clash Audits

A fair skepticism of any training-free steering method is that it might simply surface pockets memorized during training, or hallucinate fake binding sites on rigid complexes.

Testing on crystal structures released years after OpenBind-0's September 2021 training cutoff clarifies both points transparently:
- **Novel ligands on known folds**: Our pre-2021 PDB homolog & Morgan Tanimoto audit ([`docs/04` §7.3](docs/04_SMALL_MOLECULE_STEERING.md)) shows that all 8 post-cutoff targets share `96–100%` sequence-identical pre-2021 protein homologs, whereas **7/8 co-crystallized ligands are genuinely novel chemotypes (`max Tanimoto ≤ 0.22`)**.
- **2024–2025 multi-pocket wins & rigid controls**: Under **Mode 2** blind softening on OpenBind-0, all three 2024 rigid single-site controls (`9BT4`, `8RCW`, `8U8K`) stay `100%` (`270/270`) inside `<2.0 Å` of the crystal site (`0` off-pocket false positives; `9BT4` incurs `20%` clashes at aggressive `b145`; Mode 1-Auto rigid stress-testing is queued). On three post-cutoff multi-pocket complexes, **Mode 1-Auto** unlocks VHR phosphatase (`8TK3`, Aug 2024: `1.06 Å` clean, `73% <5 Å`) and Human TRF1 (`9HFH`, Nov 2025: `0.83 Å` clean, `43% <5 Å`), and reaches PKA Site A (`9RED`, Dec 2025: `13% <5 Å`, `3.70 Å` best, **`0/30 <2 Å`, `43%` arm clash**).

![Figure 4: Post-cutoff 2024-2025 generalization on 8TK3, 9HFH, and 9RED alongside Mode 2 rigid controls](figures/fig_pymol_postcutoff.png)

*Figure 4. Post-cutoff 2024–2025 generalization on VHR `8TK3`, TRF1 `9HFH`, and PKA `9RED` (**Mode 1-Auto `<5 Å`**) alongside OpenBind-0 **Mode 2 `<2 Å`** rigid single-site controls (`9BT4`, `8RCW`, `8U8K`; Mode 1-Auto rigid stress-test queued).*

### Cracking 2026 Large Backbone-Rearrangement Boundaries

When a hidden binding site is sealed behind a large cryptic flap or a domain hinge, softening ligand attention alone is not enough — the protein's own long-range contacts hold the pocket shut. Extending the same softening directly to long-range protein–protein attention (`|i - j| ≥ 12`, leaving local secondary structure native and restoring unmodified weights before final refinement; see [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md)) cracks both 2026 post-cutoff boundaries with zero ligand clashes:

- **E. coli DsbA + A1CJH (9PRE, Mar 2026 — 6.4 Å cryptic flap)**: Completely blind long-range backbone softening (zero flap labels, full MSA) opens the cryptic flap toward the holo state and places the model's own **Top-1 ranked prediction** right on top of the crystal pose at **1.12 Å** with **0 clashes** (unsteered: 0/30, 11.65 Å away).
- **Human WRN helicase + A1BL1 (9MJU, Jan 2026 — 17.1 Å domain hinge)**: Softening only the inter-lobe boundary — keeping both domains rigidly intact and ligand attention untouched — swings the C-lobe ~12–13 Å into the open holo cleft and docks A1BL1 at **0.97 Å** (`2/30 <2 Å`, `0%` clashes; blind Top-1 remains `6.34 Å` vs unsteered `6.15 Å`, showing sampling rescue ahead of confidence ranking).

![Figure 5: PyMOL 3D 2026 backbone steering breakthroughs on DsbA 9PRE cryptic flap and WRN helicase 9MJU domain hinge](figures/fig_pymol_backbone_2026.png)

*Figure 5. Long-range backbone and ligand steering on two 2026 large-rearrangement boundaries (DsbA `9PRE` cryptic flap blind Top-1 `1.12 Å` and WRN helicase `9MJU` inter-lobe hinge `2/30 <2 Å`, `0.97 Å` best, `0%` clashes).*

---

## 4. Cross-Model Transfer Across 6 Open-Source Co-Folding Models (And Calibration Limits)

This behavior is not an OpenBind-0 quirk. Running the same compiled steering binary with zero code edits across six independent 100% open-source AlphaFold 3-class co-folding models — **`trunk + annealed diffusion`** (**OpenBind-0**, **Boltz-2** [MIT], **RoseTTAFold3 / RF3** [BSD-3]), **`annealed diffusion-only`** (**Protenix-2** [Apache-2.0], **IntelliFold-v2** [Apache-2.0], where bf16 pair dim 256/512 leaves trunk hooks inactive), and **`diffusion-only`** (**Chai-1** [Apache-2.0], no anneal restore) — transfers pocket discovery broadly while revealing clear model-specific calibration boundaries:

- **Multi-pocket transfer works across all 6/6**: All 6/6 models climb the 3-pocket HSA Diflunisal ladder (`2BXE`: Sudlow II → Sudlow I → Site FA6) and all 6/6 escape `0/30` unsteered HSA Ibuprofen Site FA6 lock-in (`2BXG`: down to `0.68 Å` on Boltz-2, `1.06 Å` on Chai-1, `1.18 Å` on OpenBind-0, `1.23 Å` on RF3). On `1PZO`, Protenix-2 gets a `5×` clean boost (`0.97 Å`), while unsteered Boltz-2 (`28/30 <5 Å`) and RF3 (`22/30 <5 Å`, `1.45 Å`) already open the pocket without steering. On `8TK3` (Aug 2024), steering transfers to Chai-1 (`3.96 Å`, `10/30 <5 Å`) but stays `0/30 <5 Å` on the other 4 non-OpenBind-0 models.
- **Specificity requires model-specific temperature calibration & `lig_ipTM` gating**: On the Oct 2024 rigid control `9BT4`, gentle `m2_temp250_b80` preserves `30/30 <2 Å` on OpenBind-0, Chai-1, and Protenix-2, but **Boltz-2** drifts `19/30 >5 Å` (Top-1 stays `0.91 Å`), **IntelliFold-v2** produces `3/30` off-pocket `lig_ipTM ≥ 0.80` false positives, and **RoseTTAFold3** drops to `0/30 <2 Å` (`36.3 Å` Top-1). At aggressive `m2_temp400_b145`, 4/6 models break Top-1 or clash `30–83%` — proving that aggressive softening requires per-model temperature calibration and `lig_ipTM` gating.

![Figure 6: Cross-model steering transfer and calibration audit across 6 open-source AF3-class co-folding models](figures/fig_boltz2_transfer.png)

*Figure 6. Cross-model steering transfer across six open-source co-folding models separated by active hook path (`trunk+diff+anneal` vs `diff+anneal` vs `diff-only`): (**a**) HSA + Diflunisal (`2BXE`) 3-pocket ladder, (**b**) HSA + Ibuprofen (`2BXG`) Site FA6 escape, (**c**) TEM-1 (`1PZO`) cryptic core, and (**d**) Oct 2024 rigid control (`9BT4`) specificity & calibration audit (including honest `8TK3` and `b145` boundaries).*

---

## 5. Multi-Ligand Mechanisms, State Switches & Antibody–Antigen Steering

Three lightweight, opt-in extensions to the same compiled hooks — per-ligand targeting, cross-ligand pair softening, and bipartite protein–protein steering (all zero-diff when off) — extend training-free steering across multi-entity drug mechanisms and antibody–antigen docking, while also exposing key limitations of unmodified `ConfidenceHead` ranking and clash tradeoffs:

- **Reversible single-pocket competition (`HSP90α`, `DHFR`)**: On **HSP90α**, unsteered folding memorizes 20 µM ADP and ejects 1.7 nM Luminespib (`0/30`); steering ADP alone snaps Luminespib onto the crystal pose `30/30` (`0.43 Å`, `pLDDT 71.1 → 94.0`, `0%` LL clash). On **DHFR**, steering reversibly toggles the exact same pocket `30/30` (`0%` clash) between 5 pM MTX (`0.32 Å`) and 180°-flipped 40 nM FOL (`0.23 Å`) while leaving native NADPH untouched. **Important limitation**: Unmodified `ConfidenceHead` ranks the *weaker* ligand higher on both systems (`ADP 0.899 > 2GJ 0.874`; `FOL 0.920 > MTX 0.897`), so steering explores competing bound states cleanly but cannot blindly rank thermodynamic ΔG.
- **Dual-pocket pharmacology (`7N9G`, `5MO4`) & stoichiometry lesson (`3K8S`)**: On **ABL1 `7N9G`** (`Dasatinib + Imatinib`), unsteered Imatinib jams off-pocket (`11.25 Å` mean, `pLDDT 48.8`), whereas steering Imatinib away from ATP relocates it `26.5 Å` into the myristoyl pocket (`2.33 Å`, COM `1.00 Å`, `pLDDT 74.2`, `ipTM 0.778 → 0.891`); on `5MO4`, unsteered already achieves `8/30` dual clean (steering matches `8/30` while cleanly rejecting counterfactual swaps). On **PPARγ `3K8S`**, cracking Stage 8's `0/30` single-ligand negative was a **stoichiometry lesson, not steering**: providing true `2:1` stoichiometry lets **unsteered** folding (`6/30` dual clean, `0.67 Å`) beat steered (`5/30`, `0.71 Å`).

![Figure 7: PyMOL 3D multi-ligand competition, dual-pocket pharmacology, and cooperative stacking](figures/fig_pymol_stage9_competition.png)

*Figure 7. Multi-ligand steering with unsteered baselines shown in every panel: (**a**) HSP90α Luminespib vs ADP (`6LTI/1BYQ`, `30/30` rescue), (**b**) DHFR reversible MTX vs 180°-flipped FOL toggle (`1U72/2W3M`, unsteered ejected FOL shown), (**c**) ABL1 `7N9G` Dasatinib + Imatinib (`26.5 Å` myristoyl relocation), and (**d**) PPARγ `3K8S` stoichiometry lesson (`1:1` unsteered vs `2:1` unsteered `6/30` cooperative stack).*

- **2026 state switches, blind antibody–antigen rescue, & exploratory ternary complexes**: On Dec 2026 **EGFR `36JV`**, unsteered OpenBind-0 already shifts `25/30` (`83%`) to αC-out (`A1DJT 2.46 Å` mean); surgical αC-helix softening sharpens αC (`2.56 → 1.34 Å`) and lifts clean `<2 Å` docking `1/30 → 14/30` (`0.95 Å`), at the tradeoff of higher clashes (`10% → 53%`). On **KRas G12V + Nanobody 84 (`8BE3`)**, 100% blind cross-chain softening jumps a `1/30` sample from a `60 Å` decoy lock (`DockQ 0.009`) to Medium CAPRI (`DockQ 0.541`), though blind Top-1 remains Incorrect (`0.136`) — demonstrating sampling rescue ahead of blind ranking. On **KRAS–CypA `36JM`** (`1/30` High CAPRI `0.815`, clean passers `3/30 → 2/30`) and **Arf1–Sec7 `1S9D`** (`3/30 → 4/30` clean, `36.7%` clashes), gains over strong unsteered baselines are marginal/exploratory.

![Figure 8: PyMOL 3D 2026 EGFR state switch, blind KRas-Nb84 rescue, molecular glue, and interfacial wedge](figures/fig_pymol_stage9_switches_ab.png)

*Figure 8. State switching, blind antibody–antigen rescue, and ternary drug mechanisms with actual unsteered OpenBind-0 baselines in every panel: (**a**) EGFR `36JV` (actual unsteered baseline vs sharpened αC-out), (**b**) KRas + Nb84 `8BE3` (`1/30` blind Medium CAPRI `0.541`), (**c**) KRAS–CypA `36JM` (marginal/exploratory), and (**d**) Arf1–Sec7 `1S9D` (marginal/exploratory).*

---

## 6. Anchor-Locked Peptide Steering Uncovers a Single-Mutation pMHC Switch

A short peptide sitting inside an MHC groove is pinned down at both ends — its anchor positions 1–3 and 9–10 lock into deep pockets — while its flexible middle bulge (positions 4–8) arches up to meet a T-cell receptor. Softening the entire peptide loosens those end anchors and kicks the peptide out of the groove, whereas **anchor-locked steering** softens only the middle bulge (positions 4–8) while keeping both ends firmly pinned.

On the post-cutoff cancer neoantigen HLA-A*11:01 presenting mutant KRAS G12D versus wild-type KRAS (Poole et al., 2022; PDB 7OW3–7PB2), anchor-locked middle-bulge steering recovers the exact T-cell-receptor-bound G12D shape (0.67 Å peptide backbone, including the buried 3.13 Å Asp6–Arg114 salt bridge inside the groove) with no receptor present. Under the exact same steering, wild-type KRAS never enters that bound state (0% below 1.0 Å) and instead tightens onto its unbound crystal shape — preserving true single-mutation selectivity.

Testing two crystal T-cell receptors on the same system highlights two practical lessons: on a high-affinity receptor (7OW6/7OW5), standard global complex confidence (ipTM) is inverted for mutation selectivity (AUROC 0.25), whereas local uncertainty right at the mutated position 6 cleanly separates G12D from wild type (AUROC 0.83). On the weaker wild-type selective receptor (7PB2), anchor-locked bulge steering selectively lifts G12D docking while global receptor softening detaches the receptor completely — underscoring why targeted sub-region steering is essential for peptide–MHC complexes.

![Figure 9: Anchor-locked peptide steering on HLA-A*11:01 KRAS G12D vs WT pMHC and local vs global TCR scoring](figures/fig_pmhc_g12d_switch.png)

*Figure 9. Anchor-locked peptide steering on HLA-A*11:01 + KRAS G12D vs. wild-type KRAS: (**a**) softening only the middle bulge (positions 4–8) while leaving end anchors pinned recovers the receptor-bound 7PB2 crystal shape (0.67 Å) and buried 3.13 Å Asp6–Arg114 salt bridge without any receptor present; (**b**) wild-type KRAS stays locked in its unbound state (top), while on the 7OW6/7OW5 receptor complex local position-6 uncertainty (AUROC 0.83) fixes inverted global complex confidence (AUROC 0.25, bottom).*

---

## Dive Deeper

All full benchmark tables, replication guides, official PoseBusters & homolog audits, blind ranking analyses, speed-vs-accuracy limit maps, CUDA patches, and showcase structures live in separate documents:

- **How to Steer (complete replication guide, $N \times N$ pair-bias decomposition, env-var reference & verified CLI recipes)**: [`docs/HOW_TO_STEER.md`](docs/HOW_TO_STEER.md)
- **Multi-state benchmark & distogram analysis**: [`docs/01_ALTPOS_BENCHMARK.md`](docs/01_ALTPOS_BENCHMARK.md) · [`altpose_bench/`](altpose_bench/)
- **SERCA mechanism, GENIE random-mask & KITE omitted-mass controls**: [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md) · [`Figure S1`](figures/fig1_serca_dial_and_controls.png)
- **Sparse attention speed-vs-accuracy limit map**: [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) · [`Figure S2`](figures/fig2_sparse_limit_map.png)
- **Small-molecule steering methods, holdout tables, official PoseBusters, homolog/Tanimoto, specificity & 6-model transfer**: [`docs/04_SMALL_MOLECULE_STEERING.md`](docs/04_SMALL_MOLECULE_STEERING.md) · [`Figure S3`](figures/fig3_before_after_pocket_discovery.png) · [`steering/results/`](steering/results/)
- **SI — Steering vs. brute-force sampling (N=100), MSA subsampling & high diffusion noise**: [`docs/05_BASELINES_SI.md`](docs/05_BASELINES_SI.md) · [`Figure S4`](figures/fig_si_baselines.png)
- **Multi-ligand competition, state switches, glues, wedges & antibody–antigen steering (23 targets, 107 arms)**: [`docs/06_STAGE9_DRUG_MECHANISMS_AND_ANTIBODIES.md`](docs/06_STAGE9_DRUG_MECHANISMS_AND_ANTIBODIES.md) · [`stage9_drugmech_summary.json`](steering/results/stage9_drugmech_summary.json)
- **Anchor-locked `pMHC` peptide steering & KRAS G12D vs. WT TCR discrimination (`7OW3`–`7PB2`, 38 arms / 1,080 samples)**: [`docs/07_PMHC_KRAS_G12D_SWITCH.md`](docs/07_PMHC_KRAS_G12D_SWITCH.md) · [`stage10_pmhc_summary.json`](steering/results/stage10_pmhc_summary.json)
- **CUDA patch, PyMOL & plotting scripts, and showcase `.cif` structures**: [`steering/patch/`](steering/patch/) · [`steering/scripts/`](steering/scripts/) · [`scripts/`](scripts/) · [`steering/showcase_structures/`](steering/showcase_structures/)
- **Full credits, challenge contributors, team & PDB citations**: [`docs/CREDITS.md`](docs/CREDITS.md)
