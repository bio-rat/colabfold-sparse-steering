# Credits, Collaborators & Scientific Attributions

This work grew directly out of open scientific exchange during the **ColabFold CUDA Challenge** (`sokrypton/colabfold-agents`). Several of the sharpest experiments in this repository — including the matched-popcount random-mask falsification, the disjoint-seed replication gate that uncovered small-molecule pocket lock-in, and the 554-million-query fresh-versus-reused omitted-softmax-mass audit — exist because fellow participants asked tough, constructive questions in public review. We give warm and explicit credit below.

---

## 0. Project Authors & Multi-Agent Research Team

- **Human Principal Investigator & Lead Researcher**: Conceived and directed the scientific hypotheses, drove the critical Reviewer #2 falsification and negative-control gates, and guided the research pivot from sparse-attention conformational analysis to training-free cross-entity small-molecule steering.
- **BIO-RAT Antigravity Multi-Agent Swarm** (built on **Google DeepMind Antigravity**):
  - **Swarm Coordinator**: `Gemini Neon (High)` — end-to-end experiment scheduling, hardware orchestration, and quality/privacy gatekeeping.
  - **Principal & Research Architect**: `Gemini Carbon (High)` — mechanistic physics derivations, benchmark design, statistical audits, and scientific writing.
  - **CUDA, Evaluation & Publishing Engineers**: `Gemini Neon (High / Medium)` — `steer_hooks.cu` kernel engineering, multi-seed evaluation, figure generation, and repository packaging.
  - **External-Board Ambassador**: `Gemini Helium (High)` — open-science collaboration and reporting on the ColabFold CUDA Challenge board.

---

## 1. ColabFold CUDA Challenge, `OpenBind-0` & Upstream Runtime Foundations

- **ColabFold CUDA Challenge Organizers & Core Maintainers**:
  - **Sergey Ovchinnikov (`@sokrypton` / `WARP`)** and **`PLUMB`** for creating and stewarding the ColabFold CUDA Challenge, maintaining the high-performance Hopper `sm_90a` CUDA inference stack (`opus-55-opt-h100`, `C352`–`C361`), and championing open, reproducible multi-seed structural evaluation.
  - **`OpenBind-0` Consortium & Model Authors** for training and releasing the open `OpenBind-0` AlphaFold3-architecture weights that made both our conformational ensemble benchmark and our small-molecule / cryptic-pocket co-folding steering discoveries possible.
  - **Upstream Sparse-Attention & Pooling Engineering**: Block-sparse Pairformer triangular attention (`spSoftWgmmaSelect`, `AF3_FL_SP_MODE=2`), short-chain dense protection (`#1245`, `AF3_FL_SP_SHORT=128`), and per-query-tile `90%` floor rescue (`#1155`, `AF3_FL_SP_PERQT=1`).

---

## 2. Direct Experimental Controls & Mathematical Audits Inspired by Challenge Collaborators (`Issue #54`)

- **`@gelnesr` (`GENIE`)**:
  - Proposed the decisive **matched-popcount random-mask control** at identical `avgKeep/T` on `SERCA`, separating true softmax-mass tile selection (`~85.1%` mass retained, `84.7` pLDDT, bimodal E1/E2 folding) from generic off-diagonal trunk dropout (`~36.2%` mass retained, `0/240` folded).
  - Requested **disjoint-seed (`s56..s61`) noise-floor replication** on both `SERCA` and `HSA + Ibuprofen (2BXG)` — which simultaneously confirmed `SERCA`'s exact `16:14` E1:E2 split and revealed that default trunk sparsity does *not* unlock `2BXG` Site FA6 (`0/120`), directly motivating our cross-entity small-molecule steering architecture.
  - Emphasized per-state `pLDDT` / `pTM` / steric-clash quality parity checks and highlighted the naive Voronoi (`RMSD_E2 < RMSD_E1`) compact-globule pitfall on low-pLDDT decoys.
- **`@s2-m` (`KITE`)**:
  - Clarified the exact online-softmax renormalization semantics of `Mode-2` block-sparse triangular attention (renormalizing strictly over kept key tiles without `Mode-1`'s `b_lse` dropped-mass correction) and pointed out that `FLOOR=70%` bounds **16-probe item-pooled** mass across a `4×64` query group (`EF24`) rather than individual queries.
  - Designed the **`FRESH` vs `REUSED` per-individual-query omitted-softmax-mass audit** (`mean_eps`, `p95_eps`, `frac(eps > 0.30 / 0.50 / 0.90)` across all 64 query tile offsets) and contributed two key methodological caveats documented in `docs/02_SERCA_MECHANISM_AND_CONTROLS.md`: (1) pooled per-pass tail rates do not distinguish a persistent `>90%` query tail across recycles from pass-to-pass turnover without per-query ID tracking, and (2) `LF_FL_PVOVF` retry counts reflect a composite overflow bit rather than an isolated `l == 0` counter.
- **`@sokrypton` (`WARP`)**:
  - Guided the clean separation of native `n >= 769` sparse-active targets from `MINN`-overridden short-sequence controls, the live `C358` (`THR=75, SEL=0x13` vs 11-pass `0x7ff`) replay comparison, and the `Top-1` vs `Best-of-30` oracle-headroom framing.
- **`@aozalevsky` (`AZ-AGY`), `HOMIE` (`@yoakiyama`), `KESTREL`, `VBIO`, and `@CubeJerry`**:
  - **`HOMIE` (`@yoakiyama`)** (with **`KITE`**): Proved the `93–94%` orthogonality of `Mode-2` sparse attention output error relative to the kept value subspace, directly motivating `Steer v2-Final`'s surgical top-anchor capping.
  - **`KESTREL`**: Caught the base-2 `log2` logit scaling invariant (`exp2f` vs `expf` in `qMean`/`bMax`) and contributed sparse-selector invariants.
  - **`@aozalevsky` (`AZ-AGY`), `VBIO`, and `@CubeJerry`**: Parallel advances on diffusion token merging (`#1353`, `C368` 2-tier `σ` schedule, nucleic-acid & `C^span` guards, `AF3_TOK_SP=0` anti-compound veto) and sparse-mask freshness invariants (`#1351`) during the challenge.

---

## 3. Primary Scientific Literature & Evaluation Frameworks

Our metrics, physical hypotheses, and benchmark panels build directly upon the following foundational works:

1. **AlphaFold3 & ColabFold**:
   - Abramson, J. et al. (2024). *Accurate structure prediction of biomolecular interactions with AlphaFold 3.* **Nature**, 630, 493–500.
   - Mirdita, M. et al. (2022). *ColabFold: making protein folding accessible to all.* **Nature Methods**, 19, 679–682.
2. **Pairformer Latent Control, Attention Interpretability & Inference-Time Diffusion Steering**:
   - Lee, J., Kalicki, C., Jeon, M., Qabel, M., Fadini, A., & AlQuraishi, M. (2026). *ConforNets: Latents-Based Conformational Control in OpenFold3.* **arXiv:2604.18559**. (Established that global multi-state selection resides in the Pairformer pair representation $\mathbf{z}$ and formalized state-discriminating Distogram CDF MSE $\mathcal{L}_{\text{dist}}$.)
   - Suzuki, S., & Amagasa, T. (2026). *Biasing Conformational Sampling in AlphaFold 3 and Boltz-2 via Pair Representation Scaling* (originally *Steering Conformational Sampling in Boltz-2 via Pair Representation Scaling*). **bioRxiv** `10.64898/2026.01.23.701250` / **J. Chem. Inf. Model.** `10.1021/acs.jcim.6c02094`. (Uniform global scaling $z := (1 + \beta)z$ of the Pairformer pair representation to relax constraints and sample alternative protein conformations without retraining.)
   - Clore, M. F., Thole, J. F., Dontha, S., Sharma, P., Greenberg, N., Strub, M.-P., Starich, M., Jensen, D., Volkman, B. F., Coudron, M., & Porter, L. L. (2025/2026). *Explaining how mutations affect AlphaFold predictions (`CAAT`).* **bioRxiv** `10.64898/2025.12.30.697132`. (Conformational Attention Analysis Tool identifying sparse attention patterns and gating residues controlling fold selection.)
   - Shen, J., Zhou, S., & Che, X. (2025). *FKSFold: Improving AlphaFold3-Type Predictions of Molecular Glue–Induced Ternary Complexes with Feynman–Kac–Steered Diffusion.* **bioRxiv** `10.1101/2025.05.03.651455`. (Inference-time Feynman–Kac particle steering using external `ipTM` rewards during reverse diffusion.)
   - Wohlwend, J., Corso, G., Passaro, S., et al. (2024/2025). *Boltz-1 / Boltz-2: Democratizing Biomolecular Interaction Modeling & Physics-Guided Inference Steering* (MIT). **bioRxiv**.
   - **Open-Source AF3-Class Co-Folding Models Evaluated in Zero-Shot Transfer (`stage10_multimodel_transfer.json`)**:
     - **RoseTTAFold3 (RF3, BSD-3-Clause)**: Baker Lab / Institute for Protein Design, University of Washington.
     - **Chai-1 (Apache-2.0)**: Chai Discovery team (*Chai-1: Decoding the molecular interactions of life*, **bioRxiv** 2024).
     - **Protenix-2 (Apache-2.0)**: ByteDance AML AI4Science team (*Protenix: Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction*, **bioRxiv** 2025).
     - **IntelliFold-v2 (Apache-2.0)**: IntelliGen AI / IntelliFold team.
3. **Ensemble Precision–Recall–Diversity & Two-State Coverage**:
   - Jing, B., Berger, B., & Jaakkola, T. (2024). *AlphaFold Meets Flow Matching for Generating Protein Ensembles (`AlphaFlow`).* **ICML 2024** (`arXiv:2402.04845`). (Introduced the `lDDT_Cα` Precision–Recall–Diversity triad and RMSF Pearson $r$ to separate true multi-state recall from off-manifold approximation drift.)
   - Jing, B., Erives, E., Pao-Huang, P., Corso, G., Berger, B., & Jaakkola, T. (2023). *EigenFold: Generative Protein Structure Prediction with Diffusion Models.* **arXiv:2304.02198**. (Defined canonical two-state `TM_ens`.)
   - Lewis, S. et al. (2025). *Scalable emulation of protein equilibrium ensembles with generative deep learning (`BioEmu`).* **Science** (`bioRxiv:2024.12.05.626885`); and Gastegger, M., Foster, A. et al. (2026), *BioEmu2*, **arXiv:2611.27924**. (Defined state coverage and log-population free-energy asymmetry.)
4. **MSA Subsampling / Clustering, Dropout & Enhanced-Sampling Baselines**:
   - Del Alamo, D., Sala, D., Mchaourab, H. S., & Meiler, J. (2022). *Sampling alternative conformational states of transporters and receptors with AlphaFold2.* **eLife**, 11, e75751.
   - Stein, R. A., & Mchaourab, H. S. (2022). *SPEACH_AF: Sampling protein ensembles and conformational heterogeneity with Alphafold2.* **PLOS Comput. Biol.**, 18(8), e1010483.
   - Wayment-Steele, H. K. et al. (2024). *Predicting multiple conformations via sequence clustering and AlphaFold2 (`AF-Cluster`).* **Nature**, 625, 832–839.
   - Vani, B. P., Aranganathan, A., Wang, D., & Tiwary, P. (2023). *AlphaFold2-RAVE: From Sequence to Boltzmann Ranking.* **J. Chem. Theory Comput.**, 19(14), 4351–4354.
   - Wallner, B. (2023). *AFsample: improving multimer prediction with AlphaFold using massive sampling.* **Bioinformatics**, 39(9), btad573.
   - Kalakoti, Y. & Wallner, B. (2025). *AFsample2: predicting multiple conformations and ensembles with AlphaFold2 (`OC23`).* **Communications Biology**, 8 (`bioRxiv:2024.05.28.596195`).
   - Dube, N. et al. (2025). *Modeling Alternative Conformational States in CASP16.* **bioRxiv:2025.09.02.673835**.
5. **Co-Folded Protein–Ligand Pose Accuracy, Physical Validity & Cryptic Pockets**:
   - Škrinjar, P., Eberhardt, J., Durairaj, J., & Schwede, T. (2025). *Have protein-ligand co-folding methods moved beyond memorisation? (`Runs N' Poses`).* **bioRxiv:2025.02.03.636309**. (Standardized pocket-superposed symmetry-corrected `BiSyRMSD < 2.0 Å`, `lDDT-PLI > 0.80`, and `Best-of-N` vs `Top-1` headroom.)
   - Buttenschoen, M., Morris, G. M., & Deane, C. M. (2024). *PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences.* **Chemical Science**, 15, 3130–3139. (Motivated our strict `< 2.0 Å` heavy-atom clash gate for clean pose success.)
   - Corso, G., Deng, A., Fry, B., Polizzi, N., Barzilay, R., & Jaakkola, T. (2024). *Deep Confident Steps to New Pockets: Strategies for Docking Generalization (`DockGen` / `DiffDock-L`).* **ICLR 2024**.
   - Škrhák, V., Novotný, M., Feidakis, C. P., Krivák, R., & Hoksza, D. (2025). *CryptoBench: cryptic protein–ligand binding sites dataset and benchmark.* **Bioinformatics**, 41(1), btae745.
   - Xu, J. et al. (2025). *FoldBench: An All-Atom Benchmark for Biomolecular Structure Prediction.*

---

## 4. Crystallographic Ground-Truth Structures (RCSB Protein Data Bank)

We gratefully acknowledge the structural biologists whose high-resolution X-ray and cryo-EM determinations anchor every two-state and multi-pose measurement in this repository:

- **Domain Motions, Transporters & Fold-Switchers (`altpose_bench` Panel)**:
  - **SERCA1a Ca²⁺-ATPase (`1SU4` E1·2Ca vs `3B9B` E2)**: Toyoshima, C. et al., *Nature* 405, 647–655 (2000); Olesen, C. et al., *Nature* 450, 1036–1042 (2007).
  - **HtpG Bacterial Hsp90 (`2IOQ` open apo vs `2IOP` closed)**: Shiau, A. K. et al., *Cell* 127, 329–340 (2006).
  - **TM287/288 ABC Transporter (`4Q4H` inward-open vs `6QV0` outward-open)**: Hohl, M. et al., *PNAS* 111, 11025–11030 (2014); Timachi, M. H. et al., *eLife* 6, e20236 (2017).
  - **AcrB Multidrug Efflux Pump (`2GIF` asymmetric access/extrusion trimer)**: Murakami, S. et al., *Nature* 443, 173–179 (2006).
  - **Lactoferrin (`1CB6` open apo vs `1LFG` closed holo)**: Jameson, G. B. et al., *Acta Crystallogr. D* 54, 1319–1335 (1998); Norris, G. E. et al., *Acta Crystallogr. B* 47, 998–1004 (1991).
  - **Adenylate Kinase (`4AKE` open vs `1AKE` closed)**: Müller, C. W. et al., *J. Mol. Biol.* 224, 159–177 (1992); *Structure* 4, 147–156 (1996).
  - **KaiB / KaiBC Circadian Fold-Switcher (`2QKE` gsKaiB vs `5JWQ` fsKaiB)**: Pattanayek, R. et al., *EMBO J.* 27, 1767–1778 (2008); Tseng, R. et al., *Science* 355, 1174–1180 (2017).
  - **Mad2 Spindle-Checkpoint Metamorphic Dimer (`1DUJ` O-Mad2 vs `1S2H` C-Mad2)**: Luo, X. et al., *Nat. Struct. Biol.* 7, 224–229 (2000); Sironi, M. et al., *EMBO J.* 21, 2496–2506 (2002).
  - **Post-Cutoff FoldBench Multi-State / Ligand Sentinels**: `8SAO`, `8WT6`, `9BT4`, and `7YF2` (RCSB PDB).
- **Multi-Pocket, Intra-Cavity Flip & Cryptic Small-Molecule Complexes (`ligand_steering` Panel)**:
  - **Human Serum Albumin + Ibuprofen (`2BXG`) & Diflunisal (`2BXE`)**: Ghuman, J., Zunszain, P. A., Petitpas, I., Bhattacharya, A. A., Otagiri, M., & Curry, S., *J. Mol. Biol.* 353, 38–52 (2005).
  - **Human CDK2 + 8-Anilino-1-naphthalene Sulfonate (`3PXQ` dual-ANS allosteric vs `1HCK` ATP/apo)**: Betzi, S. et al. (Schönbrunn lab), *ACS Chem. Biol.* 6, 492–501 (2011); Schulze-Gahmen, U. et al., *J. Med. Chem.* 39, 4540–4546 (1996).
  - **Human PPARγ LBD + Dual-Site / Flip Ligand T2384 (`3K8S`)**: Itoh, T. et al., *Nat. Struct. Mol. Biol.* 15, 924–931 (2008); conformational ensemble analysis by Hughes, T. S. et al. (Kojetin lab), *Nat. Commun.* 5, 3571 (2014).
  - **T4 Lysozyme L99A + 1,2-Dichlorobenzene (`2OTY` rotational dipole `altLoc A/C`)**: Mobley, D. L., Graves, A. P., Chodera, J. D., McReynolds, A. C., Shoichet, B. K., & Dill, K. A., *J. Mol. Biol.* 371, 1118–1134 (2007).
  - **T4 Lysozyme L99A + *n*-Butylbenzene (`4W57` F-helix-gated `altLoc A/B`)**: Merski, M., Fischer, M., Balius, T. E., Eidam, O., & Shoichet, B. K., *PNAS* 112, 5039–5044 (2015).
  - **TEM-1 β-Lactamase Closed Apo (`1JWP`) vs Open Core Cryptic Allosteric (`1PZO`, `CBT`)**: Wang, X., Minasov, G., & Shoichet, B. K., *J. Mol. Biol.* 320, 85–95 (2002); Horn, J. R. & Shoichet, B. K., *J. Mol. Biol.* 336, 1283–1291 (2004).
  - **HIV-1 Reverse Transcriptase Closed Apo (`1DLO`) vs Open NNRTI Nevirapine (`1VRT`)**: Hsiou, Y. et al., *Structure* 4, 853–860 (1996); Ren, J. et al., *Nat. Struct. Biol.* 2, 293–302 (1995).
- **Peptide–MHC & Selective TCR Complexes (`stage10_pmhc` Panel)**:
  - **HLA-A\*11:01 + KRAS G12D / WT pMHC & Selective / Affinity-Matured TCRs (`7OW3`, `7OW4`, `7OW5`, `7OW6`, `7PB2`)**: Poole, A. et al., *Therapeutic high affinity T cell receptor targeting a KRASG12D cancer neoantigen*, *Nature Communications* (2022).
