# The Two-Regime Law, Trunk–Confidence Dissociation, and a Blueprint for Next-Generation Folding Models

*Synthesized from 3,752-CIF hard-target forensic autopsies, compute-matched 15-seed post-cutoff benchmarks (`OpenBench-AbAg` `n = 96`, CASP16 private non-PDB pharma ligands `n = 213`), 7-target strictly blind Boss Gauntlet evaluations (`3,739` CIFs), chemoproteomics sustained-exclusion sweeps (`n = 400` CIFs), and cross-architecture validation across 7 independent AF3-tier codebases (`OpenBind-0`, `AlphaFold 3`, `OpenFold3`, `Boltz-2`, `Chai-1`, `Protenix-2`, `IntelliFold-2`, `RoseTTAFold-3`).*

---

## 1. The Core Finding: Massive Trunk–Confidence Dissociation

> [!IMPORTANT]
> **Frozen 48-block Pairformer weights already know far more structural physics than their default rollouts or `ipTM` scores expose.**
> When an AF3-tier model fails on a post-cutoff antibody, protein–RNA interface, autoinhibited holoenzyme, or cryptic pocket, the crystal-accurate native state is frequently **already a locally stable, clash-free fixed-point attractor of the frozen Pairformer** — reachable with **zero weight updates and zero 3D coordinate restraints** via sparse early-recycle 2D logit perturbations ($B \in \mathbb{R}^{N \times N}$).

What looks externally like "missing physics" is driven by **two coupled internal bottlenecks**:

1. **Early-Recycle Winner-Take-All Collapse (`p = 0..3`):** Global docking topology locks during the first 3–4 Pairformer recycles via sequential 2-hop triangle multiplication `TriIn(Z + TriOut(Z))` — *not* inside the 200-step Diffusion Module (where 5 samples from one trunk share **85%–94.5% common-mode variance**). High-capture-radius attractors (orthosteric catalytic clefts, Ig framework patches, paralog templates, intramolecular autoinhibitory latches) capture 100% of unsteered rollouts.
2. **Systematic Confidence-Head Decoy Hallucination (`37 / 40` Hard Target Pools):** Even after steering nudges the Pairformer into the **true native basin** — and $\ge 12\text{–}26$ completely unbiased clean-tail recycles self-sustain it clash-free — the shallow 4-block Confidence Head systematically scores **7–47 Å wrong-site decoys `+0.26` to `+0.47` higher in `ipTM`** than crystal-accurate poses produced by its own trunk:
   - **Enzyme–ligand:** Frozen weights folded a **`0.313 Å` RMSD** native pose at **`ipTM = 0.63`** (rank `#317 / 400`), behind `7.1–9.2 Å` wrong-site decoys at **`ipTM = 0.89–0.91`**.
   - **Post-cutoff Ab–Ag:** Blind repulsion folded a **`0.812` DockQ** native complex at **`ipTM = 0.34`** (before clean-tail refinement), behind a `0.032` DockQ (`33.6 Å` displaced) framework decoy at **`ipTM = 0.81`**.
   - **Hard multimers:** A **`0.781` DockQ** native pose scored **`ipTM = 0.32`**, behind a `0.421` DockQ (`47.1 Å` displaced) decoy at **`ipTM = 0.79`**.
   - Across **40 frozen ranker pools on 8 hard targets**, `DECOY_HIGHER_CONF` fired in **`37 / 40` pools**.

---

## 2. Five Mechanistic Laws of Multistable Pairformer Landscapes

![Two-Regime hard-target gains and easy-target retention](../figures/hard_cases_nature_lean.png)

### Law 1 — The Two-Regime Law (`Regime I` Ergodic vs. `Regime II` Trapped)
- **Regime I (Stochastic Multi-Basin Bifurcation):** Unsteered `T0` already exhibits macro-basin dispersion (`n_macro_basins >= 2`). Here random seeds are ergodic: on 100% post-cutoff `OpenBench-AbAg` (`n = 96`), scaling to 15 unsteered seeds (`75` CIFs) + macro-diversity ranking beats sequential blind basin peeling (`Oracle 0.525 vs. 0.453`, $p = 2.2 \times 10^{-8}$), because blind masks punch holes in a flat landscape and inflate decoy multiple-testing noise.
- **Regime II (Deep Single-Basin Attractor Collapse):** Random seeds are **completely non-ergodic**. Across `213` private non-PDB pharma ligands, scaling unsteered compute **`5×` (`15 → 75` CIFs)** moved `≤ 2 Å` Model-1 accuracy by **`0.00 pp`** (`2/213 = 0.94% → 0.94%`). Only Pairformer attention steering breaks deterministic traps — while preserving `98.1%–103.5%` Best-of-5 accuracy on easy targets.

![Largest paired rescues across biomolecular modalities](../figures/headline_biggest_gaps_nature.png)

### Law 2 — Early Percolation (`p = 0..3`), Mandatory Clean-Tail Relaxation & Capacity Dilution
- **Mandatory zero-bias clean tail (`>= 12–26` recycles):** Positive attraction biases *must* shut off early so genuine fixed points self-sustain under unmodified weights. Holding positive bias to the final recycle feeds off-manifold pair states into Diffusion/Confidence and hallucinates `ipTM = 0.55–0.67` on wrong-epitope decoys (directly caught and prevented on CASP16 `H1215`).
- **Contact-capacity dilution ($C_{\text{cap}} \approx 5 \cdot n_{\text{minor}}$):** Biological clues span dense 2D blocks ($N_A \times N_B \sim 400\text{–}42{,}000$ pairs), whereas physical 3D interfaces occupy sparse manifolds bounded by $C_{\text{cap}}$. Naive mean contact probability diluted locked interfaces to `0.001–0.086` (`16/16 = 100%` false `ABORT_NOISE`), whereas capacity-normalized `mw_cap` + `warmup_hold` achieved **`46/46 = 100%` survival**.

### Law 3 — Why `ipTM` Hallucinates Decoys (On-Policy Familiarity vs. $\Delta G$)
- The Confidence Head is a shallow 4-block Pairformer trained **100% on-policy** on `T0` trajectories, reading `3.8 Å`-binned token distograms and final trunk $Z^{(R)}$ without explicit all-atom H-bond directionality, buried unsatisfied polars, desolvation, or ligand strain.
- Consequently, **`ipTM` measures trunk familiarity, not binding free energy $\Delta G$**. In blind campaigns (`13ha`, `H1215`), pure 3D/local interface physics (`pDockQ2` Spearman $r = +0.700$, `iLIS` $r = +0.690$, `ipSAE` $r = +0.687$ on `13ha`; `pDockQ` $3.2\times$ M1 on perturbed `H1215` Oracle) remained informative where global `ipTM` inverted.

### Law 4 — Repulsion–Attraction Asymmetry & Conjunctive (`AND`) Pair Geometry
- **Negative exclusion preserves the manifold:** Pure repulsion (`-10.0` raw / `-5.0` effective logits) excises a false trap while leaving the remaining `> 65%` surface undistorted (up to a `35%` exposed-surface softmax cliff). Unfiltered positive attraction pulls buried hydrophobic cores (`47–88%` of naive patch pairs have `rSASA < 0.20`), unfolding domains unless clamped (`<= +3.5`) and SASA-attenuated.
- **Strictly `AND` algebra:** Because `TriMul` contracts globally over intermediate index $k$, summing two competing hypotheses $H_1 + H_2$ in a single pass enforces **`H1 AND H2`** (frustrated chimeras), never **`H1 OR H2`**. Disjunctive exploration requires isolated trunk branches.

### Law 5 — "Orthostery Burnout" & Kinetic/Equilibrium Blind Spots
- On deep-MSA human chemoproteomics enzymes (`2,782–14,884` seqs), unsteered models slam non-orthosteric covalent probes straight into catalytic clefts (`1.23–4.30 Å`, `14–56 Å` from the true liganded Cys).
- Even permanent `10 Å` `-10.0` orthosteric exclusion across 6 cumulative rounds (`400` CIFs) — which successfully expels ligands `> 8 Å` from the active site on `6/10` targets — puts **`0 / 400` folds** within `5 Å` of kinetically driven ($k_{\text{inact}}/K_I$) surface nucleophiles when endogenous holo-cofactors and reactivity priors are absent.

---

## 3. Five-Point Blueprint for Next-Generation Folding Models

1. **Off-Policy Counterfactual All-Atom Energy Head:** Put an information bottleneck / stop-gradient on trunk $Z^{(R)}$ and score `< 6 Å` heavy-atom graphs (directional H-bonds, buried unsatisfied polars, clash/enclosure, SASA desolvation, ligand strain, `ipSAE`). Train with **attention-steered counterfactual decoys** from the *exact same sequence/MSA* under a pairwise margin / Plackett–Luce ranking loss against $\Delta\text{DockQ}$ and $\Delta\text{lDDT-PLI}$.
2. **Set-Valued Disjunctive Pairformer (`1 → K` Early Trunk Forking):** Replace `1 trunk × 5–25 redundant diffusion renders` with a pass-0 trunk that forks into $K = 4\text{..}8$ parallel Pairformer particles at `p = 1` (`1` diffusion render per particle), trained with Winner-Take-All structure loss + a repulsive cross-particle contact-map Stein kernel so one forward pass natively represents **`H1 OR H2`**.
3. **Steerable-by-Design Conditioning & Top-$C_{\text{cap}}$ Surface Gates:** Pretrain a native early-recycle (`p = 0..3`, annealed to zero at `p > 3`) Disjunctive Prior Adapter with SASA-gated Top-$C_{\text{cap}}$ normalization on noisy regional patches (`50–80%` false-positive clues, `15 Å` XL-MS/HDX bands, negative masks).
4. **Holo-Cofactor Defaulting & Active-Site MSA Dropout:** Populate canonical endogenous cofactors (`ATP·2Mg²⁺`, `Zn²⁺`, `SAM`, `[4Fe-4S]`) during exogenous ligand training, apply stochastic active-site MSA conservation dropout, and include covalent chemoproteomics / fragment / MD cryptic-pocket ensembles.
5. **Search-Native Multiscale Backbone (`5×–10×` Faster Trunk Search):** Pair a diagonal-protected `4:1 → 2:1 → 1:1` multiscale `Pairmixer` V-cycle (`TriMulOut` + sequential `TriMulIn` + narrow `PairFFN`) with dedicated block-sparse global steering attention every 4th block, `CA`-anchored `Atom-ToMA`, and recycle extrapolation.
