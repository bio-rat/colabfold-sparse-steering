---
name: af3-attention-steering
description: >-
  Guide and closed-loop runbook for AI agents steering AlphaFold3-tier
  biomolecular co-folding models (OpenBind-0, OpenFold3, Boltz-2, Protenix,
  ESMFold2.1) at inference time with zero extra weights. Use when unsteered
  co-folding (`T0`) fails, gets trapped in an orthosteric pocket ("orthostery
  burnout"), produces low-confidence or non-physiological interfaces, misses
  an allosteric or cryptic site, or needs sequence/literature-guided folding
  without peeking at ground-truth structures.
---

# AF3-Tier Attention Steering (Toolbelt v2 Closed-Loop Skill)

Steer AlphaFold3-class co-folding models (`openbind0`, `openfold3`, `boltz2`,
`protenix2`, `esmfold2`, `rosettafold3`, `chai1`, `intellifold2`) at inference
time by injecting a sparse 2D Pairformer triangle-attention logit bias
$B \in \mathbb{R}^{N \times N}$ — **zero extra weights, zero retraining, zero
coordinate restraints**.

All workflows share one persisted session (`code/autosteer/session.py` via
`code/steer_af3.py`), one compact `<380`-token telemetry contract
(`steer_diagnostics.json`), and one biophysical adjudication engine
(`adjudicate`).

Read references only as needed:
- [references/knobs_and_thermostat.md](references/knobs_and_thermostat.md) —
  complete CLI reference, `release_mode` (`adaptive` vs. `warmup_hold`),
  `mw_cap` thermostat, `why.code` causal table, and adjudication scoring.
- [references/biology_priors.md](references/biology_priors.md) —
  symbolic bio-selectors, permanent exclusions, and per-category playbooks.

---

## Two-Regime Closed-Loop Agent Protocol

### Step 1 — Initialize `T0`, Probe Biology & Gather Public Literature
Always fold an unsteered `T0` baseline first (`3` seeds × `5` samples = `15`
models), then run `probe-bio` and `search-lit`. Production runs are unrestricted
by default; add `--blind-eval --exclude-ids <IDS> --cutoff-date <YYYY-MM-DD>`
only when running blind benchmark evaluations.

```bash
python3 code/steer_af3.py init --job target.json --out run_dir --seeds 42,43,44 --samples 5
python3 code/steer_af3.py probe-bio --out run_dir --online
python3 code/steer_af3.py search-lit --out run_dir --query "<protein/family binding site mutagenesis>"
```

This creates `session_state.json`, computes role-assembled `T0` SASA, rigid
components (never merging focal and partner roles), biophysical flags, regime
classification (`biology_dossier.json`), and `steer_diagnostics.json`.

### Step 2 — Branch by Diagnosed `regime`
Inspect `regime`, `leaderboard` (`M1`, `T0`, `ipsae`), `space.unvisited_patches`,
and `next_actions` in `steer_diagnostics.json`:

| Diagnosed `regime` | Physical Signature | Primary Toolbelt Action |
| :--- | :--- | :--- |
| **`SOLVED`** | High unbiased interface confidence (`iptm_f >= 0.80`, `pae_f <= 3.0`, clash-free) **and** zero biophysical violation | **Stop.** Run `adjudicate` to verify physics and finalize. Do not over-steer. |
| **Regime I — Stochastic Bifurcation** | Multi-basin `T0` dispersion (`n_macro_basins >= 2` or broad seed variance); model already knows the basin but under-samples it | Expand unsteered seeds first: `steer_af3.py expand-t0 --out run_dir --seeds 45-52 --samples 5`, then `adjudicate`. |
| **Regime II — Deterministic Attractor Lock** | Collapsed `T0` trapped in a single wrong pocket, orthosteric cleft, framework/TM/propeptide decoy, or weak basin | Pin permanent physical exclusions (`exclude-region`) + test isolated biological `hypotheses` (`steer-hypotheses` / `step`) or map gravity wells (`scan-basins`) & probe MSA/release sensitivity (`scan-knobs`). |
| **Low-MSA Orphan** | Missing or shallow MSA (`N_eff < 16`) with flat `T0` interface confidence | Run PCA octant surface scan (`scan-basins --surface-scan pca_octants`) and recruit orthogonal models (`cross-model --probe` / `--import-model`). |

### Step 3 — Surgical Steering, Basin Mapping & Knob Sensitivity

#### A. Pin Permanent Physical Exclusions & Branch Competing Hypotheses
List mutually exclusive biological hypotheses under `hypotheses: [H1, H2, ...]`.
Exclusions using `framework(...)`, `tm_belt(...)`, `signal_peptide(...)`, or
`propeptide(...)` default to `permanent: true` and persist automatically into
Stage-2 `refine`, `self_refine`, and `adjudicate` (`pinned_excl.fp16`):

```yaml
round_tag: r1_bio_branch
provenance: "Sequence motifs, conserved surface patches, and pre-existing functional literature"
exclude:
  - {select: 'pocket_of("t0_m1", radius=10.0)', weight: -10.0}
  - {select: 'signal_peptide("A")'}
  - {select: 'propeptide("A")'}
hypotheses:
  - id: H1_cofactor_cleft
    attract: [{between: ["focal", 'cofactor_shell("ZN", radius=8.0)'], peak: 2.8}]
  - id: H2_conserved_loop
    attract: [{between: ["focal", 'conserved_patches("A", top_k=1)'], peak: 2.5}]
thermostat: {scout_samples: 1, scout_recycles: 3, refine_samples: 5, refine_recycles: 32}
```

```bash
python3 code/steer_af3.py steer-hypotheses --out run_dir --spec r1.yaml --dry-run
python3 code/steer_af3.py steer-hypotheses --out run_dir --spec r1.yaml
```

**Release-mode automation & zero-loss scouts:**
- Broad regional priors (`n_pos > 150`) automatically select `release_mode: warmup_hold`
  (bias only on passes `0:hold_passes`, followed by `>= 18` clean zero-bias tail
  recycles, avoiding rectangular-block `ABORT_NOISE`).
- Narrow priors (`0 < n_pos <= 150`) use `release_mode: adaptive` (`ADAPT_RELEASE=1`),
  with automatic 1-seed `warmup_hold` (`hold_passes=4, recycles=24`) fallback on
  `ABORT_NOISE` or `SNAPBACK`, and every clash-free novel scout is registered as
  `scout_<id>` in `basin_cifs`.

#### B. Map Basins & Probe Knob Sensitivity
```bash
# Scoped basin peeling with permanent exclusions pinned:
python3 code/steer_af3.py scan-basins --out run_dir --rounds 3 --exclude 'tm_belt("A")'

# Orphan-MSA / homomer PCA octant surface scan (symmetric C2 + antiparallel):
python3 code/steer_af3.py scan-basins --out run_dir --rounds 4 --surface-scan pca_octants

# Fast micro-probe sensitivity scan (auto-validates shallow-MSA winners on FULL MSA):
python3 code/steer_af3.py scan-knobs --out run_dir --basin scout_H2_conserved_loop \
  --msa-depths full,64,32 --release-modes adaptive,warmup_hold:4,warmup_hold:8
```

#### C. Single-Action Surgical Tools & Cross-Model Consensus
```bash
python3 code/steer_af3.py exclude-region --out run_dir --select 'framework("H","L")' --weight -10.0
python3 code/steer_af3.py steer-conformation --out run_dir --dial 0.6 --domains A:1-140,A:141-290
python3 code/steer_af3.py cross-model --out run_dir --probe --import-model boltz2=/path/to/boltz_preds
```

### Step 4 — Read Causal Telemetry (`why.code`) and Iterate
Act deterministically on each branch's `why.code` in `steer_diagnostics.json`:
- **`VALIDATED_BY_UNBIASED_TRUNK`:** Genuine unbiased basin (geometrically retained vs. seed). Lock Top-1 with `refine` (`seeds=61,62,63`, or `--release-mode warmup_hold --hold-passes 6 --exclude <trap>`).
- **`RECAPTURED_BY_T0` / `DRIFTED_OFF_SEED`:** Refined structure snapped back to `T0` or drifted off the seeded basin (`rmsd_vs_seed > 2*r_macro` and contact Jaccard `< 0.35`). Retry `refine --release-mode warmup_hold --hold-passes 6` with an optional warmup-only `--exclude` (auto-zeroed during the `>= 12` clean tail recycles).
- **`RECAPTURED_BY_MASKED_TRAP`:** `T0` cleft recaptured the binder upon release. Retry pure negative exclusion with `sustained: true` (`exclude-region --sustained`).
- **`LATERAL_CLEFT_SLIDE`:** Binder slid 5–10 Å laterally inside `T0`'s cleft. Widen `pocket_of("t0_m1", radius=10.0)`.
- **`HIJACKED_BY_UNMASKED_BASIN`:** Trunk jumped to an unmasked site `> 10 Å` away (`new_patch`). Promote `new_patch` as a fresh hypothesis.
- **`OVER_MASKED_TIEBREAK`:** Cumulative exclusions exceeded `35%` exposed surface. Reset mask and narrow to biological priors.
- **`BURIED_MOTIF`:** Attracted polymer residues buried in `T0` (`rel_sasa < 0.18`). Target adjacent exposed loops, `pocket_patches`, or `distance_band`.
- **`RIGID_MSA_LOCK`:** Unmasked contacts pinned at `m_alt_max > 0.75`. Probe shallower MSA via `scan-knobs` (`msa_max_seqs: 64` or `32`), then validate winners on full MSA.
- **`INCOMPATIBLE_CONJUNCTIVE_PRIORS`:** Split `attract` clauses into isolated `hypotheses: [H1, H2]`.
- **`DIFFUSION_DRIFT` / `WEAK_FORCED_CONTACT`:** Reject confirmation bias; pivot to `space.unvisited_patches`.

### Step 5 — Multi-Seed Refinement & Final Physics Adjudication
Confirm top contenders across matched seeds and run `adjudicate` (combining
trunk consensus, multi-seed-aware EVT, interface-specific `ipSAE` + `iLIS` /
`pDockQ`, PB-lite geometry checks, permanent exclusion-violation demotion, and
cross-model consensus):

```bash
python3 code/steer_af3.py refine --out run_dir --basins H2_conserved_loop --seeds 61,62,63 --samples 5 \
  --release-mode auto --hold-passes 6
python3 code/steer_af3.py adjudicate --out run_dir --auto-match-seeds
```

---

## General Per-Category Playbooks

1. **`antibody_antigen`:** Pin `exclude: [framework("H","L")]` (`permanent: true`).
   Steer `cdr("H","L")` against `conserved_patches` or epitope spans; keep `VH+VL`
   co-rigid (never merged with antigen). Use `warmup_hold` for broad CDR × domain
   priors and demote any framework-docked `T0` pose via `adjudicate`.
2. **`membrane_complex`:** Pin `exclude: [tm_belt("A", core_only=True)]` (trims
   3 rim residues per helix end so soluble loop entrances remain open). Branch
   `soluble_loops("A", "extra")` vs. `soluble_loops("A", "intra")` or target
   named loops (`loop("A", "ICL3")`, `loop("A", "ECL2")`).
3. **`small_molecule_ligand`:** Protect physiological cofactors (`MG`, `ZN`,
   `HEM`, `ATP`) automatically. For active-site rescue, attract cleft-floor
   selectors (`cofactor_shell`, `pocket_patches`, `motif`, which use relaxed
   cleft-floor SASA weighting on ligands) while excluding `signal_peptide` /
   `propeptide`. For allosteric escape ("orthostery burnout"), exclude
   `pocket_of("t0_m1", radius=10.0)` with `sustained: true` if recaptured.
4. **`protein_nucleic_acid`:** Nucleic acid chains (`rna`/`dna`) are strictly
   assigned as `focal` against all protein subunits (`partner`), never merged
   with a protein subunit. Attract basic/RRM/motif patches while excluding
   non-physiological tails or competing active-site decoys.
5. **`multimer`:** Role-assembled SASA buries obligate subunit cores while
   keeping quaternary grooves accessible. For Regime I stochastic multimers,
   run `expand-t0` first; for low-MSA or orphan homomers, run
   `scan-basins --surface-scan pca_octants` (symmetric `C2` + antiparallel) and
   check `cross-model` consensus.
6. **`conformation`:** Use `steer-conformation --dial 0.6` with explicit
   `--domains` (auto-excluding closed-state `T0` inter-domain latches) or omit
   `--domains` for automatic Pass-0 Fiedler hinge bisection; if locked by deep
   co-evolutionary MSA, probe shallower MSA in `scan-knobs` and re-validate on
   full MSA.

---

## Hard Anti-Confirmation-Bias Invariants (Enforced by Engine)

1. **NEVER rank `REVERT_SNAP=1` or aborted/snapped trunks:** Always keep
   `REVERT_SNAP=0`.
2. **Hard positive clamp (`<= +3.5` raw, `fence = 0.0`) + role-assembled `T0`
   SASA attenuation:** Polymer–polymer buried cores (`rel_sasa < 0.10`) receive
   zero pull; small-molecule cleft-floor selectors (`cofactor_shell`,
   `pocket_patches`, `motif`) allow recessed pocket-floor attraction without
   relaxing polymer–polymer burial guards.
3. **Mandatory zero-bias tail when `max(B) > 0`:** `sustained: true`
   (`0` clean recycles) is strictly forbidden whenever `max(B) > 0`. Both
   `adaptive` and `warmup_hold` enforce `>= 12` completely unbiased clean tail
   recycles.
4. **`<35%` exposed-surface circuit breaker:** Cumulative exclusions are guarded
   at `<= 35%` of exposed partner surface.
5. **Biophysical vetting, tiered PB-lite & multi-seed EVT:** Single-seed steered
   basins must beat `T0 + delta_EVT`; multi-seed verified clusters (`>= 3`
   independent clean trunks, `excl_violation <= 0.15`) attenuate EVT, while
   permanent exclusion violations (`excl_violation > 0.20`) and gross PB-lite
   clashes (backbone/NA-core `< 2.0 Å`, heavy `< 1.2 Å`, non-polar/carbon
   `< 1.5 Å`, `C–C < 1.60 Å`, aromatic/covalent `"RING_PENETRATION"`, `>= 3`
   contacts `< 1.5 Å`, chain breaks, or clashing/exploded ligand -> `-0.25`,
   `pb_lite_valid=False`) are deterministically demoted in `adjudicate` (minor
   1–2 strictly non-backbone polar `N/O/S` pinches in `1.20–1.50 Å` receive a
   gentle `-0.03` penalty and `"MINOR_POLAR_PINCH_RESAMPLE"` flag; per-CIF
   physics scores persist in versioned `physics_cache.json`).
