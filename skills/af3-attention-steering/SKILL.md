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

# AF3-Tier Attention Steering (Agent Skill)

Steer AlphaFold3-class co-folding models at inference time by injecting a sparse
2D Pairformer triangle-attention logit bias $B \in \mathbb{R}^{N \times N}$ —
**zero neural checkpoint weights, zero retraining, zero coordinate restraints**.

Two complementary operating modes:
- **AI-Guided Steering (primary for high accuracy):** You inspect unsteered `T0`,
  diagnose *why* it failed, synthesize sequence- and literature-derived
  biological priors, and iterate in a closed loop using Pairformer thermostat
  feedback.
- **Automatic Blind Basin Peeling (for batch throughput):** Iteratively subtract
  previously visited 2D contact basins (`-10.0`) with adaptive plateau release to
  discover alternate poses across hundreds of targets automatically.

Read references only as needed:
- [references/knobs_and_thermostat.md](references/knobs_and_thermostat.md) —
  exact bias values, effective logit scales, thermostat states, CLI flags, and
  multi-seed self-refinement.
- [references/biology_priors.md](references/biology_priors.md) —
  modality-specific biological priors (antibodies, GPCRs, enzymes/ligands,
  protein–RNA/DNA, homomers/PPIs) derived strictly from sequence and literature.

---

## Core Mental Model

AF3's Pairformer trunk maintains a pair representation $z_{ij}$ whose triangle
self-attention decides **which residues/atoms interact** long before diffusion
places 3D coordinates.
- A **negative bias** (`-10.0` raw = `-5.0` logits) on contacting pairs $(i, j)$
  erases a false basin so Pairformer naturally settles into the next physical
  energy minimum.
- A **gentle positive Gaussian bias** (`+3.0` raw = `+1.5` logits, `fence = 0`)
  softly seeds a biologically plausible interface or pocket so Pairformer can
  either lock onto it cleanly or reject it once the mask is released.
- **Release before judging:** Dropping the bias at a rolling-average contact
  plateau (`ADAPT_RELEASE=1`) lets the **unbiased** trunk finish refining and
  lets AF3's native Confidence Head score the pose honestly — without
  confidence hallucinations.

---

## Closed-Loop Agent Protocol

### Step 1 — Run Unsteered Baseline (`T0`)
Always fold an unsteered baseline first (`3` seeds × `5` samples = `15` models).
Never steer blind before inspecting `T0`.

### Step 2 — Diagnose `T0` Before Choosing Any Knob
Inspect `T0`'s `*_summary_confidences.json` (`ranking_score`, `iptm`,
`chain_pair_iptm`, `chain_pair_pae_min`, `has_clash`), per-residue `pLDDT`,
and the 3D contact map of the top poses:

| `T0` Diagnostic Signature | Root Cause | Next Steering Action |
| :--- | :--- | :--- |
| High confidence (`ipTM ≥ 0.80`, `pAE ≤ 3 Å`, `0` clashes) **AND** biologically valid interface/pocket | Already solved | **Stop.** Do not over-steer easy targets. |
| High confidence, **wrong site** (e.g., ligand stuck in ATP/cofactor/thalidomide cleft when targeting an allosteric site) | **Orthostery burnout** | Apply **Sustained `10 Å` Exclusion** (`-10.0`, `ADAPT_RELEASE=0`) on `T0`'s pocket. |
| Low/medium confidence (`ipTM < 0.65` or `pAE > 8 Å`) **OR** non-physiological contact (antibody framework, cleaved signal peptide, disordered tail, membrane TM lipid belt) | Non-physiological trap / weak prior | **Exclude** non-physiological regions (`-8` to `-10`) + **Gently attract** (`+2` to `+3`, `ADAPT_RELEASE=1`) sequence/literature biological prior. |
| All 15 `T0` samples collapsed into 1 pose (`RMSD < 2 Å`) with mediocre confidence and no strong site prior | Single-basin attractor trap | Run **Blind Basin Peeling** (`-10.0` exact-2D subtraction, `samples=1` fast scout → adaptive refine, `12–24` rounds). |
| `T0` spans 2–3 distinct basins with competing scores | Under-sampled / ambiguous ranking | Run **Multi-Seed Self-Refinement** (`3–5` fresh seeds, gentle `+3.0`, `ADAPT_RELEASE=1`) on the top 2–3 clash-free macro-distinct basins. |

### Step 3 — Gather Leak-Free Biological Knowledge (When Available)
Before steering a hard target, extract every legitimate biological clue from:
1. **Input sequences alone:** antibody CDR1/2/3 vs. framework (`Y[YF]C...WGxG`),
   transmembrane hydropathy belts (GPCRs/channels), catalytic motifs
   (`H-x-H-x-D` + `Zn²⁺`, `DTG` dyad, Walker A/B), RNA-binding motifs (`KFRDI`),
   cleaved N-terminal signal peptides, disordered regions (`pLDDT < 60`).
2. **Input MSA:** evolutionary conservation on exposed surface residues.
3. **Prior public literature:** mutagenesis, epitope mapping, enzyme kinetics,
   or homolog complex mechanisms.

> **Strict anti-leakage rule (for benchmarks & prospective tests):** NEVER
> search for, read, or use any paper, database record, or coordinates
> describing the target structure being predicted. Log every pre-existing motif
> or citation used.

See [references/biology_priors.md](references/biology_priors.md) for concrete
modality recipes.

### Step 4 — Execute, Read Thermostat Diagnostics, and Iterate
Use fast `samples=1` scouts (`recycles=2`) to test hypotheses cheaply, then run
`samples=5` adaptive refinement (`ADAPT_RELEASE=1`, `REVERT_SNAP=0`) on
promising basins. Read `fold.log` after every round:

- **`CONVERGED_PLATEAU` + higher unmasked `focal_ipTM` / lower `pAE` + `0` clashes:**
  Genuine physical basin found. Confirm and sharpen with **3-seed gentle
  self-refinement** (`+3.0`, `ADAPT_RELEASE=1`) so it locks cleanly at Top-1.
- **Repeated `SNAPBACK` to `T0` after mask release:**
  `T0`'s gravity well is deeper than the new basin. Either (a) widen repulsion
  from `5 Å` to `10 Å`, (b) pair repulsion with a gentle biological attractor
  (`+2.5`), or (c) switch to **Sustained Exclusion** (`ADAPT_RELEASE=0`) for
  orthosteric clefts.
- **Repeated `ABORT_NOISE` (`m_w < 0.12`):**
  No viable contact formed under the mask, or the cumulative mask covers too
  much of the surface (`>35%` causes flat `-10.0` tiebreaks back to `T0`).
  Reset/narrow the mask, try MSA subsampling (`max_msa=32/64/128`), or test an
  alternate biological hypothesis.

### Step 5 — Verify & Rank Honestly (Zero Oracle Peeking)
1. **Hard clash filter:** Discard any pose with `has_clash > 0.5` or steric
   polymer clashes.
2. **Unbiased confidence only:** Rank poses using **unmasked** post-release
   confidence (`focal_ipTM`, global `ranking_score`, `pAE`), trunk consensus on
   steered rounds, and structural diversity (`Rg`-scaled clustering) for
   Best-of-5.
3. **Physical & biological sanity check:** Verify PoseBusters geometry (for
   ligands), realistic packing/H-bonds, and agreement with biological
   orientation before finalizing.

---

## Hard Guardrails (Never Violate)

1. **NEVER rank or trust `REVERT_SNAP=1` outputs:** Restoring a still-biased
   Pairformer state into AF3's Confidence Head hallucinates `ipTM = 0.55–0.64`
   on decoys. Always keep `REVERT_SNAP=0` and skip diffusion on `ABORT_NOISE` /
   `SNAPBACK`.
2. **NEVER over-boost attraction (`>+5.0` raw / `>+2.5` logits):** Strong
   positive bias over-locks distorted geometries and induces clashes. Stay in
   `+1.5` to `+3.5` raw (`+0.75` to `+1.75` effective logits) with `fence = 0`.
3. **NEVER mask `>35–40%` of the partner surface cumulatively:** Once half the
   surface sits at `-10.0`, the original orthosteric trap ties with everything
   else and recaptures the binder.
4. **Disable early `strong_lock` when escaping orthosteric traps:** High `T0`
   confidence in the *wrong* pocket will trigger premature stopping unless early
   stop is turned off during intentional escape.
5. **Preserve easy targets:** When `T0` already has high confidence, zero
   clashes, and a biologically valid site, keep `T0` unperturbed.
