# AI-Agent Attention Steering Playbook for AF3-Tier Models

> **Core philosophy:** Automatic blind **Basin Peeling** is great for high-throughput batch folding across hundreds of targets, while **AI-Agent / Biologist-Guided Steering** delivers the highest accuracy on hard individual targets by combining Pairformer diagnostics with leak-free sequence and literature biology.

All controls below are **100% training-free** (`0` extra neural weights): they inject a sparse 2D Pairformer triangle-attention logit bias $B \in \mathbb{R}^{N \times N}$ directly into the trunk during inference.

---

## 1. The Steering Knobs

### A. 2D Pairformer Attention Bias (`B` matrix)
*(Note: Raw bias values are scaled by `AF3_STEER_BIAS2D_SCALE = 0.5` inside the Pairformer triangle-attention kernel, so `-10.0` raw = `-5.0` logits and `+3.0` raw = `+1.5` logits.)*

| Knob | Value (Raw → Effective Logits) | What It Does | When to Use |
| :--- | :--- | :--- | :--- |
| **Basin Repulsion** | `-10.0` → **`-5.0` logits** (accepted trap)<br>`-6.0` → **`-3.0` logits** (aborted scout) | Non-stacking `min(B_prev, B_new)` over contacting residue/atom pairs. Physically blocks Pairformer from revisiting a pocket or interface. | Escaping wrong `T0` traps, peeling sequential basins, or excluding non-physiological contacts. |
| **Repulsion Shell Radius** | **`5.0 Å`** (contact pairs)<br>**`8.5–10.0 Å`** (pocket-wide shell) | `5 Å` peels specific contacts cleanly; `10 Å` blocks an entire cleft (e.g., kinase ATP or thalidomide pocket) so the ligand cannot slide laterally inside the same cleft. | Use `5 Å` for standard multi-basin peeling; widen to `10 Å` for deep orthosteric clefts ("orthostery burnout"). |
| **Smooth Gentle Attraction** | **`+3.0` → `+1.5` logits** Gaussian<br>(`r0=3.0 Å, σ=1.8 Å, rmax=8.0 Å`, `d_rep ≤ 8.5 Å`) | Softly pulls two regions into contact without distorting sidechain packing or hallucinating confidence. | Seeding a biological motif (CDR loops, catalytic site, RNA motif, mutagenesis patch) or refining a scout basin. **Avoid `>+5.0` raw** (over-locks & causes clashes/hallucinations). |
| **No-Fence Rule** | `fence = 0.0` | Never surround an attractor with a negative repulsion ring. | Always — lets Pairformer freely relax local loops and sidechains. |

### B. Mask Release Schedule (The Thermostat)

| Mode | Flag | Behavior | When to Use |
| :--- | :--- | :--- | :--- |
| **Adaptive Plateau Release** *(default)* | `ADAPT_RELEASE=1`<br>`REVERT_SNAP=0` | Two-stage rolling-average plateau thermostat monitors bias-weighted contacts (`m_w`) during masked passes, **drops the bias once the new basin stabilizes**, and runs unmasked Pairformer passes to natural convergence (`0%` runaway recycles). Skips diffusion on `ABORT_NOISE` or `SNAPBACK`. | **Default for >95% of tasks** (blind basin peeling, biological motif seeding, self-refinement). Guarantees final coordinates & AF3 confidence (`ipTM`/`pAE`) come from an **unbiased** trunk. |
| **Sustained Exclusion** | `ADAPT_RELEASE=0` (mask kept through all recycles `0..10`) | Keeps negative repulsion (`-10.0`) active through the entire trunk so a deep orthosteric gravity well cannot recapture the ligand. | **Orthostery burnout** (deep ATP/cofactor/thalidomide clefts when searching for a shallow allosteric or non-orthosteric site). Never use `REVERT_SNAP=1` on positive attractors! |

### C. Biological & Sequence Prior Primitives *(Zero Crystal PDB Peeking!)*

| Modality | Legitimate Pre-Structure Priors (Sequence / Literature Only) | Steering Recipe |
| :--- | :--- | :--- |
| **Antibody / Nanobody – Antigen** | Conserved framework motifs (`Cys23–Trp41–Cys104`, `Y[YF]C...WGxG`) identify **CDR1/2/3 paratope** vs. **β-barrel framework**. | **Repel (`-8` to `-10`)** framework–antigen contacts; **gently attract (`+2` to `+3`)** CDR1/2/3 toward antigen (or specific epitope patch if known from mutagenesis); peel antigen surface basins. |
| **Membrane Proteins (GPCRs / Channels)** | Kyte–Doolittle hydropathy / TM helix prediction identifies the **lipid-buried mid-TM belt** vs. soluble ECL/ICL faces. | **Repel (`-10`)** soluble binders/nanobodies from the hydrophobic mid-membrane belt; gently steer toward extracellular loops or intracellular G-protein cavity. |
| **Enzymes & Small-Molecule Ligands** | Conserved catalytic motifs (`H-x-H-x-D` + `Zn²⁺` in MBLs, `DTG` dyad in aspartic proteases, Walker A/B, Rossmann fold), cleaved N-terminal signal peptides. | **Gently attract (`+2.5` to `+3.5`)** inhibitor toward catalytic motif/cofactor; **repel (`-10`)** cleaved signal peptides, co-solvent decoys, or off-target orthosteric pockets (`10 Å` sustained). |
| **Protein – RNA / DNA** | Known nucleic-acid-binding motifs (e.g., picornavirus 3C `KFRDI`, RRM, zinc fingers, basic patches) opposite catalytic pockets. | **Gently attract (`+2.5` to `+3.5`)** nucleic acid toward the conserved binding motif; **repel (`-8`)** catalytic active site. |
| **Homomers / Heteromers / PPIs** | **MSA evolutionary conservation**, domain boundaries, `T0` per-residue `pLDDT`, published mutagenesis / viral-host binding loops. | **Repel (`-8`)** disordered tails (`pLDDT < 60`) and low-confidence `T0` decoy interfaces; **gently nudge (`+2.0`)** conserved exposed surface patches or mutagenesis-validated loops. |

### D. Compute, Exploration & Refinement Knobs

| Knob | Setting | Role |
| :--- | :--- | :--- |
| **Fast Scout** | `samples=1`, `recycles=2` (masked) | Rapidly tests whether a peeled region or biological prior yields a viable new basin (`4×` faster than `samples=5`). |
| **Multi-Seed Self-Refinement** | `3–5` fresh seeds × `samples=5`, gentle `+3.0` adaptive release | Takes the top 1–3 high-confidence (or biologically plausible) basins found on a single seed and re-refines them across multiple seeds — sharpens geometry and verifies whether AF3 confidence holds up under unmasked trunk consensus. |
| **MSA Subsampling** | `max_msa = 32 / 64 / 128` | Softens rigid MSA co-evolution locks when standard full-MSA folding refuses to leave a wrong quaternary state or closed conformation. |
| **Over-Masking Guard** | Keep masked fraction `< 35%` of partner surface | Masking `>40–50%` of the protein surface creates a flat `-10.0` tiebreak where the orthosteric pocket regains the lead. Reset or narrow the mask if cumulative coverage grows too large. |

---

## 2. How an AI Agent Diagnoses `T0` & Runs the Closed Loop

```
Step 1: Run Unsteered T0 (3 seeds × 5 samples = 15 CIFs)
          │
          ▼
Step 2: Diagnose T0 (Blind — Confidence + Geometry + Biology)
  ├── Case A: High confidence (ipTM ≥ 0.80, pAE ≤ 3 Å, 0 clashes) AND biologically valid site
  │           → STOP. Easy target already solved; do not over-steer.
  ├── Case B: High confidence, WRONG site (e.g., orthosteric ATP/thalidomide pocket vs. known allosteric site)
  │           → "Orthostery Burnout" → Apply Sustained 10 Å Exclusion (ADAPT_RELEASE=0) on T0's pocket.
  ├── Case C: Low/medium confidence (ipTM < 0.65 or pAE > 8 Å) OR non-physiological contact
  │           (antibody framework, signal peptide, disordered loop, transmembrane lipid belt)
  │           → Exclude non-physiological region (-10) + Seed sequence/literature biological prior (+2.5, ADAPT_RELEASE=1).
  └── Case D: Collapsed single-basin trap with no strong sequence prior
              → Run Automatic Blind Basin Peeling (-10 exact-2D subtraction, 12–24 rounds, samples=1 scout → refine).
          │
          ▼
Step 3: Read Thermostat & Trajectory Diagnostics (`fold.log`)
  ├── CONVERGED_PLATEAU + higher unmasked focal_ipTM / lower pAE + 0 clashes
  │           → Genuine physical basin discovered! Run 3-seed self-refinement to lock Top-1 (M1).
  ├── Repeated SNAPBACK after mask release
  │           → Trap gravity well is stronger than target basin. Widen repulsion shell (5 Å → 10 Å),
  │             add biological prior, or switch to Sustained Exclusion (ADAPT_RELEASE=0).
  └── Repeated ABORT_NOISE (m_w < 0.12)
              → No viable contacts under current mask, or surface over-masked (>35%).
                Reset cumulative mask, subsample MSA, or test an alternate biological hypothesis.
          │
          ▼
Step 4: Freeze Blind Selection (Before Any External Evaluation)
  - Strictly discard poses with steric clashes (`has_clash > 0.5` or polymer clash).
  - Never score biased/reverted trunk states (`REVERT_SNAP=0` mandatory for confidence ranking).
  - Rank across macro-distinct basins using unmasked focal + global confidence, within-trunk consensus
    (on steered trunks), and `Rg`-scaled structural diversity for Best-of-5 (`B5`).
```

---

## 3. Hard Guardrails (Lessons Learned the Hard Way)

1. **Never use `REVERT_SNAP=1` for blind ranking:** Restoring a still-biased (`+3.0`) Pairformer state into AF3's Confidence Head hallucinates `ipTM = 0.55–0.64` on decoys. Confidence must come from an **unmasked** post-release trunk.
2. **Never use `strong_lock` to stop early on orthosteric traps:** If `T0` already has high confidence in the wrong pocket, early stopping (`strong_lock` / `geom_saturated`) halts steering before round 3. Disable early stop when explicitly searching for alternate basins.
3. **Never let cumulative masks exceed ~35–40% of the protein surface:** Once half the surface is penalized at `-10.0`, the original orthosteric trap ties with everything else and recaptures the ligand.
4. **Always separate ranking gains from steering gains:** When auditing performance, compare `Unsteered T0 + same ranker/diversity` and `Compute-Matched Multi-Seed Unsteered` against `Basin Peeling` / `Agent-Guided Steering` — never attribute diversity-reranking of `T0` poses to steering.
5. **Zero oracle leakage in agent steering:** When using literature or sequence search to steer a benchmark target, strictly exclude any paper, PDB entry, or annotation referencing the target structure itself; log every pre-existing motif/citation used.
