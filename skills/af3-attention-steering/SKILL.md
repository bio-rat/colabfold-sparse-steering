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

# AF3-Tier Attention Steering (Unified `autosteer` Agent Skill)

Steer AlphaFold3-class co-folding models at inference time by injecting a sparse
2D Pairformer triangle-attention logit bias $B \in \mathbb{R}^{N \times N}$ —
**zero extra weights, zero retraining, zero coordinate restraints**.

All steering workflows share one persisted engine (`code/autosteer/session.py`
via `code/steer_af3.py`) and one `<350`-token telemetry contract
(`steer_diagnostics.json`):
- **AI-Agent Closed-Loop Steering (`init` → `step --spec` → `refine` → `rank`):**
  Inspect unsteered `T0`, write declarative 10-line `SteerSpec` YAML files with
  symbolic biological selectors and isolated `hypotheses`, read causal
  `why.code` diagnostics after every round, and lock Top-1 via unbiased
  multi-seed self-refinement.
- **Blind / Guided Basin Peeling (`auto [--spec base.yaml]`):**
  Run `auto_peel` for high-throughput blind discovery across many targets, or
  `guided_peel` (`auto --spec`) to pin biological exclusions/priors while
  peeling alternate basins inside the valid biological subspace.

Read references only as needed:
- [references/knobs_and_thermostat.md](references/knobs_and_thermostat.md) —
  exact bias values, `mw_cap` capacity normalization, `why.code` causal table,
  `AF3_STEER_DIAG_JSON`, and CLI reference.
- [references/biology_priors.md](references/biology_priors.md) —
  symbolic bio-selectors and leak-free sequence/literature priors by modality.

---

## Closed-Loop Agent Protocol

### Step 1 — Initialize Unsteered Baseline (`T0`)
Always fold an unsteered baseline first (`3` seeds × `5` samples = `15` models).
Never steer blind before inspecting `steer_diagnostics.json`.

```bash
python3 code/steer_af3.py init --job target.json --out run_dir --seeds 42,43,44 --samples 5
```

This creates `run_dir/session_state.json`, computes `T0` per-residue SASA,
pLDDT, MSA conservation, and rigid components, and writes
`run_dir/steer_diagnostics.json`.

### Step 2 — Read `steer_diagnostics.json` (WHAT / WHEN / WHY / SPACE)
Inspect `leaderboard` (`M1`, `T0`), `space.unvisited_patches`, and `next_actions`:

| `T0` Diagnostic Signature | Root Cause | Next Steering Action |
| :--- | :--- | :--- |
| High confidence (`iptm_f >= 0.80`, `pae_f <= 3.0`, `clash == 0`) **AND** biologically valid site | Already solved | **Stop.** Do not over-steer easy targets. |
| High confidence, **wrong site** (e.g., ligand stuck in ATP/cofactor/thalidomide cleft) | **Orthostery burnout** | Exclude `pocket_of("t0_m1", radius=10.0)` (`-10.0`); use `sustained: true` if `RECAPTURED_BY_MASKED_TRAP`. |
| Low/medium confidence (`iptm_f < 0.65` or `pae_f > 8`) **OR** non-physiological contact (Ab framework, signal peptide, disordered tail, TM belt) | Non-physiological trap / weak prior | Write a `SteerSpec` combining symbolic `exclude` + soft `attract` (`+2.0` to `+3.0`, auto SASA-attenuated) in isolated `hypotheses`. |
| Collapsed `T0` with no strong site prior | Single-basin attractor trap | Run `steer_af3.py auto --job target.json --out run_dir --max-rounds 12`. |
| 2–3 competing clash-free basins | Ambiguous ranking | Run `steer_af3.py refine --out run_dir --basins B1,B2 --seeds 61,62,63`. |

### Step 3 — Write a 10-Line `SteerSpec` YAML & Branch Competing Hypotheses
Compile biological clues from **input sequences, MSA conservation, and prior
public literature only** (strictly zero target-structure leakage). Never merge
mutually exclusive hypotheses into one `attract` block — list them under
`hypotheses: [H1, H2, ...]` so each branch runs an isolated cheap `samples=1`
scout sharing `exclude`, then refines unbiased with `ADAPT_RELEASE=1`:

```yaml
round_tag: r1_allo_branch
provenance: "Walker-A ATP site; Zn HxHxD + loop B mutagenesis (prior literature)"
exclude:
  - {select: 'pocket_of("t0_m1", radius=10.0)', weight: -10.0, sustained: false}
  - {select: 'signal_peptide("A")'}
hypotheses:
  - id: H1_zn_site
    attract: [{between: ["focal", 'cofactor_shell("ZN", radius=8.0)'], peak: 2.8}]
  - id: H2_loopB
    attract: [{between: ["focal", "A:242-258"], peak: 2.5, surface_only: true}]
thermostat: {scout_samples: 1, scout_recycles: 3, refine_samples: 5}
```

Execute the step (use `--dry-run` first to verify selector token counts and
`<35%` exposed surface coverage):

```bash
python3 code/steer_af3.py step --out run_dir --spec r1.yaml
```

Available symbolic selectors compiled automatically against `T0`:
`focal`, `partner`, `"A:242-258"`, `pocket_of("t0_m1", radius=10.0)`,
`cdr("H","L")`, `framework("H","L")`, `tm_belt("A")`,
`soluble_loops("A", "extra")`, `signal_peptide("A")`,
`low_plddt_tails("A", lt=55)`, `cofactor_shell("ZN", radius=8.0)`,
`motif("A", "H.H.D")`, `conserved_patches("A", top_k=2)`.
For HDX/XL-MS restraints, use `distance_band: [{between: ["A:80-95", "B:210-225"], d_max: 15.0}]`
(automatically expands a surface halo at `+1.8` rather than forcing 4 Å contact).

### Step 4 — Read `steer_diagnostics.json` and Act on `why.code`
After every `step`, `run_dir/steer_diagnostics.json` returns a compact `<350`-token
packet — even on 0-CIF `SNAPBACK` / `ABORT_NOISE` runs (from host-RAM
`thermostat_trace.json`):

```json
{
  "target": "kinase_lig", "round": 1, "model": "openbind0", "mode": "coupled",
  "focal": ["B"], "partner": ["A"], "cofactors_protected": ["C:MG"],
  "leaderboard": {
    "M1": {"id": "H2_loopB", "score": 0.812, "iptm_f": 0.83, "iptm_g": 0.80, "pae_f": 2.1, "plddt_f": 86.4, "clash": 0, "n_clust": 5, "rmsd_t0": 18.4, "contacts": ["B:*↔A:244-255"]},
    "T0": {"id": "t0_m1", "score": 0.774, "iptm_f": 0.79, "iptm_g": 0.79, "pae_f": 2.4, "plddt_f": 85.1, "clash": 0, "n_clust": 5, "rmsd_t0": 0.0, "contacts": ["B:*↔A:743-748,791-795,854-856"]}
  },
  "branches": [
    {"id": "H1_zn_site", "when": {"stop": "SNAPBACK", "p_star": 5, "r_stop": 9, "mw": [0.05, 0.16, 0.18, 0.03], "m_neg_max": [0.48, 0.04, 0.03, 0.79]}, "why": {"code": "RECAPTURED_BY_MASKED_TRAP", "recaptured_by": "t0_m1", "top_pairs_rstop": ["B:1↔A:745(0.81)", "B:1↔A:793(0.76)"]}},
    {"id": "H2_loopB", "when": {"stop": "CONVERGED_PLATEAU", "p_star": 6, "r_stop": 12, "clean": 6, "mw": [0.04, 0.15, 0.22, 0.24], "m_neg_max": [0.46, 0.03, 0.02, 0.01], "trunk_diff_jaccard": 0.82, "intra_rmsd": 0.9}, "why": {"code": "VALIDATED_BY_UNBIASED_TRUNK", "prior_recall": 0.91, "excl_violation": 0.0, "survival": 1.09, "delta_iptm_vs_t0": 0.04}}
  ],
  "space": {"masked_surf_frac": 0.19, "unvisited_patches": [{"select": "A:308-322", "cons": 0.86, "sasa": 0.44}]},
  "next_actions": ["self_refine(basins=['H2_loopB'], seeds=[61,62,63]) to lock Top-1 over 3-seed T0", "For H1_zn_site retry, set exclude[0].sustained=true (orthostery trap)"]
}
```

Deterministic response table for `why.code`:
- **`VALIDATED_BY_UNBIASED_TRUNK`:** Genuine unbiased basin found. Lock Top-1
  with `steer_af3.py refine --out run_dir --basins <id> --seeds 61,62,63`.
- **`RECAPTURED_BY_MASKED_TRAP`:** `T0`'s cleft recaptured the binder upon
  release (exact recapturing residue pairs listed in `top_pairs_rstop`). Retry
  with `exclude[0].sustained: true` (`ADAPT_RELEASE=0`, pure exclusion only).
- **`LATERAL_CLEFT_SLIDE`:** Binder slid 5–10 Å laterally inside `T0`'s cleft.
  Widen `pocket_of("t0_m1", radius=5.0)` → `radius=10.0`.
- **`HIJACKED_BY_UNMASKED_BASIN`:** Trunk jumped to an unmasked site `>10 Å`
  away (`new_patch`). Promote `new_patch` as a fresh scout hypothesis!
- **`OVER_MASKED_TIEBREAK`:** Cumulative exclusions exceeded `35%` of exposed
  partner surface. Reset mask and narrow to targeted biological priors.
- **`BURIED_MOTIF`:** Attracted residues are buried in `T0` (`rel_sasa < 0.18`).
  Target adjacent exposed surface loops or use `distance_band`.
- **`RIGID_MSA_LOCK`:** Unmasked contacts pinned at `m_alt_max > 0.75`. Add
  `msa_max_seqs: 64` (or `32`) to the `SteerSpec`.
- **`INCOMPATIBLE_CONJUNCTIVE_PRIORS`:** Split `attract` clauses into isolated
  `hypotheses: [H1, H2]`.
- **`DIFFUSION_DRIFT` / `WEAK_FORCED_CONTACT`:** Trunk contacts did not pack
  clash-free or scored poorly unbiased (`iptm_f < 0.45` / `pae_f > 10`). Reject
  and pivot to `space.unvisited_patches`.

### Step 5 — Multi-Seed Self-Refinement & Final Universal Ranking
Confirm winning clash-free basins across fresh seeds and finalize `clusters.json`
+ `steer_summary.json` (universal trunk-consensus + EVT parsimony + `Rg`-scaled
macro-diversity `B5`):

```bash
python3 code/steer_af3.py refine --out run_dir --basins H2_loopB --seeds 61,62,63 --samples 5
python3 code/steer_af3.py rank --out run_dir
```

---

## Hard Anti-Confirmation-Bias Invariants (Enforced by `BioPriorCompiler`)

1. **NEVER rank `REVERT_SNAP=1` or aborted/snapped trunks:** Restoring a biased
   trunk hallucinates `ipTM = 0.55–0.64`. Always keep `REVERT_SNAP=0`.
2. **Hard positive clamp (`<= +3.5` raw, `fence = 0.0`) + automatic `T0` SASA
   attenuation:** Buried polymer core residues (`rel_sasa < 0.10`) receive zero
   pull (`w_surf = clip((rel_sasa - 0.10)/0.20, 0, 1)` on polymers `>= 40` aa).
3. **Mandatory unbiased release when `max(B) > 0`:** `sustained: true`
   (`ADAPT_RELEASE=0`) is strictly restricted to pure negative exclusions
   (`max(B) <= 0`).
4. **`<35%` exposed-surface circuit breaker:** Cumulative exclusions are guarded
   at `<= 35%` of exposed partner surface to prevent flat `-10.0` tiebreaks back
   to `T0`.
5. **EVT parsimony protection:** Native `T0` retains `M1` unless an unbiased,
   clash-free steered basin genuinely beats `T0 + delta_EVT` with trunk
   consensus.
