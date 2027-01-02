# Steering Knobs, Release Modes, Thermostat & Adjudication Reference

## 1. Unified CLI Subcommands (`code/steer_af3.py`)

| Command | Role |
| :--- | :--- |
| `steer_af3.py init --job <j> --out <d>` | Runs unsteered `T0` (`3` seeds × `5` samples), initializes `session_state.json` + `steer_diagnostics.json`. |
| `steer_af3.py probe-bio --out <d> [--online] [--blind-eval ...]` | Probes sequence motifs, TM/named loops, propeptides, concave pockets, and `regime` → `biology_dossier.json`. |
| `steer_af3.py search-lit --query <q> [--out <d>] [--blind-eval ...]` | Searches public literature & UniProt functional annotations → `literature_hits.json`. |
| `steer_af3.py expand-t0 --out <d> --seeds 45-52 [--samples 5]` | Multi-seed unsteered `T0` expansion for Regime I stochastic bifurcation targets. |
| `steer_af3.py scan-basins --out <d> [--rounds 3] [--exclude ...] [--surface-scan none\|pca_octants]` | Maps competing basins / gravity wells (scoped peeling or PCA octant surface scan) → `basin_atlas`. |
| `steer_af3.py scan-knobs --out <d> --basin <id>\|--spec <yaml>` | Fast OFAT micro-probes over MSA depth, `release_mode`, `dial`, and `peak`; auto-validates shallow-MSA winners on full MSA → `knob_scan.json`. |
| `steer_af3.py steer-hypotheses --out <d> --spec <yaml>` | Compiles & runs isolated competing biological hypotheses (`step` alias with hypothesis focus). |
| `steer_af3.py exclude-region --out <d> --select <expr> [--weight -10] [--sustained]` | Pins physical/trap exclusion (persisted in `pinned_excl.fp16` unless `--no-permanent`) and steps one round. |
| `steer_af3.py steer-conformation --out <d> [--dial 0.6] [--domains ...] [--hinge-loop ...]` | Steps conformational / hinge-switching round with automatic closed-state latch exclusion. |
| `steer_af3.py step --out <d> --spec <yaml>` | Compiles arbitrary `SteerSpec` YAML/JSON and runs one round. |
| `steer_af3.py refine --out <d> --basins <ids> [--seeds 61,62,63] [--release-mode auto\|adaptive\|warmup_hold] [--hold-passes 6] [--exclude <expr>]` | Multi-seed gentle (`+3.0`) unbiased self-refinement with pinned exclusions retained, optional warmup-only `--exclude` (auto-zeroed during `>= 12` clean tail recycles), and `warmup_hold` fallback. |
| `steer_af3.py score-physics --job <j> --cif <cif_or_dir>` | Computes deterministic interface physics (`ipSAE`, `iLIS`, `pDockQ`, PB-lite, geometry flags). |
| `steer_af3.py cross-model --out <d> [--probe] [--import-model name=path]` | Probes installed AF3-tier models, imports external predictions, computes cross-model consensus & orthogonal `seed_cif` hypotheses. |
| `steer_af3.py adjudicate --out <d> [--auto-match-seeds]` | Final adjudication blending trunk consensus, `ipSAE`/`iLIS`/`pDockQ`, biophysical vetting, cross-model bonus, and top-5 `evidence_ledger`. |
| `steer_af3.py rank --out <d>` | Universal trunk-consensus + EVT + `Rg`-scaled `B5` ranker → `clusters.json` & `steer_summary.json`. |
| `steer_af3.py auto --job <j> --out <d> [--spec <yaml>]` | Blind `auto_peel` (12 rounds), or `guided_peel` when `--spec` pins biological priors. |

Legacy flag mode (`steer_af3.py --job ... --out ... --steer auto --dial 0.5`) remains 100% backwards-compatible.

---

## 2. Release Modes (`release_mode`) & Exact Bias Parameters (`SCALE = 0.5`)

| `release_mode` | Engine Wiring | When Selected (`release_mode: auto`) |
| :--- | :--- | :--- |
| `adaptive` | `ADAPT_RELEASE=1`, `REVERT_SNAP=0`, `mw_cap` plateau detector | Narrow positive priors (`0 < n_pos <= 150`) and tight Gaussian refinements. |
| `warmup_hold` | `ADAPT_RELEASE=0`, `BIAS2D_PASS=0:{hold_passes}`, `recycles >= hold_passes + 18` (`>= 12` guaranteed clean zero-bias tail recycles) | Broad regional priors (`n_pos > 150`, eliminating rectangular-block `ABORT_NOISE`), PCA octant scouts, and automatic 1-seed fallback (`hold_passes=4, recycles=24`) if `adaptive` aborts/snaps. |
| `sustained` | `ADAPT_RELEASE=0`, `BIAS2D_PASS=0:{default_recycles}` | Strictly restricted to pure negative exclusions (`max(B) <= 0`); raises `SpecValidationError` if `max(B) > 0`. |

| Primitive / Knob | Raw Value | Effective Logits (`×0.5`) | Invariant & Notes |
| :--- | :---: | :---: | :--- |
| Exclusion (`exclude.weight`) | `-10.0` | `-5.0` | Non-stacking `min(B, weight)`, zeroed intra-component & `\|i-j\|<=4`. Selectors `framework`, `tm_belt`, `signal_peptide`, `propeptide` default to `permanent: true` (`pinned_excl.fp16`). |
| Aborted-scout memory | `-6.0` | `-3.0` | Prevents repeating dead scouts without saturating exposed surface. |
| Standard / orthosteric shells | `5.0 Å` / `10.0 Å` | — | Use `10.0 Å` to prevent lateral cleft sliding inside deep catalytic pockets. |
| Soft surface prior (`attract.peak`) | `+1.5` to `+3.5` | `+0.75` to `+1.75` | Hard-clamped `<= +3.5`, `fence = 0.0`. Polymer–polymer SASA: `clip((rel_sasa-0.10)/0.20, 0, 1)`. Ligand cleft-floor (`cofactor_shell`/`pocket_patches`/`motif`): `clip((rel_sasa-0.02)/0.12, 0.25, 1.0)`. |
| Crosslink / HDX (`distance_band`) | `<= +1.8` | `<= +0.9` | Halo `R = clip((d_max - 8)/2, 3.5, 7.0) Å` on exposed surface; direct 15 Å anchor pull suppressed. |
| Seed structure (`seed_cif`) | `+3.0` | `+1.5` | Smooth Gaussian bias from any scout or external-model CIF (`basin_id` or path). |

---

## 3. Capacity-Normalized `mw_cap` Thermostat & `AF3_STEER_DIAG_JSON`

Coarse biological priors (e.g., CDR loops × antigen domain) are **1-of-Many
disjunctive**, whereas physical contact capacity is bounded by
$C_{\text{cap}} = \max(16, \lceil 5 \cdot n_{\text{minor}} \rceil)$:

$$m_{w,\text{cap}}(r) = \frac{\sum_{k \in \text{Top-}C_{\text{cap}}(w \cdot P)} w_k P_k(r)}{\sum_{k \in \text{Top-}C_{\text{cap}}(w \cdot P)} w_k}$$

Setting `AF3_STEER_DIAG_JSON=<dir>/thermostat_trace.json` emits per-pass
`[mw_cap, mw_raw, mw_bar, m_neg_mean, m_neg_max, m_alt_max]`, top-8 cross-cut
pairs at keyframes `{0, p_star, r_stop}`, and final `stop_reason`
(`CONVERGED_PLATEAU`, `WARMUP_CLEAN_TAIL`, `SNAPBACK`, `ABORT_NOISE`,
`SUSTAINED`, `CAP`).

---

## 4. Complete `why.code` Causal Attribution Table

| `why.code` | Trigger Condition | Recommended Next Action |
| :--- | :--- | :--- |
| `VALIDATED_BY_UNBIASED_TRUNK` | Post-release contacts survived (`CONVERGED_PLATEAU` / `WARMUP_CLEAN_TAIL`), geometrically retained vs. seed (`rmsd_vs_seed <= 2*r_macro` or Jaccard `>= 0.35`), clash-free, strong unbiased confidence | `steer_af3.py refine --basins <id> --seeds 61,62,63` |
| `RECAPTURED_BY_T0` | Refined structure snapped back onto `T0` after release (`rmsd_vs_seed > 2*r_macro`, Jaccard `< 0.35`, close to `T0`) | Retry `refine --release-mode warmup_hold --hold-passes 6 --exclude <T0_trap>` |
| `DRIFTED_OFF_SEED` | Refined structure drifted away from both seeded basin and `T0` | Re-seed with `--release-mode warmup_hold --hold-passes 6` or inspect drifted basin |
| `RECAPTURED_BY_MASKED_TRAP` | `SNAPBACK` with `>=50%` `r_stop` mass back inside excluded trap | Retry pure negative exclusion with `sustained: true` |
| `LATERAL_CLEFT_SLIDE` | `SNAPBACK` outside `5 Å` mask but `<=10 Å` from `T0` trap | Widen `pocket_of("t0_m1", radius=10.0)` |
| `HIJACKED_BY_UNMASKED_BASIN` | `SNAPBACK` locked onto an unmasked site `>10 Å` away | Promote `why.new_patch` as a fresh scout hypothesis |
| `OVER_MASKED_TIEBREAK` | `ABORT_NOISE` with `masked_surf_frac > 0.35` | Reset cumulative mask; use focused biological prior |
| `BURIED_MOTIF` | `ABORT_NOISE` with mean `rel_sasa < 0.18` on attracted polymer residues | Expand to exposed surface halo or `pocket_patches` / `distance_band` |
| `RIGID_MSA_LOCK` | `ABORT_NOISE` with `m_alt_max > 0.75` pinned across Stage A | Run `scan-knobs` with `msa_depths=full,64,32` (auto-validates winners on full MSA) |
| `INCOMPATIBLE_CONJUNCTIVE_PRIORS` | `ABORT_NOISE` with multiple simultaneous attract clauses | Split into isolated `hypotheses: [H1, H2]` |
| `DIFFUSION_DRIFT` | `trunk_diff_jaccard < 0.30` or `intra_rmsd > 4.0` or clashes | Re-seed with gentle `+2.5` Gaussian and fresh seeds |
| `WEAK_FORCED_CONTACT` | Contacts held, but unbiased `iptm_f < 0.45` or `pae_f > 10.0` | Reject confirmation bias; try next `unvisited_patches` |
| `PRIOR_VIOLATED` | `excl_violation > 0.25`, `prior_recall < 0.20`, or `distance_band` `> d_max` | Strengthen exclusion or adjust hypothesis selector |

---

## 5. Adjudication Formula (`UniversalRanker.adjudicate`)

1. Start from within-trunk consensus + EVT parsimony + `0.0015 * ln(1 + cluster_size)`.
2. **Multi-seed EVT calibration:** Verified steered clusters with `>= 3`
   independent converged/clean-tail trunks and `excl_violation <= 0.15` cancel
   the single-seed EVT handicap (`1 / n_cluster_trunks` in `rank`, `0.0` in
   `adjudicate`).
3. **Interface physics blend:** `+ 0.12 * ipsae + 0.06 * ilis` when full 2D pAE
   is available (`pae_source == "full_2d"`), or `+ 0.08 * pdockq` fallback.
4. **Deterministic biophysical vetting & tiered PB-lite:** `- 0.35 * excl_violation`
   whenever `excl_violation > 0.20` (against pinned `framework`, `tm_belt`,
   `signal_peptide`, `propeptide` exclusions); gross PB-lite failures
   (backbone/NA-core `< 2.0 Å`, heavy-heavy `< 1.2 Å`, non-polar/carbon
   `< 1.5 Å`, `C–C < 1.60 Å`, aromatic/covalent `"RING_PENETRATION"`, `>= 3`
   contacts `< 1.5 Å`, `>= 4` contacts `< 1.75 Å`, chain breaks, or
   exploded/clashing ligand) incur `- 0.25` (`pb_lite_valid=False`), while minor
   1–2 strictly non-backbone polar (`N/O/S`) diffusion pinches in `1.20–1.50 Å`
   incur `- 0.03` (`pb_lite_minor_pinch=True`, flag `"MINOR_POLAR_PINCH_RESAMPLE"`).
   Per-CIF physics results are cached in versioned `<session>/physics_cache.json`.
5. **Cross-model consensus:** `+ cross_model_bonus` when `>= 2` independent
   AF3-tier models converge on the same macro-basin.
6. **Trunk-count balance check:** Emits `recommend_self_refine` for any
   single-trunk top-3 contender within `0.08` of `M1`, plus a top-5
   `evidence_ledger`.
