# Steering Knobs, Release Modes, Thermostat & Adjudication Reference

## 1. Unified CLI Subcommands (`code/steer_af3.py`)

| Command | Role |
| :--- | :--- |
| `steer_af3.py init --job <j> --out <d> [--model openbind0\|af3\|boltz2\|protenix2\|...] [--focal-chains ...]` | Runs unsteered `T0` (`3` seeds × `5` samples), builds model-aware PTM token grid & multi-subunit rigid components, writes `session_state.json` + `steer_diagnostics.json`. |
| `steer_af3.py probe-bio --out <d> [--online] [--blind-eval ...]` | Probes sequence motifs, TM/named loops, propeptides, concave pockets, and `regime` → `biology_dossier.json`. |
| `steer_af3.py search-lit --query <q> [--out <d>] [--blind-eval ...]` | Searches public literature & UniProt functional annotations → `literature_hits.json`. |
| `steer_af3.py expand-t0 --out <d> --seeds 45-52 [--samples 5]` | Multi-seed unsteered `T0` expansion for Regime I stochastic bifurcation targets. |
| `steer_af3.py scan-basins --out <d> [--rounds 3] [--exclude ...] [--permanent-exclude] [--surface-scan none\|pca_octants] [--msa-max-seqs N] [--dial 0.0]` | Maps competing basins / gravity wells (`--exclude` non-permanent by default unless `framework`/`tm_belt`/`signal_peptide` or `--permanent-exclude`; novel shallow-MSA discoveries auto-validate on full MSA; `--dial > 0` runs perturbation escape) → `basin_atlas`. |
| `steer_af3.py escape-scan --out <d> [--dials 0.45,0.75] [--rounds 2] [--auto-refine-top-k 2]` | First-class trunk+diffusion perturbation escape scan: scores novel clash-free macro-basins by PAE-immune 3D `pDockQ` / `pocket_enclosure` and auto-promotes top-`k` into unbiased clean-tail `self_refine`. |
| `steer_af3.py scan-knobs --out <d> --basin <id>\|--spec <yaml>` | Fast OFAT micro-probes over MSA depth, `release_mode`, `dial`, and `peak`; auto-validates shallow-MSA winners on full MSA → `knob_scan.json`. |
| `steer_af3.py steer-hypotheses --out <d> --spec <yaml>` | Compiles & runs isolated competing biological hypotheses (`step` alias with hypothesis focus). |
| `steer_af3.py exclude-region --out <d> --select <expr> [--weight -10] [--sustained]` | Pins physical/trap exclusion (persisted in `pinned_excl.fp16` unless `--no-permanent`) and steps one round. |
| `steer_af3.py steer-conformation --out <d> [--dial 0.6] [--domains ...] [--hinge-loop ...]` | Steps conformational / hinge-switching round with automatic closed-state latch exclusion. |
| `steer_af3.py step --out <d> --spec <yaml>` | Compiles arbitrary `SteerSpec` YAML/JSON and runs one round. |
| `steer_af3.py refine --out <d> --basins <ids> [--seeds 61,62,63] [--release-mode auto\|adaptive\|warmup_hold] [--hold-passes 6] [--exclude <expr>] [--latch-exclude A:s-e,A:s2-e2] [--dial 0.0]` | Multi-seed gentle (`+3.0`) unbiased self-refinement with pinned exclusions retained, optional warmup-only `--exclude`, intramolecular `--latch-exclude`, & warmup-only `--dial` (all auto-zeroed during `>= 12` clean tail recycles), and `warmup_hold` fallback. |
| `steer_af3.py score-physics --job <j> --cif <cif_or_dir>` | Computes deterministic interface physics (`ipSAE`, `iLIS`, `pDockQ`, PB-lite, geometry flags; auto-aligns both per-atom and Boltz-2 per-residue PTM PAE grids). |
| `steer_af3.py cross-model --out <d> [--probe] [--import-model name=path] [--refine-orthogonal]` | Probes installed `cf-af3-sp` + `af3am-*` bundles, imports external predictions, auto-registers all `xmod_*` orthogonal hypotheses in `basin_cifs`, computes global & per-partner-subunit consensus, and optionally refines top orthogonal basins. |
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
| Exclusion (`exclude.weight`) | `-10.0` | `-5.0` | Non-stacking `min(B, weight)`. Supports whole-role `select:` AND explicit cross-chain or disjoint intramolecular domain-latch `between: ["B:1-76", "B:141-328"]` (counted fractionally in `masked_surf_frac`). Hard violations (`framework`, `tm_belt`, `signal_peptide`) default to `permanent: true`; `propeptide`, `low_plddt_tails`, and membrane–membrane `TM` advisories default to `permanent: false`. |
| Aborted-scout memory | `-6.0` | `-3.0` | Prevents repeating dead scouts without saturating exposed surface. |
| Standard / orthosteric / core-only shells | `4.0 Å` / `5.0 Å` / `10.0 Å` | — | Use `pocket_of("t0_m1", radius=4.0, core_only=True)` to leave subsite rim loops (`rel_sasa >= 0.35`) open; use `10.0 Å` for distant allosteric escape. |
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

1. **Snapback-immune clustering & capped volume bonus:** Uses fast $O(M)$ common-
   frame Kabsch alignment + vectorized $O(M^2)$ UPGMA clustering. Steered trunks
   that snap back into `T0`'s cluster (`arm0` cluster or `< r_clust` of `arm0`)
   are counted as `n_snapback_trunks` and excluded from inflating `T0`'s
   `cluster_size` or `n_trunks`; cluster-volume bonus is capped at 15 samples
   (`0.0015 * ln(1 + min(eff_size, 15))`).
2. **Multi-seed EVT calibration:** Verified non-`T0` steered clusters with `>= 3`
   independent converged/clean-tail trunks and `excl_violation <= 0.15` cancel
   the single-seed EVT handicap (`1 / n_cluster_trunks` in `rank`, `0.0` in
   `adjudicate`).
3. **Interface physics blend:** `+ 0.14 * ipsae + 0.07 * ilis + 0.05 * pdockq2`
   when full 2D pAE is available (`pae_source == "full_2d"`), or
   `+ 0.10 * pdockq` fallback.
4. **Biased-scout demotion, biophysical vetting & tiered PB-lite:** Unrefined
   active-bias/perturbed scouts (`arm_tag == "scout"`, `stop_reason ==
   "ACTIVE_PERTURB_SCOUT"`) incur `- 0.20` (`"DEMOTED_BIASED_SCOUT"`) and cannot
   claim `M1` over clash-free clean-tail/`arm0` models. Permanent exclusion
   violations (`excl_violation > 0.20`) incur `- 0.35 * excl_violation`; gross
   PB-lite failures incur `- 0.25` (`pb_lite_valid=False`), minor 1–2 non-backbone
   polar (`N/O/S`) pinches in `1.20–1.50 Å` incur `- 0.03`
   (`"MINOR_POLAR_PINCH_RESAMPLE"`), and minor `< 2.0 Å` `"HEAVY_CLASH"` contacts
   incur `- 0.02`. Cold-cache physics scoring parallelizes automatically on large
   ensembles (`>= 16` misses) and persists in `<session>/physics_cache.json`.
5. **Cross-model consensus & strict multi-basin `B5` diversity:** Adds
   `+ cross_model_bonus` when `>= 2` independent model families agree. `B5`
   Pass 1 enforces strict `dist >= r_macro` across distinct clusters, prioritizing
   distinct partner-contact patches (`partner_jaccard < 0.25`, then `< 0.55`),
   and reserves slot `#5` for a valid `T0`/subsite-proximity basin (`<= max(3*r_macro,
   10 Å)`) whenever slots `#1–#4` are all distant escapes (`> max(3.5*r_macro, 12 Å)`).
6. **Trunk-count balance check:** Emits `recommend_self_refine` for any
   single-trunk top-3 contender within `0.08` of `M1`, plus a top-5
   `evidence_ledger`.
