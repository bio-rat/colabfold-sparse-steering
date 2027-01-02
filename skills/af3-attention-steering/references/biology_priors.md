# Symbolic Bio-Selectors & Per-Category Biological Priors

`BioPriorCompiler` compiles all symbolic selectors directly against input
sequences, MSA conservation, and unsteered `T0` geometry (using role-assembled
Shrake–Rupley SASA where obligate partner subunits are assembled together and
focal chains are isolated separately).

---

## 1. Symbolic Selector Reference

| Selector | What It Resolves | Default Persistence | Typical Primitive |
| :--- | :--- | :---: | :--- |
| `pocket_of("t0_m1", radius=4.0\|5.0\|10.0, core_only=False)` | Partner residues within `radius` Å of focal heavy atoms (`core_only=True` restricts to `<= 4.0 Å` inner pocket floor & `rel_sasa < 0.35`, leaving peripheral subsite rim loops open) | per-round | `exclude` |
| `cdr("H", "L")` / `framework("H", "L")` | Sequence-only IMGT/Chothia CDR1/2/3 vs. non-CDR Ig framework | `framework`: **permanent** | `attract` / `exclude` |
| `tm_belt("A", core_only=True)` | Kyte–Doolittle hydrophobic TM core (trims 3 rim residues per helix end by default so loop entrances stay open) | **permanent** | `exclude` |
| `loop("A", "ICL3")` / `soluble_loops("A", "extra"\|"intra")` | Individual named loops (`N_term`, `ECL1..k`, `ICL1..k`, `C_term`) or all loops on one membrane face | per-round | `attract` |
| `signal_peptide("A")` | N-terminal hydrophobic cleaved signal peptide (`residues 1..30`) | **permanent** | `exclude` |
| `propeptide("A")` | N-terminal putative zymogen pro-peptide (soft advisory `PROPEPTIDE_ADVISORY` in `probe-bio`; per-round by default so pro-form epitopes are never accidentally pinned permanently; pass `permanent: true` only when confirmed cleaved) | per-round | `exclude` |
| `low_plddt_tails("A", lt=55)` | Terminal contiguous disordered tails with `T0` `pLDDT < lt` | per-round | `exclude` |
| `cofactor_shell("ZN", radius=8.0)` | Partner residues within `radius` Å of a cofactor chain/CCD (`ZN`, `MG`, `HEM`, `ATP`) in `T0` (cleft-floor SASA on ligands) | per-round | `attract` / `exclude` |
| `pocket_patches("A", top_k=2)` | Top-`k` concave surface pockets ranked by heavy-atom enclosure & accessibility (cleft-floor SASA on ligands) | per-round | `attract` |
| `motif("A", "H.H.D", pad=0)` | Regex match on chain sequence (`1`-indexed residues; cleft-floor SASA on ligands) | per-round | `attract` / `exclude` |
| `conserved_patches("A", top_k=2)` | Top-`k` exposed (`rel_sasa >= 0.25`, `pLDDT >= 65`) patches ranked by `MSA_conservation × concavity` | per-round | `attract` |
| `pca_patch("A", "pc0_pos"\|"oct_ppp")` | Monomer PCA cardinal (`pc0..2_pos\|neg`) or octant (`oct_[pn][pn][pn]`) exposed surface patches | per-round | `attract` |
| `"A:242-258"` / `"focal"` / `"partner"` | Explicit 1-indexed residue spans or topology roles (automatically expands across all per-atom tokens of modified PTM residues such as `SEP`/`TPO`/`PTR`) | per-round | `attract` / `exclude` / `distance_band` |

---

## 2. Per-Category Steering Playbooks

### `antibody_antigen`
- **Permanent exclusion:** `exclude: [{select: 'framework("H","L")'}]` (pinned
  across Stage-2 `refine`, `self_refine`, and `adjudicate`).
- **Topology:** `VH+VL` form one focal rigid component; antigen chains stay
  strictly in the partner role (never merged with Ab chains).
- **Strategy:** If `T0` docks antigen onto constant/framework surfaces, exclude
  `framework` + `pocket_of("t0_m1", radius=5.0)` and branch `cdr("H","L")`
  against top `conserved_patches` or literature mutagenesis spans. Broad
  CDR × domain priors auto-select `warmup_hold` (`>= 18` clean tail recycles).

### `membrane_complex`
- **Permanent exclusion:** `exclude: [{select: 'tm_belt("A", core_only=True)'}]`
  blocks lipid-facing TM cores while leaving juxtamembrane loop rims open.
- **Strategy:** Branch extracellular vs. intracellular faces cleanly, or target
  specific named loops (`loop("A", "ICL3")`, `loop("A", "ECL2")`):
  ```yaml
  exclude: [{select: 'tm_belt("A", core_only=True)'}]
  hypotheses:
    - id: H1_extra
      attract: [{between: ["focal", 'soluble_loops("A", "extra")'], peak: 2.5}]
    - id: H2_intra
      attract: [{between: ["focal", 'soluble_loops("A", "intra")'], peak: 2.5}]
  ```

### `small_molecule_ligand`
- **Cofactor protection:** Ions and physiological cofactors (`ZN`, `MG`, `HEM`,
  `ATP`, etc.) are automatically protected when a non-cofactor ligand is present.
- **Two-tier pocket escape (subsite shift vs. distant allostery):**
  1. *Subsite / pose-flip rescue within the active cleft:* Exclude only the inner
     contact floor via `pocket_of("t0_m1", radius=4.0, core_only=True)` so
     solvent-exposed peripheral subsite rim loops (`rel_sasa >= 0.35`) remain
     open, while attracting `cofactor_shell`, `pocket_patches`, or `motif`.
  2. *Distant allosteric / cryptic escape ("orthostery burnout"):* Run
     `escape-scan --dials 0.45,0.75` (auto-promoting high-`pocket_enclosure`
     novel cavities into unbiased `self_refine`) or exclude
     `pocket_of("t0_m1", radius=10.0)` (`sustained: true` if recaptured).

### `protein_nucleic_acid`
- **Canonical cut:** When both nucleic acid (`rna`/`dna`) and protein polymers
  are present (and no steered small-molecule ligand), nucleic acid chains are
  strictly assigned as `focal` and all protein subunits as `partner` (never
  merging RNA/DNA into one protein subunit).
- **Strategy:** Attract basic / RRM / sequence motifs at `peak: 2.8` while
  excluding disordered tails or mis-docked catalytic pockets.

### `multimer`
- **Role-assembled SASA:** Multi-subunit partner assemblies accurately bury
  internal subunit cores (`rel_sasa < 0.15`) while preserving exposed quaternary
  grooves (`rel_sasa >= 0.20`).
- **Regime routing:** If `probe-bio` diagnoses Regime I (multi-basin `T0`
  dispersion), run `expand-t0` + `adjudicate` before any steering. For low-MSA
  orphan homomers/heteromers, run `scan-basins --surface-scan pca_octants`
  (symmetric `C2` + antiparallel patches) and check `cross-model` consensus.

### `conformation`
- **Hinge & latch switch:** Run `steer-conformation --dial 0.6` with explicit
  `--domains A:1-140,A:141-290` (which automatically excludes closed-state `T0`
  inter-domain contacts) or omit `--domains` for Pass-0 Fiedler bisection.
- **MSA lock:** If `RIGID_MSA_LOCK` occurs, run `scan-knobs --msa-depths full,64,32`
  (any novel shallow-MSA basin is automatically re-validated on full MSA).

---

## 3. Production vs. Blind-Benchmark Policy

- **Production (default):** `probe-bio --online` and `search-lit` query public
  databases (UniProt, PDB, InterPro, Europe PMC, PubMed) without restrictions to
  maximize biological accuracy.
- **Blind evaluation (`--blind-eval` opt-in):** Pass `--blind-eval`,
  `--exclude-ids <IDS>`, and `--cutoff-date <YYYY-MM-DD>` to filter target IDs
  and post-cutoff publications, record provenance in `SteerSpec.provenance`, and
  freeze `adjudicate` selections before computing ground-truth metrics.
