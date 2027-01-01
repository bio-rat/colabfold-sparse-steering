# Symbolic Bio-Selectors & Leak-Free Biological Priors by Modality

When steering a hard target, synthesize **sequence-only**, **MSA-conservation**,
and **pre-structure literature** priors — **never peeking at the target
structure or any source citing it**. `BioPriorCompiler` compiles all symbolic
selectors below directly against unsteered `T0` and input sequences.

---

## 1. Symbolic Selector Quick Reference

| Selector | What It Resolves (Zero Target Leakage) | Typical Primitive |
| :--- | :--- | :--- |
| `pocket_of("t0_m1", radius=5.0\|10.0)` | Partner residues within `radius` Å of focal heavy atoms in `t0_m1` (or any registered basin ID) | `exclude` |
| `cdr("H", "L")` / `framework("H", "L")` | Sequence-only IMGT/Chothia CDR1/2/3 vs. non-CDR framework via `Cys23`, `Trp41`, `Y[YFH]C...WG.G/FG.G` | `attract` / `exclude` |
| `tm_belt("A")` | Kyte–Doolittle hydropathy transmembrane helical spans (lipid-buried belt) | `exclude` |
| `soluble_loops("A", "extra"\|"intra")` | Non-TM exposed extracellular or intracellular loops | `attract` |
| `signal_peptide("A")` | N-terminal hydrophobic cleaved signal peptide (`residues 1..30`) | `exclude` |
| `low_plddt_tails("A", lt=55)` | Terminal contiguous disordered tails with `T0` `pLDDT < lt` | `exclude` |
| `cofactor_shell("ZN", radius=8.0)` | Partner residues within `radius` Å of a cofactor chain/CCD (`ZN`, `MG`, `HEM`, `ATP`) in `T0` | `attract` / `exclude` |
| `motif("A", "H.H.D")` | Regex match on chain sequence (`1`-indexed residues; supports `pad=2`) | `attract` / `exclude` |
| `conserved_patches("A", top_k=2)` | Top-`k` exposed (`rel_sasa >= 0.25`, `pLDDT >= 65`) patches ranked by `MSA_conservation × concavity` | `attract` |
| `"A:242-258"` / `"focal"` / `"partner"` | Explicit 1-indexed residue spans or topology roles | `attract` / `exclude` / `distance_band` |

---

## 2. Modality Recipes (`SteerSpec` Patterns)

### Antibodies & Nanobodies (Ab–Ag)
- **Exclude:** `framework("H", "L")` (`-10.0`) + `pocket_of("t0_m1", radius=5.0)`
  if `T0` docked the antigen onto the framework or constant domain.
- **Attract:** `between: ['cdr("H","L")', 'conserved_patches("A", top_k=2)']`
  (or mutagenesis/HDX epitope span `"A:135-160"`, `peak: 2.5, surface_only: true`).
- **Guided peel:** Pass the `exclude: [framework("H","L")]` spec to
  `steer_af3.py auto --spec ab_base.yaml` to peel epitopes strictly through the
  real paratope.

### Membrane Proteins (GPCRs, Ion Channels, Transporters)
- **Exclude:** `tm_belt("A")` (`-10.0`) so soluble binders cannot stick to the
  hydrophobic lipid belt.
- **Branch hypotheses:** When pharmacology does not specify extracellular vs.
  intracellular face, test both cleanly in one round:
  ```yaml
  exclude: [{select: 'tm_belt("A")'}]
  hypotheses:
    - id: H1_ecl
      attract: [{between: ["focal", 'soluble_loops("A", "extra")'], peak: 2.5}]
    - id: H2_icl
      attract: [{between: ["focal", 'soluble_loops("A", "intra")'], peak: 2.5}]
  ```

### Enzymes & Small-Molecule Ligands
- **Active-site rescue (`T0` trapped on signal peptide or decoy):**
  `exclude: [signal_peptide("A"), pocket_of("t0_m1", radius=5.0)]` +
  `attract: [{between: ["focal", 'cofactor_shell("ZN", radius=8.0)'], peak: 2.8}]`
  (or `motif("A", "H.H.D")`, `motif("A", "DTG")`, Walker A `motif("A", "G....GK[TS]")`).
- **Allosteric escape ("orthostery burnout"):**
  `exclude: [{select: 'pocket_of("t0_m1", radius=10.0)', weight: -10.0, sustained: true}]`
  (widening to `10.0 Å` stops lateral sliding inside deep ATP/cofactor clefts).

### Protein–RNA / DNA Complexes
- **Attract** nucleic acid (`focal`) toward sequence motifs (e.g., `[KR]FRD[ILV]`,
  RRM `RNP1/RNP2`, basic patches) at `peak: 2.8`, while **excluding** catalytic
  pockets if `T0` mis-docked RNA into an enzyme cleft.

### Homomers, Heteromers & Viral–Host PPIs
- **Exclude** `low_plddt_tails("A", lt=55)` + `pocket_of("t0_m1", radius=5.0)`.
- **Attract** `conserved_patches("A", top_k=2)` or functional loops from prior
  mutagenesis, or use `distance_band` for XL-MS / HDX restraints (`d_max: 15.0`).
- If `why.code == "RIGID_MSA_LOCK"`, set `msa_max_seqs: 64` (or `32`).

### Conformational / Hinge Switching
- Use `conformation: {dial: 0.6, domains: ["A:1-140", "A:141-290"], latch_exclude: -8.0}`
  (or omit `domains` for automatic Pass-0 Fiedler spectral hinge bisection).

---

## 3. Anti-Leakage Audit Checklist (Mandatory for Benchmarks)

1. Verify **zero** queries, files, or citations mention the target's PDB ID or
   blind challenge ID.
2. Verify **zero** ground-truth coordinates or crystal contacts were read.
3. Record exact sequence motifs and pre-existing citations in `SteerSpec.provenance`.
4. Freeze blind `M1` and `B5` selections (`steer_af3.py rank`) before computing
   ground-truth metrics.
