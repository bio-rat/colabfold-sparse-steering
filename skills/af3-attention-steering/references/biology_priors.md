# Leak-Free Biological Steering Priors by Modality

When steering a hard individual target, AI agents should synthesize
**sequence-only** and **pre-structure literature** priors — **never peeking at
the target crystal/cryo-EM structure or any source citing it**.

---

## 1. Antibodies & Nanobodies (Ab–Ag)

**Sequence-only signals (zero PDB knowledge):**
- **VH / VHH CDR3:** Immediately follows the conserved `Y[YFH]C` motif and ends
  before `WGxG` (e.g., `Y[YFH]C(.{4,28}?)WG.G`).
- **VL CDR3:** Immediately follows `Y[YFH]C` and ends before `FGxG`.
- **CDR1 & CDR2:** Standard IMGT/Chothia loop intervals relative to conserved
  `Cys23`, `Trp41`, and `Cys104` framework anchors.
- **Non-paratope framework / constant domains:** Everything outside CDR1/2/3.

**Agent steering recipe:**
1. Inspect `T0`: Did the antigen stick to the antibody's β-barrel framework or
   constant domain?
2. **Repel framework–antigen contacts (`-8.0` to `-10.0`)** so Pairformer cannot
   cheat by docking against the framework.
3. **Gently attract CDR1/2/3 (`+2.0` to `+3.0`, `ADAPT_RELEASE=1`)** toward the
   antigen (or toward a mutagenesis/HDX/alanine-scanning epitope patch if known
   from prior literature), then peel antigen surface basins to scan epitopes
   exclusively through the real paratope.

---

## 2. Membrane Proteins (GPCRs, Ion Channels, Transporters)

**Sequence-only signals:**
- 7-TM hydrophobic helical spans (Kyte–Doolittle hydropathy window or conserved
  Class A GPCR motifs like `N-L-x-x-A-D`, `D-R-Y`, `C-W-x-P`, `N-P-x-x-Y`)
  define the **lipid-buried mid-transmembrane belt**.
- Soluble binders (nanobodies, antibodies, G-proteins, soluble peptides) cannot
  bind the hydrophobic mid-membrane lipid belt; they bind **extracellular loops
  (N-term / ECL1–3)** or the **intracellular cavity (ICL1–3 / TM3–6 tips)**.

**Agent steering recipe:**
- **Repel (`-10.0`)** soluble binder contacts against the mid-membrane
  hydrophobic TM belt.
- **Gently attract (`+2.0` to `+3.0`, `ADAPT_RELEASE=1`)** the binder paratope
  toward the soluble extracellular or intracellular face (test both faces if
  unknown from prior pharmacology!).

---

## 3. Enzymes & Small-Molecule Ligands

**Sequence-only & prior enzymology signals:**
- **Catalytic sites & metal cofactors:** Universal sequence motifs reveal the
  active site without any crystal structure:
  - Subclass B1 metallo-β-lactamases: `H-x-H-x-D` + `H` + `C` + `H` coordinating
    catalytic `Zn²⁺` ions.
  - Aspartic proteases (pepsin, endothiapepsin, BACE1): paired `D-T-G` catalytic
    dyad inside the flap cleft.
  - Kinases / NTPases: Walker A (`G-x-x-x-x-G-K-[TS]`), `HRD`, `DFG` motifs.
- **Non-physiological decoys:** Unprocessed N-terminal signal peptides
  (hydrophobic first `15–30` residues) and co-solvent molecules (`DMS`, `GOL`,
  `EDO`) frequently trap unsteered ligands.

**Agent steering recipes:**
- **Active-site inhibitor stuck at a decoy (`T0` missed the catalytic cleft):**
  Gently attract ligand toward the catalytic motif / cofactor ions (`+2.5` to
  `+3.5`, `ADAPT_RELEASE=1`) + repel cleaved signal peptide (`-10.0`) and `T0`'s
  decoy pocket (`-10.0`).
- **Allosteric / non-orthosteric binder suffering "orthostery burnout":**
  Automatically take all residues within **`10.0 Å`** of `T0`'s orthosteric
  ligand pose and apply **Sustained Exclusion** (`-10.0`, `ADAPT_RELEASE=0`) —
  widening to `10 Å` stops lateral sliding inside the ATP/thalidomide cleft.
  *(Note: For covalent probes at flat exposed cysteines, non-covalent AF3
  weights may still prefer alternate hydrophobic cavities even after escaping
  the orthosteric site.)*

---

## 4. Protein – RNA / DNA Complexes

**Sequence-only & prior molecular-biology signals:**
- Conserved nucleic-acid-binding motifs often sit on a distinct face opposite an
  enzyme's catalytic pocket (e.g., picornavirus 3C protease **`[KR]FRD[ILV]`**
  RNA-binding motif opposite its `His–Glu–Cys` catalytic triad; RRM `RNP1/RNP2`;
  basic Arg/Lys electrostatic patches).

**Agent steering recipe:**
- **Gently attract (`+2.5` to `+3.5`, `ADAPT_RELEASE=1`)** the nucleic acid
  toward the conserved binding motif / basic patch, while **repelling (`-8.0`)**
  the catalytic active site if `T0` docked RNA into the wrong cleft.

---

## 5. Homomers, Heteromers & Viral–Host PPIs

**Sequence, MSA & prior mutagenesis signals:**
- **MSA evolutionary conservation:** Surface-exposed residues with high
  conservation in the input MSA strongly enrich true biological PPI interfaces.
- **Disordered tails:** Regions with low `T0` `pLDDT` (`< 60`) often form
  spurious sticky contacts in unsteered predictions.
- **Prior mutagenesis / functional biology:** E.g., viral inhibitors of host
  enzymes (like EBV BORF2 inhibiting human APOBEC3A) bind directly over the
  host enzyme's known catalytic active-site loops (`Loop 1/3/7`) rather than its
  inert C-terminal backside.

**Agent steering recipe:**
1. **Repel (`-8.0`)** disordered terminal tails (`pLDDT < 60`) and `T0`'s
   low-confidence decoy interface.
2. **Gently attract (`+2.0` to `+3.0`, `ADAPT_RELEASE=1`)** known functional
   loops or conserved exposed hydrophobic/aromatic patches, then confirm the top
   clash-free basin with **3-seed self-refinement**.

---

## 6. Anti-Leakage Audit Checklist (Mandatory for Benchmarks)

Before running a biology-guided steering job on any benchmark target:
1. Verify **zero** queries, files, or citations mention the target's PDB ID or
   blind challenge ID (e.g., CASP target ID).
2. Verify **zero** ground-truth coordinates or crystal contacts were read.
3. Log the exact sequence-derived motif and/or pre-existing literature citation
   used to build the bias matrix alongside the output directory.
4. Freeze blind `M1` and `B5` selections **before** computing ground-truth
   metrics.
