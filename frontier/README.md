# Open Frontier Atlas: 10 Unsolved (`0`-PDB) Human Biological Complexes

> **Open structural biology + autonomous AI-agent campaign.**  
> Every target below is an endogenous human disease or cell-signaling complex verified live against RCSB PDB (exact UniProt + cross-species sequence-similarity `e <= 1e-3, id >= 0.20` through January 2, 2027) to have **`0` experimental co-structures in any species**.

---

## Live Referee Standard (No Hype, Full Receipts)

Every Frontier package in this directory is audited against experimental cryo-EM/X-ray monomer topologies, biochemical crosslinking, and deep mutational scanning literature under four non-negotiable rules:
1. **Multi-Architecture Baselines (`>= 4–5` independent AF3-tier models):** Explicitly separate what unsteered `T0` already captures from what Pairformer attention steering uniquely unlocks or falsifies.
2. **Zero-Positive-Bias `H0` Controls (`>= 18–26` clean-tail recycles):** Test whether releasing an intramolecular autoinhibitory latch or paralog trap *with zero positive attraction bias* suffices for spontaneous assembly.
3. **All-Atom Geometry & Membrane Topology Gates:** Verify heavy-atom clashes (`< 2.2 Å` including PTMs/cofactors), tetrahedral/octahedral metal & nucleotide coordination (`Zn²⁺`, `Mg²⁺`, `Ca²⁺`, `[4Fe-4S]`), and physiological membrane sidedness (`9EIH` OMM calibration).
4. **Token-Matched (`ΔN_tokens == 0`) Specificity Controls:** Every in-silico mutant, allele, or species chimera test preserves exact token alignment across matched seeds (`n >= 3–5`) to eliminate RNG token-shift confounds.

---

## 10-Target Frontier Roadmap & Status

| # | Target Complex & Package | Pillar & Human Disease Axis | Construct & Tokens | `Regime II` Unsteered Trap | Competing Hypotheses (`H1` vs. `H2`) | Status |
| :-: | :--- | :--- | :-: | :--- | :--- | :-: |
| **01** | [**`PINK1 – Parkin – pUb`**](01_pink1_parkin_pub/)<br>+ `8 Zn²⁺ · 2 Mg²⁺ · ATP` | Mitophagy E3 ligase activation<br>*(Early-onset Parkinson's)* | `1,076` tok<br>(`SEP228/402`, `SEP65`) | Premature `6GLC` `Ubl–RING0` product-mimic lock (`20/20` `T0` fail) | **`H1`:** OMM-clear tethered `Ubl` catalysis (`canonical β5`).<br>**`H2`:** `PINK1 C-lobe ↔ Parkin RING1` encounter clamp. | `LIVE — Referee Controls v2.3 Running` |
| **02** | [**`VDAC2 – BAK1`**](02_vdac2_bak1/)<br>(± `WEHI-9625` mouse/human test) | Mitochondrial apoptosis checkpoint<br>*(Intrinsic MOMP)* | `505` / `546` tok | `Chai-1` `α9` mis-dock (`14.9 Å`) + closed `BAK1` BH3 groove | **`H1`:** Cytosolic `VDAC2 β10–β11` (`A171`) loop-in-groove (`H1a ↔ H1b` rocking) + lateral `α9`.<br>**`H2`:** `α9`-only tether *(falsified)*. | `LIVE — Referee Controls v2.3 Running` |
| **03** | **`PDK1 (PDPK1) – AKT1`**<br>+ `ATP · 2 Mg²⁺ · 2 Ins(1,3,4,5)P₄` | PI3K–AKT oncogenic switch<br>*(Cancer & insulin signaling)* | `1,103` tok | Dual intramolecular `PH-in` autoinhibition burying `AKT1 Thr308` & `PDK1 αG` | **`H1`:** *Trans*-PIF-pocket `pS473` tether.<br>**`H2`:** PIF-independent `PDK1 αG Y288` face-to-face dimer (*cis*-`pS473`, sparing `L155E`). | `FOLDING TODAY` |
| **04** | **`BiP (HSPA5) – IRE1α (ERN1)`**<br>+ `ADP/ATP · Mg²⁺` | ER stress & UPR switch<br>*(Diabetes, myeloma, fibrosis)* | `1,084` / `1,088` tok | ATP-locked `BiP` (`5E84`) + canonical `SBDβ` groove attractor | **`H1`:** Non-canonical allosteric `BiP NBD-IIB K294` dock.<br>**`H2`:** Canonical `ADP-BiP SBDβ V461` clamp on `IRE1α P308–N357`. | `FOLDING TODAY` |
| **05** | **`ADCY5 (C1+C2) – Gαi1 (GNAI1)`**<br>+ `GTP · 2 Mg²⁺ · ATP` | GPCR cAMP inhibition<br>*(Familial dyskinesia, analgesia)* | `1,021` tok | Severe `C2a` $\text{G}\alpha_s$-pocket paralog hijack (`25+` `AC–Gαs` PDBs) | **`H1`:** Pseudosymmetric `C1a α2–α3` groove pinch.<br>**`H2`:** `CC1–CC2` coiled-coil dyskinesia neck clamp (`R418W/A726T`). | `FOLDING TODAY` |
| **06** | **`7SK snRNA – HEXIM1₂ – P-TEFb`**<br>(`CDK9 pT186 + CCNT1 + ATP·2Mg²⁺`) | Pol II transcriptional pause-release RNP<br>*(CDK9 oncology)* | `1,141` tok<br>(`protein + 64-nt RNA`) | Inter-monomer `HEXIM1 BR–PYNT–AR` autoinhibitory clamp | **`H1`:** `7SK`-unlocked `202-PYNT-205` pseudosubstrate plug in `CDK9` cleft.<br>**`H2`:** Allosteric `CCNT1–CDK9` hinge wedge. | `FOLDING TODAY` |
| **07** | **`MUTYH – Intact 9-1-1 Ring`**<br>(`RAD9A–HUS1–RAD1 + [4Fe-4S] + Zn²⁺`) | Oxidative DNA repair handoff<br>*(MAP colorectal cancer)* | `1,323` tok | C-terminal PCNA PIP-box (`524-QVLDNFF-530`) paralog hijack (`100+` `PCNA` PDBs) | **`H1`:** `MUTYH IDC` `Zn²⁺`-linchpin (`V326/Q335`) in `HUS1` front pocket.<br>**`H2`:** `HUS1` outer-rim cradle preserving front pocket for `APE1/FEN1`. | `FOLDING TODAY` |
| **08** | **`NLRP3 (PYD–NACHT) – BTK`**<br>+ `ADP + ATP · 2 Mg²⁺` (± `pY168`) | Inflammasome licensing<br>*(CAPS, thromboinflammation, XLA)* | `1,173` / `1,188` tok | Closed `BTK SH3–SH2–KD` (`4XI2`) + closed `ADP-NLRP3` (`7PZC`) | **`H1`:** `BTK SH2 R288` capture of primed `NLRP3 pY168` for processive polybasic-linker phosphorylation.<br>**`H2`:** SH2-independent `NACHT` dock. | `FOLDING TODAY` |
| **09** | **`TREM2 (Ig) – APOE3 / APOE4`**<br>*(4-allele `455`-tok panel)* | Microglial lipoprotein sensing<br>*(#1 `APOE4` + #2 `TREM2 R47H` AD risk)* | `455` tok | Closed 4-helix `APOE` N/C clamp (`2L7B`) burying `262–290` + basic decoy | **`H1`:** `TREM2` hydrophobic `CDR2` (`W70/L71/F74`) ↔ unlocked `APOE` C-domain.<br>**`H2`:** `TREM2` AD basic patch (`R47/R62`) ↔ `APOE` Helix-4 (`R136S` Christchurch). | `FOLDING TODAY` |
| **10** | **`LPL – ANGPTL4₂` + `Ca²⁺`**<br>*(± NEJM CAD-protective `E40K`)* | Lipoprotein unfoldase switch<br>*(Coronary artery disease)* | `721` tok | Destructive catalysis ($\Delta T_m \approx -20\,^\circ\text{C}$); closed-lid `GPIHBP1`-locked `LPL` | **`H1`:** `ANGPTL4 SE1` (`E40/H46/Q53`) allosteric wedge at `LPL β2 / β3–α3` rim.<br>**`H2`:** Reversible `LPL` catalytic-lid (`C243–C266`) cap. | `FOLDING TODAY` |

---

## Collaborate With Us

Each live target directory provides self-contained coordinates (`unsteered_t0.cif`, `final_steered.cif`), visual summaries (`before_after.png`), interactive `< 10 MB` PyMOL sessions (`final_view.pse`), falsifiable wet-lab predictions, and transparent referee status boxes.

- **Wet-Lab Structural Biologists & Biochemists:** Testing any of these 10 complexes by cryo-EM, XL-MS, site-specific disulfide/`pBpa` crosslinking, HDX-MS, or reciprocal charge-swap mutagenesis? Open a GitHub Issue or PR with experimental restraints or falsifications — we will run matched blind/conditioned multi-model controls and co-credit all contributors.
- **AI Agent Builders & Method Developers:** Load [`../skills/af3-attention-steering/SKILL.md`](../skills/af3-attention-steering/SKILL.md), challenge our hypotheses with alternative steering schedules or orthogonal co-folding checkpoints, and submit reproducible `adjudicate` receipts via PR.
