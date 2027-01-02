# Frontier #02: Human `VDAC2 – BAK1` Mitochondrial Outer-Membrane Apoptosis Checkpoint

**Status:** `LIVE — Referee Controls v2.3 Running` · **Experimental Co-Structures in PDB (All Species):** **`0`** (`P45880 ∩ Q16611 = 0`, mouse `Q60930 ∩ O08734 = 0`, verified Jan 2, 2027)  
**Construct (`505` binary tokens):** Full-length human `VDAC2` `1–294` (`Chain A`, 19-strand outer-mitochondrial-membrane $\beta$-barrel) + full-length human `BAK1` `1–211` (`Chain B`, cytosolic Bcl-2 core `1–185` + transmembrane $\alpha9$ anchor `186–211`).

**Files in this package:**
- `unsteered_t0.cif` — Unsteered `Chai-1` `T0` failure (`ipSAE = 0.013`, `pAE_min = 7.9 Å`, transmembrane `BAK1 α9` mis-docked by **`14.87 Å` L-RMSD** relative to the multi-model consensus).
- `final_steered.cif` — Broad hold-out steered `Chai-1 H1_minimal` rescue (`24` unbiased zero-bias clean-tail recycles, zero `Ala171`-specific pair bias: rescues `α9` L-RMSD from **`14.87 → 1.00 Å`**, lifts `ipSAE` **`0.013 → 0.500`**, `pAE_min` **`7.9 → 1.1 Å`**, and captures the hinge-rocked **`H1b`** deep-groove sub-state with `Ala171–Ser121 = 5.2–5.8 Å`).
- `ob0_h1a_consensus.cif` — Adjudicated `OpenBind-0` **`H1a`** 5-architecture consensus structure (`ipSAE = 0.599`, `iLIS = 0.514`, `pDockQ = 0.489`, `pb_lite_valid = True`, `Ala171–Ile85 = 5.8 Å`, matching native human `VDAC2` in cryo-EM `9EIH` at **`1.23 Å` over `284` Cα**).
- `before_after.png` — Comparison of failed `Chai-1 T0` (`a`), rescued 5-model `H1a + H1b` bipartite clamp (`b`), and candidate `Boltz-2` tricyclic glue pocket locus undergoing mouse-vs-human specificity controls (`c`).
- `final_view.pse` — Interactive PyMOL session superposing `unsteered_t0.cif`, `final_steered.cif` (`H1b`), and `ob0_h1a_consensus.cif` (`H1a`) on the `VDAC2` 19-strand $\beta$-barrel (`A:36–294`).

![Human VDAC2-BAK1 before and after Pairformer steering](before_after.png)

---

> [!IMPORTANT]
> **Live Referee Controls in Progress (H100 v2.3 — Species Selectivity & Loop-Breathing Box)**  
> Following atomic & biochemical peer review (`[Referee-Audit-1-2]`), **only the binary `VDAC2–BAK1` structural findings (1–3 below) are claimed as `HOLDS_STRONG`**:
> 1. **Mouse vs. Human `WEHI-9625` Species-Selectivity Test (`before_after.png` panel `c`):** While unsteered `Boltz-2` identified a composite interfacial pocket between `VDAC2 β8–β9 / β10–β11` and `BAK1`'s widened BH3 groove (`ipSAE = 0.781`), **`WEHI-9625` is biochemically active on MOUSE `mBAK1` and inactive on human `hBAK1`** (*van Delft et al. 2019*, `PMID:31591564`), and the human `Boltz-2` fold carries a `2.46 Å` `C50–Phe144.O` short contact plus overconfident `ipSAE = 0.748` on resistant `A171W`. Alignment of the `<= 3.8 Å` pocket reveals `7/7` `VDAC2` residues are identical between mouse and human, whereas **3 direct `BAK1` pocket-lining residues mutate in active mouse `mBAK1` (`hBAK1 Asn124 → mBAK1 Ser122 [2.96 Å]`, `Met96 → Leu94 [3.76 Å]`, and experimental `Site A` `Leu183 → Phe181 [3.77 Å]`)**. Multi-architecture H100 folds of physiological **`mVDAC2–mBAK1 + WEHI-9625`** and `Site A/B` chimeras are running right now.
> 2. **Hybrid `mVDAC2–hBAK1` Crosslink Construct & `β10–β11` Breathing:** Because `min(H1a, H1b)` static `Cβ–Cβ` distances reach `<= 8.0 Å` for `2/5` CuPhe disulfides (`Ile85 = 5.8 Å`, `Ser121 = 5.2 Å`) while `Asp84`/`Ser117` (`8.5–8.9 Å`) and `Glu92` (`11.0–13.0 Å`, already salt-bridged at `2.54 Å` to adjacent `Lys172`) require `±2.5 Å` local `β10–β11` hairpin breathing, we are folding the exact `mVDAC2 + hBAK1` experimental chimera (`PMC11098506`) + reciprocal salt-bridge swaps (`D169R/R88D`, `K172E/E92K`).

---

## Verified Structural Findings (`HOLDS_STRONG`) & Transparent Attribution

### 1. Bipartite `H1` Architecture, `9EIH` OMM Sidedness, & Active Falsification of `H2`
- **Clean Attribution (`T0` Consensus vs. Steering):** Unsteered `T0` already converged onto the **`H1a`** bipartite pose across `4 / 5` architectures (`OpenBind-0`, `Boltz-2`, `RoseTTAFold-3`, `Protenix-2`). **Pairformer attention steering uniquely contributed:** (i) active sustained-repulsion falsification of `H2` (`TM-tether-only`: `-5.0` effective triangle-attention repulsion across `B:1–180 ↔ A:160–182` was overpowered by co-evolutionary signal by recycle 6, snapping `A:169–173` back onto `BAK1`), (ii) rescuing `Chai-1` (`ipSAE: 0.013 → 0.500`, `α9` L-RMSD: **`14.87 → 1.00 Å`**) and repairing `Protenix-2` `T0` clashes, and (iii) discovering the hinge-rocked **`H1b`** deep-groove sub-state (`final_steered.cif`).
- **100% Physiological OMM Sidedness (`9EIH` Ground-Truth Superposition):** Aligning `ob0_h1a_consensus.cif` onto native human `VDAC2` inside cryo-EM `TOM–VDAC2–PINK1` (`9EIH`, **`1.23 Å` over `284` Cα**; OMM core `[-14, +14] Å`, `+Z` cytosol):
  - **Cytosolic Clamp (`+Z`):** `VDAC2` loops $\beta7\text{–}\beta8$ (`z = +17.7 Å`), $\beta8\text{–}\beta9$ (`F144`, `+17.1 Å`), and $\beta10\text{–}\beta11$ (`T167–A171–L175`, `+15.8..+16.7 Å`) project into the cytosol to insert **`Ala171`** into `BAK1`'s canonical $\alpha3\text{–}\alpha5$ BH3/NWGR groove (`z = +14.2..+45 Å`, zero bilayer intrusion), locked by twin salt bridges (**`VDAC2 Asp169 ↔ BAK1 Arg88` `2.87 Å`** and **`VDAC2 Lys172 ↔ BAK1 Glu92` `2.54 Å`**).
  - **Intramembrane Anchor & IMS Latch (`-Z`):** `BAK1 α9` (`B:188–205`, `0.56–1.23 Å` L-RMSD across all 5 models) packs *outside* the barrel wall (`r = 29.3 Å` vs. pore `18.6 Å`) along `VDAC2 β4–β8`, spanning `N → C` (`Cytosol +16.0 Å → IMS -15.2 Å`) to form a **`2.49 Å` IMS H-bond (`BAK1 Arg206 ↔ VDAC2 Gln101` at `z = -13.0 Å`)**.

### 2. The `20.1 Å` `D84–S117` Triangle-Inequality Proof & `Ile123` Burial Gating (`PMID:38696533`)
- Inside folded `BAK1`, `d(Asp84_Cβ – Ser117_Cβ) = 20.06 Å` (`> 16.0 Å`), mathematically proving no single static snapshot can place `VDAC2 Ala171(Cβ)` within `8.0 Å` of both `Asp84` and `Ser117`. Pivoting around the `BAK1 Gly186–Pro187` $\alpha8\text{–}\alpha9$ hinge rocks the cytosolic core by `9.0 Å` (`H1a ↔ H1b`) while keeping transmembrane `α9` pinned (`1.00 Å`).
- Negative control **`BAK1 Ile123C`** (`9.8–11.3 Å` `Cβ–Cβ`) fails to crosslink because its `Cα → Cβ` vector points **`147°` away (`cos = -0.84`, `14` buried heavy neighbors)** into the $\alpha5$ hydrophobic core — matching *Yuan et al. 2024* (`PMC11098506`) verbatim.

### 3. Atomic Mechanism of `VDAC2 A171L/I` Stabilization vs. `A171W` Steric Ejection
- **`A171L` / `A171I` (Stabilizing):** Fills the interfacial micro-cavity facing `BAK1 Tyr89` (`3.54 Å`) and `Gly126` (`3.41 Å`), gaining `+2` van der Waals contacts without steric strain.
- **`A171W` (Loss-of-Checkpoint):** Collides directly with `BAK1 Tyr89` (`2.54 Å`) and `Arg127` (`2.67 Å`), ejecting the `VDAC2 β10–β11` hairpin outward by `+1.1 to +2.2 Å` and explaining loss of `BAK1` sequestration in BN-PAGE and MOMP assays (`PMC11098506`).
