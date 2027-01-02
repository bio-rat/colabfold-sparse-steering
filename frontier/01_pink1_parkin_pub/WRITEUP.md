# Frontier #01: Human `PINK1 – Parkin (PRKN) – pUb` Mitophagy Activation Complex

**Status:** `LIVE — Referee Controls v2.3 Running` · **Experimental Co-Structures in PDB (All Species):** **`0`** (`Q9BXM7 ∩ O60260 = 0`, verified Jan 2, 2027)  
**Construct (`1,076` native PTM tokens):** Human `PINK1` `115–581` (`Chain A`, `pSer228`/`SEP114`, `pSer402`/`SEP288`) + full-length human `Parkin` `1–465` (`Chain B`) + `pSer65-Ubiquitin` `1–76` (`Chain C`, `SEP65`) + **`8 Zn²⁺` + `2 Mg²⁺` + `ATP`**.

**Files in this package:**
- `unsteered_t0.cif` — Unsteered `OpenBind-0` baseline (`T0`, trapped in premature `6GLC` `Ubl–RING0` product-mimic lock; `Ubl ipSAE = 0.000`, `d(Ser65–ATP γ-P) = 23.9 Å`).
- `final_steered.cif` — Clash-free catalytic Michaelis complex (`OpenBind-0` warmup latch release + `26` completely unbiased zero-bias clean-tail recycles, `OB0_cat_nocore_s71_0`: **`0` heavy-atom interchain pairs `< 2.2 Å`**, `min_dist = 2.25 Å`, **`8/8 Zn²⁺`**, **`2/2 Mg²⁺`**, `Ubl ipSAE = 0.509`, **`d(Ser65_OG–ATP γ-P) = 4.34 Å`**, **`d(Ser65_OG–Asp362) = 2.82 Å`**, **`158.0°` in-line attack**).
- `before_after.png` — Visual overview of `T0` product-mimic trap (`a`), steered 26-clean-recycle rescue (`b`), and active-site / candidate encounter-clamp close-ups (`c`).
- `final_view.pse` — Interactive PyMOL session aligning `unsteered_t0.cif` and `final_steered.cif` on `PINK1` kinase (`Chain A`) with catalytic distances and `8 Zn²⁺ · 2 Mg²⁺ · ATP` coordination highlighted.

![Human PINK1-Parkin-pUb before and after Pairformer latch-release steering](before_after.png)

---

> [!IMPORTANT]
> **Live Referee Controls in Progress (H100 v2.3 — Transparent Audit Box)**  
> Following atomic & literature peer review (`[Referee-Audit-1-2]`), **only Findings 1 & 2 below are claimed as `HOLDS_STRONG`**. The candidate `H2-RING1` secondary encounter clamp shown in `before_after.png` (`b` and `c`, top inset: `PINK1 pSer402 ↔ Parkin R275/R314/Y318` + `PINK1 R426 ↔ Parkin E370`) is currently classified as **`PLAUSIBLE_NEEDS_CONTROL`** while two surgical H100 control panels finish:
> 1. **Token-Matched (`1,067`-Token) 5-Seed `Ser402` & Exosite Panel:** *Narendra et al. 2013* (`PMC3674799`) demonstrated that `PINK1 S402A` is a 37 °C thermal-stability mutant and that non-phosphorylatable **`PINK1 S402N`** restores WT Parkin recruitment at 37 °C (and experimental `9EIH` / `6EQI` carry unphosphorylated `Ser402`). Moreover, dropping `SEP402 → ALA402` shifts AF3 token count (`1,076 → 1,067`). We are running exact `1,067`-token-matched 5-seed (`71..75`) comparisons of `WT-SER402`, `S402N`, `S402E`, `S402A`, and `S228A` alongside `1,076`-token 5-seed reciprocal swap `PINK1 R426E + PRKN E370R`.
> 2. **`9EIH` (`TOM–VDAC2–PINK1`) OMM Bilayer Clearance & `αN`-Tilt Check:** Superposing `PINK1` onto native human `PINK1–TOM–VDAC2` (`9EIH`, `1.35 Å` over `275` Cα; OMM bilayer `[-14, +14] Å`) confirms that tethered `Ubl` catalysis (`H1`, packaged here as `final_steered.cif`) sits high in the cytosol (**`z = +40.5 to +62.6 Å`, `0` OMM or `VDAC2`/`TOM20` clashes at `0°` tilt**), whereas tight `H2-RING1` core docking plunges `Parkin Core`/`pUb` into the OMM plane unless `PINK1` undocks from `TOM20/VDAC2` and tilts `~25–35°` on its `αN` (`115–155`) helical linker. This folder will update in-place once H100 controls clear referee sign-off.

---

## Verified Structural Findings (`HOLDS_STRONG`)

### 1. Why Unsteered Co-Folding Fails: Premature `6GLC` `Ubl–RING0` Product-Mimic Lock
- Across **`20 / 20`** unsteered `T0` predictions (`OpenBind-0` `0/15`, `Boltz-2` `0/5`) and **`0 / 70`** no-latch controls, co-folding fails (`Ubl ipSAE = 0.000`, `d(Ser65–ATP γ-P) = 19.3–77.0 Å`) because `pUb`-binding straightens `Parkin RING1` helix H3 and vacates `RING0` (`K161/R163/K211`), inducing *unphosphorylated* `Parkin Ubl` (`1–76`) to snap prematurely into the `6GLC` `pUbl–RING0` product pocket before `PINK1` can phosphorylate `Ser65`.
- **Zero-Positive-Bias Rescue (`H0`):** Applying a warmup-only (`recycles 0..5`) negative exclusion across the intramolecular `Ubl ↔ RING0/RING1` latch (`B:1-76 ↔ B:141-325`) with **zero positive `PINK1–Parkin` attraction bias** followed by **`26` completely unbiased clean-tail recycles** spontaneously rescues ternary assembly (`5/5` samples in `OpenBind-0`, lifting `Ubl ipSAE` from **`0.000 → 0.603`**).

### 2. Canonical $\beta5$ Register (`Zero Ub-CR Slippage`) & Clash-Free Metalloenzyme Michaelis Geometry
- **No $\beta5$-Strand Slippage Needed for `Parkin Ubl`:** Unlike isolated Ubiquitin (which requires C-terminal $\beta5$-strand retraction into `Ub-CR` to expose `Ser65`), **`145 / 145`** steered catalytic structures across `OpenBind-0`, `AlphaFold 3`, `Protenix-2`, `Boltz-2`, and `RoseTTAFold-3` retain a **100% canonical $\beta5$ backbone H-bond register** (`Phe4–Val67 = 2.90–2.99 Å`, `Arg6–Ile69 = 2.91–3.06 Å`; `Ubl@PINK1` Cα RMSD `1.63–2.82 Å` across 4 models). `Parkin Ubl` presents `Ser65` directly into `PINK1`'s catalytic cleft via a local `+0.35–0.88 Å` `Asp62–Ile66` turn extension cradled by `PINK1 Insert-3`.
- **Atomic Metalloenzyme & Phosphoryl-Transfer Receipt (`final_steered.cif`):**
  - **Catalytic triad alignment:** `d(Ubl Ser65_OG – ATP γ-P) = 4.34 Å`, `d(Ser65_OG – PINK1 Asp362 catalytic base) = 2.82 Å`, `Oγ–Pγ–O3β` in-line angle **`158.0°`**, **`0` heavy-atom interchain pairs `< 2.2 Å`** (`min_dist = 2.25 Å`).
  - **Intact cofactors:** All **`8 / 8` structural `Zn²⁺` ions** across `RING0–RING1–IBR–RING2` maintain tetrahedral Cys/His coordination (`2.00–2.55 Å`; `Parkin Core` matches experimental `pUb`-bound human Parkin `5N2W` at **`0.85–1.02 Å` Cα RMSD**), and both **`Mg²⁺` ions** coordinate `ATP` phosphates + `DFG Asp384` (`2.14–2.33 Å`) + `Asn367` (`1.95–2.02 Å`).

---

## Falsifiable Wet-Lab Experimental Tests

1. **Isolated `Parkin Ubl (1–76)` Reciprocal Salt-Bridge Swap (`PINK1 D297R ↔ Ubl R42E`):** Tests the `Insert-3` / `Ubl` catalytic cradle directly via $k_{\text{cat}}/K_M$ phosphorylation kinetics. *(Must be assayed on **isolated recombinant `Ubl (1–76)`**, because in full-length Parkin `R42E` disrupts autoinhibition and acts as a strong gain-of-function variant per the 2026 EMBO J 9,205-variant Parkin DMS `PMC13873901`.)*
2. **Discriminating `H1` (OMM-Clear Tethered `Ubl`) vs. `H2-RING1` (Secondary Core Clamp):** Assay clean, non-autoinhibitory reciprocal surface charge swaps **`PINK1 R426E ↔ Parkin IBR E370R`** and **`Parkin R314E`** (`RING1` helix H3, non-contacting `pUb`) comparing soluble `PINK1` vs. `TOM–VDAC2`-anchored `PINK1` proteoliposomes (`9EIH` context). *(Note: clinical PD variant `PRKN R275W` acts primarily via `RING1` VAMP-seq proteasomal abundance collapse in endogenous neurons while retaining near-WT activation when overexpressed in `PMC13873901`.)*
