# eNRTL vs. IDAES: five test systems

Date: 2026-12-09. All tests at 298.15 K. The eNRTL code is the package in `eNRTL/final/enrtl`. IDAES (idaes-pse commit 7809811) was actually run at every point, with the same τ, α, water dielectric constant, density and molar mass as eNRTL, the `Unsymmetric` reference state and true-species `Liq_log_gamma`. All numbers are in `IDAES_test_five_systems.csv`.

## Results

1. **One salt, single solvent (NaCl–H₂O).** The local-composition (NRTL) term is identical to IDAES; the difference in ln γ from the long-range (PDH) term is 9.4×10⁻⁵.

2. **Two salts, single solvent (NaCl + KCl–H₂O).** The current eNRTL (Bollas 2008 full derivative) agrees better with Robinson (1961) than IDAES:
   - RMS log₁₀ deviation (1–4 m): 0.0089 vs 0.0449 for trace KCl, and 0.0057 vs 0.0129 for trace NaCl;
   - maximum absolute deviation: 0.0139 vs 0.0657 (KCl), and 0.0080 vs 0.0166 (NaCl).

   The compared quantity is log₁₀ γ± of a salt present at trace level in the other salt minus its value in the pure salt solution, at the same total molality (Robinson's Table V, p. 667).

3. **One salt, mixed solvent (KCl–methanol–H₂O).** The local-composition term is identical to IDAES (≤ 1.4×10⁻¹⁵); the difference in ln γ from the long-range term is 0.012. The cause is the solvent molar-volume rule: eNRTL follows Chen & Song (2004), IDAES uses ideal molar volumes.

4. **Mean-activity-coefficient convention (Na₂SO₄, 1 m).**
   - With the same stoichiometric weighting, eNRTL and IDAES differ by less than 2×10⁻⁴ in ln γ± (1.7×10⁻⁴).
   - IDAES's default `Liq_log_gamma_appr` weights by |z| and is 0.76 lower.
   - Against Goldberg (1981) the deviation is −2.4 % (eNRTL 0.1991, Goldberg 0.2040).

5. **Gibbs–Duhem test (NaCl 1 m + KCl 1 m).** eNRTL gives a residual of 0, compared with ±0.03853 for the constant-Y IDAES formulation (±0.03772 for our code before the Bollas correction). A control with KCl lowered to 10⁻⁶ m (differences ≤ 6×10⁻⁸) confirms that the difference comes only from the multi-salt Y dependence.

## Files

| File | Content |
|---|---|
| `IDAES_test_five_systems.csv` | the numbers above, one per row, with the script and part each comes from |
| `compare_idaes.py` | eNRTL vs IDAES for tests 1–5 (parts 1, 2, 2b, 3, 4, 5a, 5b of its output) |
| `robinson1961_idaes_vs_enrtl.py` | test 2: eNRTL and IDAES vs Robinson (1961) |
| `robinson1961_table5.csv` | Robinson (1961) J. Phys. Chem. 65, 662, Table V (journal p. 667 = PDF p. 6) |

Parameters: Chen & Song (2004) AIChE J. 50, 1928, Tables 1–3; Chen (1986) Table 1 for Na₂SO₄. Salt–salt parameters are zero.

## How to run

Both scripts need an IDAES environment (`pip install -e .` in a clone of idaes-pse). They were written for the local project tree `code/validation/idaes_compare/`, with the package in `code/enrtl` and the Robinson table in `code/validation/data`.

`compare_idaes.py` also imports the step code (`code/step1_enrtl` etc.), which contains the Bollas correction. The copies in `eNRTL/archive/steps` are older, so its "current code" parts (2b, 5b) cannot be rerun from this repository alone.
