# eNRTL vs. experimental data

Date: 2026-12-09. Model: the eNRTL package in `eNRTL/final/enrtl`. Parameters are taken from the literature without fitting: Chen & Song (2004) AIChE J. 50, 1928, Tables 1–3, and Chen (1986) Table 1 for NaCl at high temperature. All salt–salt parameters are zero. All key numbers are in `experiment_data_results.csv`; deviations are **model − experiment**.

## Results

1. **One salt, single solvent (NaCl–H₂O, 25 °C).** Compared to the evaluated data of Hamer & Wu (1972), the error of γ± ranges from +2.32 % (4 m) to −3.64 % (6 m), with an RMS relative deviation of 2.02 % over 6 points (0.1–6 mol/kg).

2. **A — One salt, mixed solvent (KCl–methanol–H₂O, 25 °C).**
   - Compared to Malahias & Popovych (1982), the RMS deviation of ln γ± is 0.088 (8.2 % in γ±) over 84 points at 0–90.2 wt% methanol.
   - The largest deviation, −18.4 %, is at 70.3 wt% methanol and 0.373 mol/kg (saturation).
   - The error grows with salt concentration rather than with methanol content. In pure water it is 0.026, mostly because Malahias' water data lie 0.9–4.4 % above Hamer & Wu.

3. **B — Two salts, single solvent (KCl–NaCl and LiCl–NaCl, 25 °C).** Compared to the excess Gibbs energies of mixing derived by Stern & Anderson (1964) at X = 0.5:
   - KCl–NaCl: the error is from −2.6 to +5.2 cal/mol (RMS 3.1 cal/mol, RT = 592.5 cal/mol), with the correct sign.
   - LiCl–NaCl: the model has the wrong sign (−26 to −36 cal/mol vs. +6.1 to +6.8 cal/mol; RMS 38 cal/mol), because all salt–salt parameters are zero.

4. **C — Two salts, single solvent at high temperature (NaCl + KCl, 382.76 and 413.47 K).**
   - Compared to the isopiestic data of Holmes, Baes & Mesmer (1979), the RMS error of the osmotic coefficient is 0.013 over 334 points (maximum 0.030).
   - The error grows with the KCl fraction y, from 0.002 at y ≈ 0.1 to 0.016–0.022 at y ≈ 0.8, because the KCl parameters are fixed at their 25 °C values (no temperature-dependent parameters are available for KCl).

5. **E — Code check (NaCl–KCl–H₂O, 4 mol/kg).** The code reproduces the published model curves of Bollas et al. (2008), Fig. 1, to within 0.0004 (Fig. 1a, original eNRTL) and 0.0006 (Fig. 1b, refined eNRTL) in log₁₀ γ±. Both are smaller than one pixel of the digitized figure (0.0008). This checks the implementation; it is not a comparison with experimental data.

## Data

| File | Source | Used for |
|---|---|---|
| `hamer_wu1972_table16_nacl.csv` | Hamer & Wu (1972) J. Phys. Chem. Ref. Data 1, 1047, Table 16 (p. 1067) | NaCl–H₂O |
| `malahias1982_table2.csv`, `malahias1982_table4.csv` | Malahias & Popovych (1982) J. Chem. Eng. Data 27, 105, Tables II and IV (pp. 107–108) | A |
| `stern1964_table2.csv` | Stern & Anderson (1964) J. Phys. Chem. 68, 2528, Table II (p. 2533) | B |
| `holmes1979_table1.csv` | Holmes, Baes & Mesmer (1979) J. Chem. Thermodyn. 11, 1035, Table 1 (pp. 1037–1039) | C |
| `bollas2008_fig1_lineA.csv` | Bollas, Chen & Barton (2008) AIChE J. 54, 1608, Fig. 1 line A (p. 1612), digitized | E |

Each file's header gives the table, page and units.

Notes on the data:
- **Hamer & Wu**: critically evaluated values, not single measurements.
- **Malahias (A)**: the values are the authors' fitted equation (eq. 7) evaluated on a molality grid up to saturation. The 100 wt% methanol set is excluded because eq. 7 does not reproduce the authors' Table IV.
- **Stern & Anderson (B)**: the authors derived these values from isopiestic data; they were not measured directly.
- **Holmes (C)**: 445 K and 474 K are not evaluated, because the water density correlation is valid only to 150 °C. For each point the "experimental" osmotic coefficient uses the model's NaCl reference solution.

## Scripts

- `validate_experimental.py`: parts A, B, C and E.
- `compare_nacl_hamer_wu.py`: NaCl–H₂O.

Both were written for the local project tree, with the data in `code/validation/data`. `compare_nacl_hamer_wu.py` uses the `enrtl` package. `validate_experimental.py` imports the step code (`code/step1_enrtl`, `code/step2_temperature`, `code/step3_mixed_solvent`). For A, B and C this gives the same numbers as the package. Part E's "refined" curve needs the Bollas (2008) correction, which the copies in `eNRTL/archive/steps` of this repository do not yet contain.
