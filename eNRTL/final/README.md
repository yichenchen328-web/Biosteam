# eNRTL activity-coefficient package (final version)

A stand-alone Python implementation of the electrolyte NRTL (eNRTL) model for aqueous and mixed-solvent electrolyte solutions. It computes activity coefficients of solvents and ions, and mean ionic activity coefficients of salts.

- Model: Chen & Song (2004), unsymmetric convention (ions referenced to infinite dilution in water), Pitzer–Debye–Hückel long-range term, Born term for mixed solvents.
- Multi-salt systems: full derivative of the excess Gibbs energy following Bollas, Chen & Barton (2008), i.e. the ionic charge fractions are not held constant.
- Temperature dependence: `tau = a + b/T`, or the Clarke–Glew form used by Chen (1986).
- Status: research code, independent of BioSTEAM/thermosteam. It does not modify or require BioSTEAM.

## Folder contents

```
final/
  README.md              this file
  enrtl/                 the package
    __init__.py          public interface: ENRTL, parameters, SOLVENTS, BORN_RADIUS
    model.py             ENRTL class (the single entry point)
    core.py              local-composition (NRTL) and long-range (PDH) terms
    temperature.py       temperature dependence of tau, water density (Kell)
    solvents.py          solvent data, mixed-solvent properties, Born term, molality conversion
    parameters.py        literature parameter sets
    README.md            module and API reference
  examples/
    example_enrtl.py     three worked examples
```

## Requirements

Python 3 and NumPy. Nothing else.

## Quick start

Run the examples from any directory:

```bash
python final/examples/example_enrtl.py
```

To use the package in your own script, put the `final` folder on the Python path:

```python
import sys
sys.path.insert(0, r'path/to/eNRTL/final')

from enrtl import ENRTL, parameters as lit

model = ENRTL(
    solvents=['Water', 'Methanol'],                        # 1. solvents
    ions={'K+': 1, 'Cl-': -1},                             # 2. ions and charges
    parameters=lit.combine(lit.WATER_METHANOL,             # 3. binary parameters
                           lit.CHEN_SONG_2004_WATER,
                           lit.CHEN_SONG_2004_METHANOL),
    salts={'KCl': {'K+': 1, 'Cl-': 1}},                    # 4. salts (needed for molality input)
)

# Mean ionic activity coefficient, molality scale, 1 mol/kg KCl in 40 wt% methanol, 25 C
model.gamma_pm({'KCl': 1.0}, T=298.15, w_solvents={'Water': 0.6, 'Methanol': 0.4})
# -> {'KCl': 1.8052...}
```

## Inputs

**1. Solvents** — a list of names from `SOLVENTS` (currently `Water`, `Methanol`, `Ethanol`). `Water` must be included, because ions are referenced to infinite dilution in water. To add a solvent, add its molecular weight and dielectric-constant coefficients to `SOLVENTS` and its density to `solvent_density` in `solvents.py`.

**2. Ions** — a dict `{name: signed charge}`, e.g. `{'Na+': 1, 'SO4-2': -2}`. In mixed solvents each ion needs a Born radius in `BORN_RADIUS` (currently K+, Na+, Li+, H+, Cl-). A single solvent does not need Born radii.

**3. Parameters** — one dict holding all binary pairs. The shape of the key sets the pair type:

| Key | Pair type | Value |
|---|---|---|
| `('Water', 'Methanol')` | molecule–molecule | `(tau_12, tau_21, alpha)` |
| `('Water', ('K+', 'Cl-'))` | molecule–salt, **cation first** | `(tau_m_ca, tau_ca_m, alpha)` |
| `(('Na+', 'Cl-'), ('K+', 'Cl-'))` | salt–salt (must share an ion) | `(tau_12, tau_21, alpha)` |

Each `tau` can be a number or a temperature function:

- `('ab', a, b)` means `tau = a + b/T`;
- `('cg', dG/(R*theta), dH/(R*theta), dCp/R)` is the Clarke–Glew form of Chen (1986), theta = 298.15 K. Copy the numbers from the paper's table.

Notes:

- Missing pairs get `tau = 0` (no interaction information). A missing solvent–salt pair gives a warning.
- Pairs that name species not in the model are skipped and listed in `model.unused_parameters`, so a whole literature table can be passed in.
- Combine sets with `lit.combine(set_1, set_2, ...)`; later sets overwrite earlier ones. Use this to add your own fitted parameters.

Literature sets in `parameters.py`:

| Name | Content | Source |
|---|---|---|
| `WATER_METHANOL` | water–methanol NRTL, `tau = a + b/T`, alpha 0.3 | Chen & Song (2004) Table 1 |
| `CHEN_SONG_2004_WATER` | water–KCl, NaCl, LiCl, HCl, alpha 0.2 | Chen & Song (2004) Table 2 |
| `CHEN_SONG_2004_METHANOL` | methanol–KCl, NaCl, LiCl, HCl | Chen & Song (2004) Table 3 |
| `CHEN_1986_WATER` | water–NaCl, Na2SO4, Clarke–Glew temperature form | Chen (1986) Table 1 |

**4. Salts** — only needed for molality input: `{'KCl': {'K+': 1, 'Cl-': 1}, 'Na2SO4': {'Na+': 2, 'SO4-2': 1}}`. The numbers are stoichiometric coefficients; electroneutrality is checked.

## Outputs

**Molality input (most experimental data):**

```python
model.gamma_pm({'KCl': 1.0}, T=298.15, w_solvents={'Water': 0.6, 'Methanol': 0.4})
```

- molality in mol per kg of salt-free mixed solvent;
- `w_solvents`: salt-free mass fractions of the solvents (can be omitted for a single solvent);
- returns the molality-scale mean ionic activity coefficient of each salt.

**Mole-fraction input (true species):**

```python
x = model.x_from_molality({'KCl': 1.0}, {'Water': 0.6, 'Methanol': 0.4})   # or give x yourself
gamma = model.gamma(x, T=298.15)       # activity coefficient of every species
ln_gamma = model.ln_gamma(x, T=298.15)
```

- `x` follows the order of `model.names` = solvents (as given) + ions (as given); it must sum to 1 and be electroneutral;
- molecules use the symmetric convention (pure liquid), ions the unsymmetric convention (infinite dilution in water), both on the mole-fraction scale.

## Options

| Option | Default | Meaning |
|---|---|---|
| `born` | `True` | Born term in mixed solvents (zero, and skipped, for a single solvent) |
| `volume_rule` | `'chen_song_2004'` | mixed-solvent density as in the paper; `'ideal'` = ideal molar-volume mixing (as in IDAES and Aspen Plus) |
| `molality_rule` | `'chen_song_2004'` | conversion of gamma_pm to the molality scale in mixed solvents as in the paper (Eq. 71); `'consistent'` adds ln(M_s/M_w) |
| `reference_solvent` | `'Water'` | solvent of the ionic reference state |
| `alpha_default` | `0.2` | alpha for pairs that are not given |
| `warn_missing` | `True` | warn when a solvent–salt pair is missing |

All defaults follow Chen & Song (2004), so the paper's results are reproduced.

## Expected output of `examples/example_enrtl.py`

```
2. NaCl 1 mol/kg, Chen (1986) parameters
   T = 273.15 K   gamma_pm = 0.6308
   T = 298.15 K   gamma_pm = 0.6462
   T = 323.15 K   gamma_pm = 0.6485
   T = 348.15 K   gamma_pm = 0.6408
   T = 373.15 K   gamma_pm = 0.6258
3. KCl in water-methanol, 25 C (gamma_pm, molality scale)
   w_MeOH = 0.0   m = 0.1/0.5/1.0:  0.7690  0.6480  0.6031
   w_MeOH = 0.4   m = 0.1/0.5/1.0:  2.8975  2.1446  1.8052
   w_MeOH = 0.8   m = 0.1/0.5/1.0:  43.1405  22.8193  14.6072
```

## Validation summary

- Checked against the earlier development versions of the code (identical results) and against IDAES (single salt in water: identical local term).
- Same inputs give the same results as Aspen Plus ELECNRTL (KCl in water and in water–methanol, 25 °C). The remaining small differences come from input properties such as the dielectric constant of water. See `../datasets/aspen_random_validation_20points.md`.
- Differences from experimental data come from the model and the literature parameters, not from the implementation.

## Known limitations

- Methanol is treated as one molecule; the segment model of Chen & Song (2004) is not implemented yet.
- Salt–salt parameters default to zero; temperature parameters exist only for NaCl and Na2SO4 (Chen 1986).
- The Kell water-density correlation is valid up to about 150 °C.
- For several salts, results differ from Aspen Plus by design: Aspen's GMENRTL documentation holds the ionic charge fractions constant, this package uses the full derivative (Bollas et al. 2008).

## References

- C.-C. Chen, Y. Song, "Generalized electrolyte-NRTL model for mixed-solvent electrolyte systems", AIChE J. 50 (2004) 1928–1941.
- C.-C. Chen, "Representation of solid–liquid equilibrium of aqueous electrolyte systems with the electrolyte NRTL model", Fluid Phase Equilib. 27 (1986) 457–474.
- G. M. Bollas, C.-C. Chen, P. I. Barton, "Refined electrolyte-NRTL model: activity coefficient expressions for application to multi-electrolyte systems", AIChE J. 54 (2008) 1608–1624.
