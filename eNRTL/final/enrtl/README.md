# enrtl package: user guide

Result of stage 4 (packaging, 2026-12-05). The functions written in steps 1–3 were copied into this package unchanged; the only new part is a single entry point, the `ENRTL` class. The old code and check scripts in the step folders are kept and were not modified.

## File structure

```
code\
  enrtl\                   <- the package itself
    __init__.py            public interface: ENRTL, parameters
    core.py                local-composition term + long-range term (from step 1, including the Bollas correction)
    temperature.py         temperature dependence of tau, water density (from step 2)
    solvents.py            solvent data, mixed-solvent properties, Born term, concentration conversion (from step 3)
    model.py               ENRTL class (new; it only calls the functions above in the right order)
    parameters.py          literature parameter tables (Chen & Song 2004 Tables 1–3, Chen 1986 Table 1)
  enrtl_tests\
    test_equivalence.py    packaging check: the new package must give the same results as steps 1–3
  examples\
    example_enrtl.py       three usage examples
```

## Input: four things

```python
import sys; sys.path.insert(0, r'F:\Chem Eng\Yoel research\eNRTL\code')
from enrtl import ENRTL, parameters as lit

model = ENRTL(
    solvents=['Water', 'Methanol'],                     # 1. solvents (molecules)
    ions={'K+': 1, 'Cl-': -1},                          # 2. ions and charges
    parameters=lit.combine(lit.WATER_METHANOL,          # 3. binary parameters
                           lit.CHEN_SONG_2004_WATER,
                           lit.CHEN_SONG_2004_METHANOL),
    salts={'KCl': {'K+': 1, 'Cl-': 1}},                 # 4. which ions make up each salt (only needed for molality input)
)
```

**1. Solvents**: names must be in `solvents.SOLVENTS`; currently Water, Methanol and Ethanol. Water must be included, because the ionic reference state is "infinite dilution in water". To add a new solvent, add its molecular weight and the three dielectric-constant coefficients to `SOLVENTS`, and its density to `solvent_density`.

**2. Ions**: a dict {name: signed charge}, e.g. `{'Na+': 1, 'SO4-2': -2}`. To use the Born term in a mixed solvent, every ion needs a radius in `BORN_RADIUS`; a single solvent does not need one.

**3. Parameters**: one dict holding all binary pairs. The shape of the key sets the pair type:

| Key | Type | Value |
|---|---|---|
| `('Water', 'Methanol')` | molecule–molecule | (τ_12, τ_21, α), τ_12 = molecule 1 around molecule 2 |
| `('Water', ('K+', 'Cl-'))` | molecule–salt, **cation first** | (τ_m,ca, τ_ca,m, α) |
| `(('Na+', 'Cl-'), ('K+', 'Cl-'))` | salt–salt (must share a common ion) | (τ_12, τ_21, α) |

τ can be a number or temperature-dependent: `('ab', a, b)` means τ = a + b/T; `('cg', ΔG/Rθ, ΔH/Rθ, ΔCp/R)` is the Clarke–Glew form of Chen (1986) — copy the numbers straight from the paper's table.
- Pairs that are not given get τ = 0, i.e. "no interaction information". A missing solvent–salt pair produces a warning.
- Pairs in the parameter table that involve species not in this model are skipped automatically (listed in `model.unused_parameters`), so a whole literature table can be passed in directly.
- Write your own fitted parameters as a dict in the same format and merge them with `lit.combine(literature_table, your_table)`; later tables overwrite earlier ones.

**4. Salts**: `{'KCl': {'K+': 1, 'Cl-': 1}, 'Na2SO4': {'Na+': 2, 'SO4-2': 1}}`; the numbers are stoichiometric coefficients. The program checks electroneutrality.

## Calculation: two kinds of input

**Option A: molality (most common for experimental data)**

```python
model.gamma_pm({'KCl': 1.0}, T=298.15, w_solvents={'Water': 0.6, 'Methanol': 0.4})
# -> {'KCl': 1.8052...}
```
- Concentration unit: mol / kg of **mixed solvent** (salt-free);
- `w_solvents`: salt-free solvent mass fractions. Can be omitted when there is only one solvent;
- Returns the mean ionic activity coefficient of each salt (molality scale).

**Option B: mole fractions of the true species (the way BioSTEAM would call it later)**

```python
x = model.x_from_molality({'KCl': 1.0}, {'Water': 0.6, 'Methanol': 0.4})   # or give x yourself
gamma = model.gamma(x, T=298.15)        # activity coefficient of every species, in the order of model.names
ln_gamma = model.ln_gamma(x, T=298.15)
```
- Order of `x` = `model.names` = solvents (in the given order) + ions (in the given order); it must sum to 1 and be electroneutral;
- Molecules use the symmetric reference state (pure liquid), ions the unsymmetric reference state (infinite dilution in water), both on the mole-fraction scale.

## Options (set when creating the model)

| Option | Default | Effect | Note |
|---|---|---|---|
| `born` | True | Adds the Born term in mixed solvents; for a single solvent it is zero anyway and is skipped | project decision D-2 |
| `volume_rule` | `'chen_song_2004'` | Mixed-solvent density: paper Eq. 62; `'ideal'` = ideal molar-volume mixing (as in IDAES) | D-3, I-7 |
| `molality_rule` | `'chen_song_2004'` | Conversion of γ± to the molality scale in mixed solvents: paper Eq. 71; `'consistent'` adds ln(M_s/M_W) | I-9 |
| `reference_solvent` | `'Water'` | Solvent in which the ionic reference state is defined | |
| `alpha_default` | 0.2 | α for pairs that are not given | |
| `warn_missing` | True | Warn when a solvent–salt pair is missing | |

All defaults follow the paper, so Chen & Song (2004) is reproduced.

(D-x and I-x refer to entries in the author's project decision and issue logs.)

## Differences from steps 1–3

- Step 1 used a fixed water density of 0.997 g/cm³; the package uses Kell (1975) throughout, which gives 0.997045 at 25 °C. Therefore pure-water results at 25 °C differ from step 1 by about 2e-5 (relative) and agree exactly with steps 2 and 3.
- The Born term is no longer computed for a single solvent (it was zero before as well), so ions without a Born radius, such as SO4²⁻, can be used in pure water.
- Two new options, `volume_rule` and `molality_rule`; their defaults equal the previous behaviour.

## Packaging check

Run `python enrtl_tests\test_equivalence.py` (or `python -m pytest enrtl_tests -q`) in the `code` folder; it should report 5/5:
1. Mixed solvent, two salts, three temperatures: identical to step 3 (difference 0);
2. Pure water, NaCl + Na2SO4, 0–100 °C: agrees with step 2 (difference < 1e-15);
3. Pure water, 25 °C: differs from step 1 by 1.7e-5 (only from the water density);
4. The three options behave correctly;
5. Wrong input raises errors (unknown solvent, no water, anion written first, salt not electroneutral, x not electroneutral).

The output of `examples\example_enrtl.py` matches the expected values recorded in `interface.md` digit for digit (NaCl vs temperature 0.6308…0.6258; KCl in water–methanol 0.7690…14.6072).

Note: `enrtl_tests\` and the step 1–3 folders are in the author's local development folder and are not included in this repository; the step code is in `../../archive/steps/` (older version, without the Bollas correction).
