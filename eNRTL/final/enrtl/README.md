# `enrtl` — module and API reference

This folder is the Python package. For an overview, installation and a quick start, see [`../README.md`](../README.md). This page describes what is inside the package, the public interface, the conventions and the built-in data.

## Modules

| Module | Content |
|---|---|
| `__init__.py` | Public interface: `ENRTL`, `split_parameters`, `parameters`, `SOLVENTS`, `BORN_RADIUS` |
| `model.py` | `ENRTL` class — the single entry point. It checks the input and assembles the activity coefficient from the terms below |
| `core.py` | Local-composition (NRTL) term with the full composition derivative of Bollas et al. (2008); Pitzer–Debye–Hückel long-range term; physical constants |
| `temperature.py` | Temperature dependence of the binary parameters; liquid water density (Kell 1975) |
| `solvents.py` | Pure-solvent data, mixed-solvent properties, Born term, conversion between molality and mole fraction, molality-scale mean ionic activity coefficient |
| `parameters.py` | Literature parameter sets and `combine()` |

Only `ENRTL` and the data in `parameters`, `SOLVENTS` and `BORN_RADIUS` are meant to be used directly. The functions in `core.py`, `temperature.py` and `solvents.py` are internal building blocks.

## The `ENRTL` class

```python
ENRTL(solvents, ions, parameters=None, salts=None, born=True,
      volume_rule='chen_song_2004', molality_rule='chen_song_2004',
      reference_solvent='Water', alpha_default=0.2, warn_missing=True)
```

| Argument | Type | Meaning |
|---|---|---|
| `solvents` | list of str | Molecular species; names from `SOLVENTS`. Must contain the reference solvent |
| `ions` | dict {name: charge} | Ions with signed integer charges, e.g. `{'Na+': 1, 'SO4-2': -2}` |
| `parameters` | dict | Binary parameters (format below) |
| `salts` | dict {salt: {ion: stoichiometric number}} | Only needed for molality input, e.g. `{'KCl': {'K+': 1, 'Cl-': 1}}` |
| `born` | bool | Add the Born term in mixed solvents |
| `volume_rule` | `'chen_song_2004'` or `'ideal'` | Mixed-solvent density in the long-range term: Chen & Song (2004) Eq. 62, or ideal molar-volume mixing |
| `molality_rule` | `'chen_song_2004'` or `'consistent'` | Conversion of the mean ionic activity coefficient to the molality scale in mixed solvents: Chen & Song (2004) Eq. 71, or the same plus ln(M_s/M_w), which keeps the molality scale consistent with the water reference state |
| `reference_solvent` | str | Ions are referenced to infinite dilution in this solvent |
| `alpha_default` | float | Non-randomness factor for pairs that are not given |
| `warn_missing` | bool | Warn when a solvent–salt pair has no parameters |

Defaults follow Chen & Song (2004).

**Attributes:** `names` (species order: solvents, then ions, as given), `z` (charges in that order), `unused_parameters` (parameter keys that were skipped because they name species not in the model).

**Methods:**

| Method | Input | Returns |
|---|---|---|
| `ln_gamma(x, T)` | true-species mole fractions `x` (order of `names`, sum 1, electroneutral); `T` in K | array of ln γ for every species |
| `gamma(x, T)` | same | array of γ |
| `x_from_molality(molalities, w_solvents=None)` | `{salt: m}` in mol per kg of salt-free mixed solvent; salt-free solvent mass fractions (dict or list; may be omitted for one solvent) | array `x` in the order of `names` |
| `gamma_pm(molalities, T, w_solvents=None)` | as above, plus `T` | `{salt: γ±}`, molality scale. A salt with m = 0 gets its trace value |

## Conventions

- **Reference states:** molecules — pure liquid (symmetric); ions — infinite dilution in the reference solvent, water by default (unsymmetric).
- **Scales:** `ln_gamma` and `gamma` are on the mole-fraction scale for the true (dissociated) species; `gamma_pm` is on the molality scale.
- **Units:** temperature in K; molality in mol per kg of salt-free mixed solvent; solvent fractions are salt-free mass fractions.
- **Complete dissociation:** no ion pairing or speciation; salts are fully dissociated.

## Parameter format

One dict holds all binary pairs. The shape of the key sets the pair type:

| Key | Pair type | Value |
|---|---|---|
| `('Water', 'Methanol')` | molecule–molecule | `(tau_12, tau_21, alpha)`; tau_12 = molecule 1 around molecule 2 |
| `('Water', ('K+', 'Cl-'))` | molecule–salt, cation first | `(tau_m_ca, tau_ca_m, alpha)` |
| `(('Na+', 'Cl-'), ('K+', 'Cl-'))` | salt–salt; the salts must share one ion | `(tau_12, tau_21, alpha)` |

Each `tau` is a number or a temperature function:

- `('ab', a, b)`: tau = a + b/T
- `('cg', dG/(R θ), dH/(R θ), dCp/R)`: Clarke–Glew form of Chen (1986), θ = 298.15 K

Missing pairs get tau = 0 (no interaction information); a missing solvent–salt pair gives a warning. Use `parameters.combine(set_1, set_2, ...)` to merge sets; later sets overwrite earlier keys.

## Built-in data

**Parameter sets** (`parameters.py`): `parameters.py` works as a parameter database. Besides the literature sets listed below, users can add their own sets to this file (for example parameters fitted to their own data) in the same format, and use them together with the literature sets through `combine()`.

| Name | Content | Source |
|---|---|---|
| `WATER_METHANOL` | water–methanol NRTL, tau = a + b/T, alpha 0.3 | Chen & Song (2004) Table 1 |
| `CHEN_SONG_2004_WATER` | water–KCl, NaCl, LiCl, HCl at 25 °C, alpha 0.2 | Chen & Song (2004) Table 2 |
| `CHEN_SONG_2004_METHANOL` | methanol–KCl, NaCl, LiCl, HCl at 25 °C (methanol as one molecule), alpha 0.2 | Chen & Song (2004) Table 3 |
| `CHEN_1986_WATER` | water–NaCl and water–Na2SO4, Clarke–Glew temperature form, alpha 0.2 | Chen (1986) Table 1 |

**Solvents** (`SOLVENTS`): Water, Methanol, Ethanol, each with its molecular weight and dielectric constant ε(T) = A + B(1/T − 1/C); the dielectric-constant coefficients are from Chen & Song (2004) Table 1. Densities: water from Kell (1975); methanol and ethanol from linear fits to handbook data (about 0.5 % between 0 and 60 °C).

**Born radii** (`BORN_RADIUS`, m): K⁺ 2.172e-10, Na⁺ 1.680e-10, Li⁺ 1.316e-10, H⁺ 1.316e-10, Cl⁻ 1.937e-10, from Chen & Song (2004) Table 1 (Rashin & Honig 1985).

**Long-range term:** closest-approach parameter ρ = 14.9; constants in cgs units, as in Chen & Song (2004).

## Input checks

The constructor raises an error for: an unknown solvent; a missing reference solvent; an ion with charge 0; a parameter key with the wrong roles (for example the anion written first); a salt–salt pair without a common ion; a salt that is not electroneutral; missing Born radii when the Born term is needed. `ln_gamma` checks that `x` has the right length, sums to 1 and is electroneutral.

## Behaviour to be aware of

- The Born term is applied only when there is more than one solvent (it is zero for a single solvent), so ions without a Born radius, such as SO4²⁻, can be used in pure water.
- The Kell water-density correlation is valid up to about 150 °C.
- With several salts, the ionic activity coefficients use the full composition derivative (Bollas et al. 2008). Implementations that hold the ionic charge fractions constant, such as the original Chen & Song (2004) expressions, give different values for mixed electrolytes; for a single salt the results are identical.

## Extending

- **New solvent:** add its molecular weight and dielectric-constant coefficients to `SOLVENTS`, and a density expression to `solvent_density` in `solvents.py`.
- **New ion in mixed solvents:** add its Born radius to `BORN_RADIUS`.
- **New parameters:** write a dict in the format above and merge it with `combine()`; keep fitted parameters in a separate set so that literature values stay unchanged.

## References

- C.-C. Chen, Y. Song, AIChE J. 50 (2004) 1928–1941.
- C.-C. Chen, Fluid Phase Equilib. 27 (1986) 457–474.
- G. M. Bollas, C.-C. Chen, P. I. Barton, AIChE J. 54 (2008) 1608–1624.
- G. S. Kell, J. Chem. Eng. Data 20 (1975) 97–105.
- A. A. Rashin, B. Honig, J. Phys. Chem. 89 (1985) 5588–5593.
