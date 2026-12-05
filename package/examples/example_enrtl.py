"""
How to use the enrtl package: three typical inputs.
Run from anywhere:  python example_enrtl.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the 'code' folder

from enrtl import ENRTL, parameters as lit

# ------------------------------------------------------------------ 1. one salt in water, 25 C
nacl = ENRTL(
    solvents=['Water'],
    ions={'Na+': 1, 'Cl-': -1},
    parameters=lit.CHEN_SONG_2004_WATER,              # Chen & Song (2004) Table 2
    salts={'NaCl': {'Na+': 1, 'Cl-': 1}},
)
print('1. NaCl in water, 25 C (molality-scale gamma_pm)')
for m in (0.1, 1.0, 4.0):
    print(f'   m = {m:3.1f} mol/kg   gamma_pm = {nacl.gamma_pm({"NaCl": m}, T=298.15)["NaCl"]:.4f}')

# ------------------------------------------------------------------ 2. temperature dependence
nacl_T = ENRTL(['Water'], {'Na+': 1, 'Cl-': -1}, lit.CHEN_1986_WATER,
               salts={'NaCl': {'Na+': 1, 'Cl-': 1}})
print('2. NaCl 1 mol/kg, Chen (1986) parameters')
for T in (273.15, 298.15, 323.15, 348.15, 373.15):
    print(f'   T = {T:6.2f} K   gamma_pm = {nacl_T.gamma_pm({"NaCl": 1.0}, T)["NaCl"]:.4f}')

# ------------------------------------------------------------------ 3. mixed solvent, two salts
model = ENRTL(
    solvents=['Water', 'Methanol'],
    ions={'Na+': 1, 'K+': 1, 'Cl-': -1},
    parameters=lit.combine(lit.WATER_METHANOL, lit.CHEN_SONG_2004_WATER, lit.CHEN_SONG_2004_METHANOL),
    salts={'NaCl': {'Na+': 1, 'Cl-': 1}, 'KCl': {'K+': 1, 'Cl-': 1}},
)
print('3. KCl in water-methanol, 25 C (gamma_pm, molality scale)')
for wm in (0.0, 0.4, 0.8):
    row = [model.gamma_pm({'KCl': m}, 298.15, {'Water': 1 - wm, 'Methanol': wm})['KCl'] for m in (0.1, 0.5, 1.0)]
    print(f'   w_MeOH = {wm:.1f}   m = 0.1/0.5/1.0:  ' + '  '.join(f'{g:.4f}' for g in row))

# the same model, but with mole fractions in and every species out
x = model.x_from_molality({'NaCl': 0.5, 'KCl': 0.5}, {'Water': 0.7, 'Methanol': 0.3})
g = model.gamma(x, 298.15)
print('   NaCl 0.5 + KCl 0.5 mol/kg in 30 wt% methanol:')
for name, xi, gi in zip(model.names, x, g):
    print(f'     {name:9s} x = {xi:.5f}   gamma = {gi:.5f}')
