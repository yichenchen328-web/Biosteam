"""
NaCl-H2O, 298.15 K: current enrtl package (Bollas 2008 version; for a single salt identical to
Chen & Song 2004) vs. the critically evaluated data of Hamer & Wu (1972), point by point.
Model accuracy against experiment: errors are reported, there is no pass/fail.

Experiment: validation/data/hamer_wu1972_table16_nacl.csv = Hamer & Wu, J. Phys. Chem. Ref. Data 1,
1047 (1972), Table 16, journal p. 1067 (PDF p. 22). Molality-scale gamma_pm at 25 C.
Model: enrtl.ENRTL(['Water'], {'Na+': 1, 'Cl-': -1}), Chen & Song (2004) Table 2 water-NaCl
tau_m,ca = 8.886, tau_ca,m = -4.549, alpha = 0.2 (not refitted), born=False (single solvent: 0 anyway),
volume_rule='chen_song_2004', molality_rule='chen_song_2004'  ->  gamma_pm_m = gamma_pm * x_w.
Residual = model - experiment.

IDAES (optional column): same true-species mole fractions, same tau/alpha, same water eps, density
and molar mass as the enrtl package uses at 298.15 K, 'Unsymmetric' reference state (ions at infinite
dilution in water), true-species Liq_log_gamma; gamma_pm_m = exp((ln g_Na + ln g_Cl)/2) * x_w, the
same definition as for the enrtl column. IDAES is run at every point; if IDAES cannot be imported the
column is left out (never estimated).

Run from this folder:  python compare_nacl_hamer_wu.py
Writes nacl_hamer_wu_298K.txt and nacl_hamer_wu_298K.csv next to this script.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, CODE)
from enrtl import ENRTL, solvents          # noqa: E402

T = 298.15
TAU = (8.886, -4.549, 0.2)
NAMES = ['Water', 'Na+', 'Cl-']
Z = [0, 1, -1]
DATA = os.path.join(CODE, 'validation', 'data', 'hamer_wu1972_table16_nacl.csv')


def read_data():
    with open(DATA, newline='') as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    return [(float(r['m']), float(r['gamma_pm'])) for r in rows]


def build_idaes(M_s, d_s, eps_s):
    """Return a function x -> true-species ln gamma [Water, Na+, Cl-] from IDAES, or None."""
    try:
        import pyomo.environ as pyo
        from idaes.core import AqueousPhase, Solvent, Apparent, Anion, Cation
        from idaes.models.properties.modular_properties.eos.enrtl import ENRTL as IdaesENRTL
        from idaes.models.properties.modular_properties.eos.enrtl_reference_states import Unsymmetric
        from idaes.models.properties.modular_properties.base.generic_property import (
            GenericParameterBlock, StateIndex)
        from idaes.models.properties.modular_properties.state_definitions import FTPx
        from idaes.models.properties.modular_properties.pure.electrolyte import relative_permittivity_constant
        import idaes.logger as idaeslog
    except ImportError:
        return None, None
    idaeslog.getLogger('idaes').setLevel(idaeslog.ERROR)
    dens = d_s * 1000 / (M_s / 1000)                       # mol/m3
    comps = {'H2O': {'type': Solvent,
                     'dens_mol_liq_comp': lambda b, *a, **k: dens * pyo.units.mol / pyo.units.m ** 3,
                     'relative_permittivity_liq_comp': relative_permittivity_constant,
                     'parameter_data': {'mw': (M_s / 1000, pyo.units.kg / pyo.units.mol),
                                        'relative_permittivity_liq_comp': eps_s}},
             'Na+': {'type': Cation, 'charge': 1}, 'Cl-': {'type': Anion, 'charge': -1},
             'NaCl': {'type': Apparent, 'dissociation_species': {'Na+': 1, 'Cl-': 1}}}
    cfg = {'components': comps,
           'phases': {'Liq': {'type': AqueousPhase, 'equation_of_state': IdaesENRTL,
                              'equation_of_state_options': {'reference_state': Unsymmetric}}},
           'base_units': {'time': pyo.units.s, 'length': pyo.units.m, 'mass': pyo.units.kg,
                          'amount': pyo.units.mol, 'temperature': pyo.units.K},
           'state_definition': FTPx, 'state_components': StateIndex.true,
           'pressure_ref': 1e5, 'temperature_ref': 300,
           'parameter_data': {'Liq_tau': {('H2O', 'Na+, Cl-'): TAU[0], ('Na+, Cl-', 'H2O'): TAU[1]},
                              'Liq_alpha': {('H2O', 'Na+, Cl-'): TAU[2]}}}
    m = pyo.ConcreteModel()
    m.params = GenericParameterBlock(**cfg)
    m.state = m.params.build_state_block([1])
    st = m.state[1]
    st.temperature.set_value(T)

    def lng(x):
        for n, xi in zip(['H2O', 'Na+', 'Cl-'], x):
            st.mole_frac_phase_comp['Liq', n].set_value(xi)
        return np.array([pyo.value(st.Liq_log_gamma[n]) for n in ['H2O', 'Na+', 'Cl-']])
    import idaes
    return lng, getattr(idaes, '__version__', '?')


def stats(res, ms):
    res = np.asarray(res)
    i = int(np.argmax(np.abs(res)))
    return float(np.sqrt(np.mean(res ** 2))), float(np.mean(np.abs(res))), float(res[i]), ms[i]


def main():
    data = read_data()
    ms = [m for m, _ in data]
    model = ENRTL(['Water'], {'Na+': 1, 'Cl-': -1}, parameters={('Water', ('Na+', 'Cl-')): TAU},
                  salts={'NaCl': {'Na+': 1, 'Cl-': 1}}, born=False, volume_rule='chen_song_2004',
                  molality_rule='chen_song_2004', warn_missing=False)
    x1 = model.x_from_molality({'NaCl': 1.0})
    M_s, d_s, eps_s = solvents.solvent_properties(x1, np.array(Z, float), NAMES, T)
    idaes_lng, idaes_ver = build_idaes(M_s, d_s, eps_s)

    lines, rows = [], []

    def out(s=''):
        print(s)
        lines.append(s)

    out('NaCl-H2O, 298.15 K: current enrtl vs Hamer & Wu (1972) Table 16 (journal p. 1067, PDF p. 22)')
    out(f'enrtl: Chen & Song (2004) Table 2 water-NaCl tau = {TAU[0]}, {TAU[1]}, alpha = {TAU[2]}; '
        "born=False, volume_rule='chen_song_2004', molality_rule='chen_song_2004'")
    out(f'water properties used by enrtl (and given to IDAES): M = {M_s:.4f} g/mol, d = {d_s:.6f} g/cm3, '
        f'eps = {eps_s:.4f}')
    out('IDAES: ' + (f'idaes {idaes_ver}, Unsymmetric reference, true species, Liq_log_gamma'
                     if idaes_lng else 'not available in this environment -> column omitted'))
    out('gamma_pm_m = exp((ln g_Na + ln g_Cl)/2) * x_w for both models. resid = model - experiment.')
    out('')
    hdr = '   m    exp      enrtl      resid    rel%    log10(mod/exp)'
    if idaes_lng:
        hdr += ' |  IDAES      resid    rel%    log10(mod/exp)'
    out(hdr)
    res = {'enrtl': {'abs': [], 'rel': [], 'log': []}, 'IDAES': {'abs': [], 'rel': [], 'log': []}}
    check_api = 0.0
    for m, g_exp in data:
        x = model.x_from_molality({'NaCl': m})
        lng = model.ln_gamma(x, T)
        g_e = float(np.exp((lng[1] + lng[2]) / 2) * x[0])
        check_api = max(check_api, abs(g_e - model.gamma_pm({'NaCl': m}, T)['NaCl']))
        row = dict(m=m, exp_gamma_pm_m=g_exp, enrtl=g_e, resid_enrtl=g_e - g_exp,
                   rel_pct_enrtl=100 * (g_e / g_exp - 1), log10_ratio_enrtl=np.log10(g_e / g_exp))
        s = (f'{m:5.1f}  {g_exp:.3f}   {g_e:.5f}  {g_e - g_exp:+.5f}  {100 * (g_e / g_exp - 1):+6.2f}   '
             f'{np.log10(g_e / g_exp):+.5f}')
        for k, v in (('abs', g_e - g_exp), ('rel', 100 * (g_e / g_exp - 1)), ('log', np.log10(g_e / g_exp))):
            res['enrtl'][k].append(v)
        if idaes_lng:
            li = idaes_lng(x)
            g_i = float(np.exp((li[1] + li[2]) / 2) * x[0])
            row.update(idaes=g_i, resid_idaes=g_i - g_exp, rel_pct_idaes=100 * (g_i / g_exp - 1),
                       log10_ratio_idaes=np.log10(g_i / g_exp), idaes_minus_enrtl=g_i - g_e)
            s += (f' |  {g_i:.5f}  {g_i - g_exp:+.5f}  {100 * (g_i / g_exp - 1):+6.2f}   '
                  f'{np.log10(g_i / g_exp):+.5f}')
            for k, v in (('abs', g_i - g_exp), ('rel', 100 * (g_i / g_exp - 1)), ('log', np.log10(g_i / g_exp))):
                res['IDAES'][k].append(v)
        out(s)
        rows.append(row)
    out('')
    out('Statistics over the 6 points (resid = model - experiment)')
    out('  model   quantity            RMS        MAE        max|resid| (signed)   at m')
    for lab in (('enrtl', 'IDAES') if idaes_lng else ('enrtl',)):
        for k, name in (('abs', 'gamma_pm_m'), ('rel', 'relative, %'), ('log', 'log10(mod/exp)')):
            r, mae, mx, at = stats(res[lab][k], ms)
            out(f'  {lab:6s}  {name:16s}  {r:9.5f}  {mae:9.5f}  {mx:+10.5f}           {at:.1f}')
    out('')
    out('Checks')
    out(f'  enrtl: max |exp((lng_Na+lng_Cl)/2)*x_w - ENRTL.gamma_pm| = {check_api:.1e}')
    if idaes_lng:
        d = max(abs(r['idaes_minus_enrtl']) for r in rows)
        out(f'  max |IDAES - enrtl| over the 6 points = {d:.2e} (gamma_pm_m)')
    out('  Hamer & Wu Table 16 footer: sigma(gamma) = 4.90e-4 (fit standard deviation)')
    with open(os.path.join(HERE, 'nacl_hamer_wu_298K.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, 'nacl_hamer_wu_298K.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
