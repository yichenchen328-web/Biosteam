"""
IDAES vs. the current enrtl package (Bollas et al. 2008 full derivative) on the Robinson (1961)
NaCl-KCl-H2O trace mixing effects, 25 C. Model accuracy (experimental data): reported, no pass/fail.

Data: validation/data/robinson1961_table5.csv = Robinson (1961) J. Phys. Chem. 65, 662, Table V
(journal p. 667 = PDF p. 6). B = KCl, C = NaCl, m = total molality.
    Delta_KCl(m)  = log10 g_pm(KCl trace in NaCl, total m) - log10 g_pm(pure KCl, m) = -alpha_B * m
    Delta_NaCl(m) = log10 g_pm(NaCl trace in KCl, total m) - log10 g_pm(pure NaCl, m) = -alpha_C * m
Main comparison: m = 1, 2, 3, 4. Not in the statistics: m = 0.5 (uncertain in the paper), m = 5, 6
(listed; trace NaCl at 5, 6 m means KCl above its solubility). beta_C is not used.

Same inputs on both sides
  * composition: true-species mole fractions from molality (water 1000 g, M_w = 18.0153 g/mol);
    trace salt = f * m with f = 1e-8 (trace-limit check printed in part 0);
  * T = 298.15 K, water eps = 78.52, water density 0.997045 g/cm3 (the enrtl package values), M_w;
  * tau, alpha from the same parameter set (salt-salt tau = 0);
  * reference state: ions at infinite dilution in water (IDAES 'Unsymmetric', state_components = true);
  * log10 g_pm = (ln g_cation + ln g_Cl-) / (2 ln 10) from the true-species ln gamma of each model.
    The molality-scale factor x_w is identical for the trace and the pure-salt state at the same total m,
    so it cancels in Delta and is not applied.
IDAES is actually run at every point (Liq_log_gamma_lc + Liq_log_gamma_pdh, checked against Liq_log_gamma).
"old formula" = enrtl local part without the two Bollas correction terms (lngamma_local - lngamma_local_inf
+ PDH), shown only to explain differences.

Run with the IDAES environment from this folder:  python robinson1961_idaes_vs_enrtl.py
Writes robinson1961_idaes_vs_enrtl.txt and robinson1961_idaes_vs_enrtl.csv next to this script.
"""
import csv
import os
import sys

import numpy as np
import pyomo.environ as pyo

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, CODE)
from enrtl import ENRTL, core                      # noqa: E402

from idaes.core import AqueousPhase, Solvent, Apparent, Anion, Cation  # noqa: E402
from idaes.models.properties.modular_properties.eos.enrtl import ENRTL as IdaesENRTL  # noqa: E402
from idaes.models.properties.modular_properties.eos.enrtl_reference_states import Unsymmetric  # noqa: E402
from idaes.models.properties.modular_properties.base.generic_property import (  # noqa: E402
    GenericParameterBlock, StateIndex)
from idaes.models.properties.modular_properties.state_definitions import FTPx  # noqa: E402
from idaes.models.properties.modular_properties.pure.electrolyte import relative_permittivity_constant  # noqa: E402
import idaes.logger as idaeslog  # noqa: E402

idaeslog.getLogger('idaes').setLevel(idaeslog.ERROR)

T = 298.15
MW = 18.0153
EPS_W = 78.52
DENS_W = 0.997045
F_TRACE = 1e-8
FLOOR = 1e-12                       # IDAES mole fraction given to an absent species
NAMES = ['Water', 'Na+', 'K+', 'Cl-']
IDN = ['H2O', 'Na+', 'K+', 'Cl-']
Z = [0, 1, 1, -1]
LN10 = np.log(10.0)
PSETS = {'Chen & Song 2004 Table 2': {'NaCl': (8.886, -4.549), 'KCl': (8.067, -4.108)},
         'Chen-Evans (Bollas 2008 Fig. 1)': {'NaCl': (9.0234, -4.5916), 'KCl': (8.1354, -4.1341)}}
DATA = os.path.join(CODE, 'validation', 'data', 'robinson1961_table5.csv')


def read_robinson():
    with open(DATA, newline='') as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    pts = []
    for r in rows:
        m = float(r['m'])
        if r['minus_alpha_B']:
            pts.append(('KCl', m, float(r['minus_alpha_B']) * m, r['uncertain'] == '1'))
        if r['alpha_C']:
            pts.append(('NaCl', m, -float(r['alpha_C']) * m, r['uncertain'] == '1'))
    return pts


def x_of(m_nacl, m_kcl):
    n = np.array([1000 / MW, m_nacl, m_kcl, m_nacl + m_kcl])
    return n / n.sum()


def build_idaes(par):
    P = core.make_params(NAMES, Z, mol_salt={('Water', ('Na+', 'Cl-')): (*par['NaCl'], 0.2),
                                             ('Water', ('K+', 'Cl-')): (*par['KCl'], 0.2)})
    dens = DENS_W * 1000 / (MW / 1000)
    comps = {'H2O': {'type': Solvent,
                     'dens_mol_liq_comp': lambda b, *a, **k: dens * pyo.units.mol / pyo.units.m ** 3,
                     'relative_permittivity_liq_comp': relative_permittivity_constant,
                     'parameter_data': {'mw': (MW / 1000, pyo.units.kg / pyo.units.mol),
                                        'relative_permittivity_liq_comp': EPS_W}},
             'Na+': {'type': Cation, 'charge': 1}, 'K+': {'type': Cation, 'charge': 1},
             'Cl-': {'type': Anion, 'charge': -1},
             'NaCl': {'type': Apparent, 'dissociation_species': {'Na+': 1, 'Cl-': 1}},
             'KCl': {'type': Apparent, 'dissociation_species': {'K+': 1, 'Cl-': 1}}}
    tau, alpha = {}, {}
    for c, pair in ((1, 'Na+, Cl-'), (2, 'K+, Cl-')):
        tau[('H2O', pair)] = P['tau_m_ca'][0, c, 3]
        tau[(pair, 'H2O')] = P['tau_ca_m'][0, c, 3]
        alpha[('H2O', pair)] = P['alpha_m_ca'][0, c, 3]
    cfg = {'components': comps,
           'phases': {'Liq': {'type': AqueousPhase, 'equation_of_state': IdaesENRTL,
                              'equation_of_state_options': {'reference_state': Unsymmetric}}},
           'base_units': {'time': pyo.units.s, 'length': pyo.units.m, 'mass': pyo.units.kg,
                          'amount': pyo.units.mol, 'temperature': pyo.units.K},
           'state_definition': FTPx, 'state_components': StateIndex.true,
           'pressure_ref': 1e5, 'temperature_ref': 300,
           'parameter_data': {'Liq_tau': tau, 'Liq_alpha': alpha}}
    m = pyo.ConcreteModel()
    m.params = GenericParameterBlock(**cfg)
    m.state = m.params.build_state_block([1])
    m.state[1].temperature.set_value(T)
    return m, P


def idaes_lng(m, x, floor=FLOOR):
    st = m.state[1]
    for k in st.mole_frac_phase_comp:
        st.mole_frac_phase_comp[k].set_value(floor)
    for n, xi in zip(IDN, x):
        if xi > 0:
            st.mole_frac_phase_comp['Liq', n].set_value(xi)
    parts = np.array([pyo.value(st.Liq_log_gamma_lc[n]) + pyo.value(st.Liq_log_gamma_pdh[n]) for n in IDN])
    total = np.array([pyo.value(st.Liq_log_gamma[n]) for n in IDN])
    return parts, float(np.max(np.abs(parts - total)))


def old_lng(P, x):
    z = np.array(Z, float)
    X = core.charge_weighted_X(x, z)
    M = core.mixing_rules(X, z, P)
    A = core.A_phi(T, EPS_W, DENS_W)
    return core.lngamma_local(X, z, M) - core.lngamma_local_inf(z, M, 0) + core.lngamma_pdh(x, z, A, MW)


def log10_gpm(lng, cat):
    return (lng[cat] + lng[3]) / (2 * LN10)


def compositions(salt, m, f):
    """(trace composition, pure composition, cation index) for the salt whose g_pm is wanted."""
    if salt == 'KCl':
        return x_of(m * (1 - f), m * f), x_of(0.0, m), 2
    return x_of(m * f, m * (1 - f)), x_of(m, 0.0), 1


def delta(fun, salt, m, f=F_TRACE):
    xt, xp, c = compositions(salt, m, f)
    return log10_gpm(fun(xt), c) - log10_gpm(fun(xp), c)


def stats(r):
    r = np.asarray(r)
    return float(np.sqrt(np.mean(r ** 2))), float(np.max(np.abs(r)))


def main():
    pts = read_robinson()
    lines, rows = [], []

    def out(s=''):
        print(s)
        lines.append(s)

    out('Robinson (1961) Table V trace mixing effects, 25 C: current enrtl (Bollas 2008) vs IDAES')
    out(f'IDAES: Unsymmetric reference, true species; eps_w = {EPS_W}, d_w = {DENS_W} g/cm3, M_w = {MW}; '
        f'trace fraction f = {F_TRACE:g}; absent species in IDAES at x = {FLOOR:g}')
    for pname, par in PSETS.items():
        mi, P = build_idaes(par)
        enr = ENRTL(['Water'], {'Na+': 1, 'K+': 1, 'Cl-': -1},
                    parameters={('Water', ('Na+', 'Cl-')): (*par['NaCl'], 0.2),
                                ('Water', ('K+', 'Cl-')): (*par['KCl'], 0.2)},
                    born=False, volume_rule='chen_song_2004', molality_rule='chen_song_2004', warn_missing=False)
        f_enr = lambda x: enr.ln_gamma(x, T)
        maxsum = [0.0]

        def f_ida(x, floor=FLOOR):
            v, d = idaes_lng(mi, x, floor)
            maxsum[0] = max(maxsum[0], d)
            return v
        f_old = lambda x: old_lng(P, x)

        out('\n' + '=' * 100)
        out(f'Parameters: {pname}  (water-salt tau, alpha = 0.2; salt-salt tau = 0)')
        out('=' * 100)
        # part 0: checks
        out('Part 0. Checks')
        for salt, c, mm in (('KCl', 2, 4.0), ('NaCl', 1, 4.0)):
            xp = compositions(salt, mm, 0)[1]
            out(f'  pure {salt} {mm} m: log10 g_pm  enrtl {log10_gpm(f_enr(xp), c):+.8f}   IDAES {log10_gpm(f_ida(xp), c):+.8f}')
        out('  trace limit at m = 4 (Delta, log10):    f = 1e-4        1e-6        1e-8        1e-10')
        for salt in ('KCl', 'NaCl'):
            for lab, fun in (('enrtl', f_enr), ('IDAES', f_ida)):
                vals = [delta(fun, salt, 4.0, f) for f in (1e-4, 1e-6, 1e-8, 1e-10)]
                out(f'    {salt:4s} {lab:5s}                   ' + '  '.join(f'{v:+.8f}' for v in vals))
        xt, xp, c = compositions('KCl', 4.0, F_TRACE)
        d16 = (log10_gpm(f_ida(xt, 1e-16), c) - log10_gpm(f_ida(xp, 1e-16), c)) - delta(f_ida, 'KCl', 4.0)
        out(f'  IDAES floor 1e-16 instead of 1e-12 changes Delta_KCl(4 m) by {d16:+.1e}')
        # part 1: point table
        out('\nPart 1. Point by point (log10). resid = model - Robinson. * = not in statistics')
        out('  salt   m    Robinson   enrtl(Bollas)  resid     IDAES      resid    | old formula  resid')
        res = {('KCl', 'enrtl'): [], ('KCl', 'IDAES'): [], ('KCl', 'old'): [],
               ('NaCl', 'enrtl'): [], ('NaCl', 'IDAES'): [], ('NaCl', 'old'): []}
        for salt, m, d_rob, unc in pts:
            main_pt = (not unc) and 1.0 <= m <= 4.0
            de, di, do = delta(f_enr, salt, m), delta(f_ida, salt, m), delta(f_old, salt, m)
            flag = ' ' if main_pt else '*'
            out(f' {flag}{salt:4s} {m:4.1f}   {d_rob:+.4f}    {de:+.5f}   {de - d_rob:+.5f}   {di:+.5f}  {di - d_rob:+.5f}  |  {do:+.5f}  {do - d_rob:+.5f}')
            if main_pt:
                res[(salt, 'enrtl')].append(de - d_rob)
                res[(salt, 'IDAES')].append(di - d_rob)
                res[(salt, 'old')].append(do - d_rob)
            rows.append(dict(parameters=pname, salt=salt, m=m, in_statistics=int(main_pt), robinson=d_rob,
                             enrtl_bollas=de, resid_enrtl=de - d_rob, idaes=di, resid_idaes=di - d_rob,
                             old_formula=do, resid_old=do - d_rob))
        out('\nPart 2. Statistics, m = 1-4 (log10)')
        out('  salt   model           RMS      max|resid|')
        for salt in ('KCl', 'NaCl'):
            for lab in ('enrtl', 'IDAES', 'old'):
                r, mx = stats(res[(salt, lab)])
                name = {'enrtl': 'enrtl (Bollas)', 'IDAES': 'IDAES', 'old': 'old formula'}[lab]
                out(f'  {salt:4s}   {name:14s}  {r:.4f}    {mx:.4f}')
        out(f'  max |(lc + pdh) - Liq_log_gamma| in IDAES over all calls: {maxsum[0]:.1e}')
    with open(os.path.join(HERE, 'robinson1961_idaes_vs_enrtl.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, 'robinson1961_idaes_vs_enrtl.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
