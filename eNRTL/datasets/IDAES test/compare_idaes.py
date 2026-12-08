"""
Cross-check of the user's eNRTL code (steps 1-3, unchanged) against IDAES (idaes-pse, commit d8b6806).
Rerun 2026-12-04 with idaes-pse commit 7809811: all earlier output identical; parts 2b and 5b added.

Both sides get exactly the same tau, alpha, dielectric constant, density, molar mass and T.
Compared quantities (natural log of rational, i.e. mole-fraction, activity coefficients):
    lc  : local-composition part, after subtracting the reference state
    pdh : long-range Pitzer-Debye-Hueckel part
    tot : lc + pdh
Reference states:
    water only   : both = infinite dilution in water (IDAES 'Unsymmetric')
    mixed solvent: IDAES 'Unsymmetric' = infinite dilution in the SAME mixed solvent,
                   user code = infinite dilution in WATER. The user's lc is therefore also
                   recomputed with the mixed-solvent reference (same Y, G, tau) to compare like with like.
The user's Born term is not included (IDAES has none).

"user code" = the user's local part assembled from lngamma_local - lngamma_local_inf, i.e. with the
charge fractions Y held constant, like IDAES (Song & Chen 2009). Since 2026-12-04 the user's model adds
the Bollas, Chen & Barton (2008) correction (lngamma_local_dY, lngamma_local_inf_dY): this is reported
as "user code, current (Bollas 2008)" in parts 2b and 5b. For a single salt the correction is 0.
"""
import os
import sys

import numpy as np
import pyomo.environ as pyo

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')   # the 'code' folder
for d in ('step1_enrtl', 'step2_temperature', 'step3_mixed_solvent'):
    sys.path.insert(0, os.path.join(ROOT, d))
import enrtl_skeleton as E1            # noqa: E402
import enrtl_T_skeleton as E2          # noqa: E402
import enrtl_mix_skeleton as E3        # noqa: E402

from idaes.core import AqueousPhase, Solvent, Apparent, Anion, Cation  # noqa: E402
from idaes.models.properties.modular_properties.eos.enrtl import ENRTL  # noqa: E402
from idaes.models.properties.modular_properties.eos.enrtl_reference_states import Unsymmetric  # noqa: E402
from idaes.models.properties.modular_properties.base.generic_property import (  # noqa: E402
    GenericParameterBlock, StateIndex)
from idaes.models.properties.modular_properties.state_definitions import FTPx  # noqa: E402
from idaes.models.properties.modular_properties.pure.electrolyte import relative_permittivity_constant  # noqa: E402
import idaes.logger as idaeslog  # noqa: E402

idaeslog.getLogger('idaes').setLevel(idaeslog.ERROR)

T = 298.15
ID = {'Water': 'H2O', 'Methanol': 'MeOH'}       # user name -> IDAES name (ions keep their names)
MW = {'Water': 18.0153, 'Methanol': 32.042}     # g/mol, as in the user's code


def idaes_name(n):
    return ID.get(n, n)


def make_density(value):
    def f(b, *args, **kwargs):
        return value * pyo.units.mol / pyo.units.m**3
    return f


def build_idaes(names, z, P, eps, dens_g_cm3, salts):
    """names/z in the user's order; P from the user's make_params; salts: {name: {ion: nu}}."""
    comps = {}
    for n, zz in zip(names, z):
        if zz == 0:
            comps[idaes_name(n)] = {
                'type': Solvent,
                'dens_mol_liq_comp': make_density(dens_g_cm3[n] * 1000 / (MW[n] / 1000)),
                'relative_permittivity_liq_comp': relative_permittivity_constant,
                'parameter_data': {'mw': (MW[n] / 1000, pyo.units.kg / pyo.units.mol),
                                   'relative_permittivity_liq_comp': eps[n]}}
        elif zz > 0:
            comps[n] = {'type': Cation, 'charge': zz}
        else:
            comps[n] = {'type': Anion, 'charge': zz}
    for s, d in salts.items():
        comps[s] = {'type': Apparent, 'dissociation_species': d}
    mol = [i for i, zz in enumerate(z) if zz == 0]
    cat = [i for i, zz in enumerate(z) if zz > 0]
    an = [i for i, zz in enumerate(z) if zz < 0]
    tau, alpha = {}, {}
    for i in mol:
        for j in mol:
            if i != j:
                tau[(idaes_name(names[i]), idaes_name(names[j]))] = P['tau_mol'][i, j]
                if (idaes_name(names[j]), idaes_name(names[i])) not in alpha:
                    alpha[(idaes_name(names[i]), idaes_name(names[j]))] = P['alpha_mol'][i, j]
        for c in cat:
            for a in an:
                pair = names[c] + ', ' + names[a]
                tau[(idaes_name(names[i]), pair)] = P['tau_m_ca'][i, c, a]
                tau[(pair, idaes_name(names[i]))] = P['tau_ca_m'][i, c, a]
                alpha[(idaes_name(names[i]), pair)] = P['alpha_m_ca'][i, c, a]
    config = {
        'components': comps,
        'phases': {'Liq': {'type': AqueousPhase, 'equation_of_state': ENRTL,
                           'equation_of_state_options': {'reference_state': Unsymmetric}}},
        'base_units': {'time': pyo.units.s, 'length': pyo.units.m, 'mass': pyo.units.kg,
                       'amount': pyo.units.mol, 'temperature': pyo.units.K},
        'state_definition': FTPx, 'state_components': StateIndex.true,
        'pressure_ref': 1e5, 'temperature_ref': 300,
        'parameter_data': {'Liq_tau': tau, 'Liq_alpha': alpha},
    }
    m = pyo.ConcreteModel()
    m.params = GenericParameterBlock(**config)
    m.state = m.params.build_state_block([1])
    m.state[1].temperature.set_value(T)
    return m


def idaes_eval(m, names, x):
    st = m.state[1]
    for k in st.mole_frac_phase_comp:
        st.mole_frac_phase_comp[k].set_value(1e-12)
    for n, xi in zip(names, x):
        st.mole_frac_phase_comp['Liq', idaes_name(n)].set_value(xi)
    get = lambda attr: np.array([pyo.value(getattr(st, attr)[idaes_name(n)]) for n in names])
    lc = get('Liq_log_gamma_lc')
    pdh = get('Liq_log_gamma_pdh')
    return lc, pdh, pyo.value(st.Liq_A_DH)


def user_eval(names, z, P, x, eps_s, d_s, M_s, mixed_ref, full=False):
    """full=True adds the Bollas (2008) correction terms (the user's current model; water reference only)."""
    X = E1.charge_weighted_X(x, z)
    M = E1.mixing_rules(X, z, P)
    lc_I = E1.lngamma_local(X, z, M)
    ions = np.array(z) != 0
    if full:
        if mixed_ref:
            raise ValueError('full=True is implemented for the water reference only')
        w = names.index('Water')
        lc = (lc_I + E1.lngamma_local_dY(X, z, M, P)
              - E1.lngamma_local_inf(z, M, w) - E1.lngamma_local_inf_dY(z, M, P, w))
    elif mixed_ref:
        # same Y, G, tau; composition = salt-free solvent, ions -> 1e-20 (as IDAES)
        x0 = np.where(ions, 1e-20, x)
        x0 = x0 / x0.sum()
        X0 = E1.charge_weighted_X(x0, z)
        lc = lc_I - np.where(ions, E1.lngamma_local(X0, z, M), 0.0)
    else:
        lc = lc_I - E1.lngamma_local_inf(z, M, names.index('Water'))
    Aphi = E1.A_phi(T, eps_s, d_s)
    pdh = E1.lngamma_pdh(x, z, Aphi, M_s)
    return lc, pdh, Aphi * (1000 / M_s) ** 0.5


def report(title, rows, names):
    print('\n' + title)
    print('  case                    species   lc(user)    lc(IDAES)   |d lc|     pdh(user)   pdh(IDAES)  |d pdh|')
    worst_lc = worst_pdh = 0.0
    for label, a, b in rows:
        for k, n in enumerate(names):
            dl, dp = abs(a[0][k] - b[0][k]), abs(a[1][k] - b[1][k])
            worst_lc, worst_pdh = max(worst_lc, dl), max(worst_pdh, dp)
            print(f'  {label:22s}  {n:8s} {a[0][k]:+.6f}  {b[0][k]:+.6f}  {dl:.1e}    {a[1][k]:+.6f}  {b[1][k]:+.6f}  {dp:.1e}')
    print(f'  -> max |difference|: local part {worst_lc:.1e}, long-range part {worst_pdh:.1e}')
    return worst_lc, worst_pdh


summary = []

# ---------------------------------------------------------------- 1. NaCl in water
eps_w = E1.water_dielectric(T)
names, z = ['Water', 'Na+', 'Cl-'], [0, 1, -1]
P = E1.make_params(names, z, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2)})
mdl = build_idaes(names, z, P, {'Water': eps_w}, {'Water': E1.D_W}, {'NaCl': {'Na+': 1, 'Cl-': 1}})
rows = []
for mm in (0.1, 1.0, 3.0, 6.0):
    x = E1.molality_to_x([mm], [[1], [1]])
    rows.append((f'NaCl {mm} m', user_eval(names, z, P, x, eps_w, E1.D_W, E1.M_W, False), idaes_eval(mdl, names, x)))
summary.append(('1. NaCl in water', *report('1. NaCl in water, 25 C (Chen & Song Table 2)', rows, names)))

# ---------------------------------------------------------------- 2. NaCl + KCl in water
names, z = ['Water', 'Na+', 'K+', 'Cl-'], [0, 1, 1, -1]
P = E1.make_params(names, z, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2),
                                       ('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2)})
mdl = build_idaes(names, z, P, {'Water': eps_w}, {'Water': E1.D_W},
                  {'NaCl': {'Na+': 1, 'Cl-': 1}, 'KCl': {'K+': 1, 'Cl-': 1}})
rows = []
for mN, mK in ((0.5, 0.5), (1.0, 1.0), (3.0, 1.0), (0.5, 3.0)):
    x = E1.molality_to_x([mN, mK], [[1, 0], [0, 1], [1, 1]])
    rows.append((f'NaCl {mN} + KCl {mK}', user_eval(names, z, P, x, eps_w, E1.D_W, E1.M_W, False),
                 idaes_eval(mdl, names, x)))
summary.append(('2. NaCl + KCl in water', *report('2. NaCl + KCl in water, 25 C, no salt-salt parameters', rows, names)))
rows = []
for mN, mK in ((0.5, 0.5), (1.0, 1.0), (3.0, 1.0), (0.5, 3.0)):
    x = E1.molality_to_x([mN, mK], [[1, 0], [0, 1], [1, 1]])
    rows.append((f'NaCl {mN} + KCl {mK}', user_eval(names, z, P, x, eps_w, E1.D_W, E1.M_W, False, full=True),
                 idaes_eval(mdl, names, x)))
summary.append(('2b. same, user code current', *report(
    '2b. same as 2, user code current (Bollas 2008 full derivative; IDAES keeps Y constant, so new differences are expected)',
    rows, names)))

# ---------------------------------------------------------------- 3. KCl in water-methanol
names, z = ['Water', 'Methanol', 'K+', 'Cl-'], [0, 0, 1, -1]
P = E2.params_at_T(names, z, T, E3.WATER_METHANOL, E3.KCL)
eps = {'Water': E3.dielectric('Water', T), 'Methanol': E3.dielectric('Methanol', T)}
dens = {'Water': E3.solvent_density('Water', T), 'Methanol': E3.solvent_density('Methanol', T)}
mdl = build_idaes(names, z, P, eps, dens, {'KCl': {'K+': 1, 'Cl-': 1}})
rows, extra = [], []
for w in (0.2, 0.5, 0.8):
    for mm in (0.05, 0.5):
        x = E3.solvent_salt_x([1 - w, w], ['Water', 'Methanol'], [mm], [[1], [1]])
        M_s, d_s, eps_s = E3.solvent_properties(x, z, names, T)
        u = user_eval(names, z, P, x, eps_s, d_s, M_s, True)
        i = idaes_eval(mdl, names, x)
        rows.append((f'w_MeOH {w}, {mm} m', u, i))
        extra.append((w, mm, u[2], i[2]))
summary.append(('3. KCl in water-methanol', *report(
    '3. KCl in water-methanol, 25 C, both with mixed-solvent reference, no Born term', rows, names)))
print('\n  Debye-Hueckel parameter on the mole-fraction basis, (1000/M_s)^0.5 * A_phi:')
print('    w_MeOH  m      user      IDAES     ratio')
for w, mm, a, b in extra:
    print(f'    {w:.1f}    {mm:<5}  {a:.5f}   {b:.5f}   {a / b:.5f}')

# ---------------------------------------------------------------- 4. Na2SO4: mean activity coefficient weighting
names, z = ['Water', 'Na+', 'SO4-2'], [0, 1, -2]
P = E1.make_params(names, z, mol_salt={('Water', ('Na+', 'SO4-2')): (7.934, -3.863, 0.2)})
mdl = build_idaes(names, z, P, {'Water': eps_w}, {'Water': E1.D_W}, {'Na2SO4': {'Na+': 2, 'SO4-2': 1}})
x = E1.molality_to_x([1.0], [[2], [1]])
st = mdl.state[1]
for k in st.mole_frac_phase_comp:
    st.mole_frac_phase_comp[k].set_value(1e-12)
for n, xi in zip(names, x):
    st.mole_frac_phase_comp['Liq', idaes_name(n)].set_value(xi)
lnNa, lnS = pyo.value(st.Liq_log_gamma['Na+']), pyo.value(st.Liq_log_gamma['SO4-2'])
appr = pyo.value(st.Liq_log_gamma_appr['Na2SO4'])
print('\n4. Na2SO4 1 m in water (Chen 1986 Table 1 values at 25 C): mean activity coefficient in IDAES')
print(f'    ln gamma Na+ = {lnNa:+.5f}   ln gamma SO4-2 = {lnS:+.5f}')
print(f'    IDAES Liq_log_gamma_appr           = {appr:+.5f}')
print(f'    stoichiometric (2 Na + 1 SO4) / 3  = {(2 * lnNa + lnS) / 3:+.5f}')
print(f'    charge-weighted (1 Na + 2 SO4) / 3 = {(lnNa + 2 * lnS) / 3:+.5f}')

# ---------------------------------------------------------------- 5. where case 2 differs, and Gibbs-Duhem test
names, z = ['Water', 'Na+', 'K+', 'Cl-'], [0, 1, 1, -1]
P = E1.make_params(names, z, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2),
                                       ('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2)})
mdl = build_idaes(names, z, P, {'Water': eps_w}, {'Water': E1.D_W},
                  {'NaCl': {'Na+': 1, 'Cl-': 1}, 'KCl': {'K+': 1, 'Cl-': 1}})
st = mdl.state[1]
print('\n5a. NaCl + KCl: local part split into actual state (lc_I) and reference state (lc_I0)')
for mN, mK in ((1.0, 1.0), (1.0, 1e-6)):
    x = E1.molality_to_x([mN, mK], [[1, 0], [0, 1], [1, 1]])
    idaes_eval(mdl, names, x)
    X = E1.charge_weighted_X(x, z)
    M = E1.mixing_rules(X, z, P)
    uI, uref = E1.lngamma_local(X, z, M), E1.lngamma_local_inf(z, M, 0)
    print(f'  NaCl {mN} m + KCl {mK} m')
    for k, n in enumerate(names):
        iI = pyo.value(st.Liq_log_gamma_lc_I[idaes_name(n)])
        iref = pyo.value(st.Liq_log_gamma_lc_I0[n]) if z[k] != 0 else 0.0
        print(f'    {n:6s} lc_I user {uI[k]:+.6f} IDAES {iI:+.6f} (d {uI[k] - iI:+.1e})'
              f'   ref user {uref[k]:+.6f} IDAES {iref:+.6f} (d {uref[k] - iref:+.1e})')

print('\n5b. Gibbs-Duhem test, NaCl 1 m + KCl 1 m: d(sum_j n_j ln g_j)/dn_salt must equal sum of ln g of its ions')
n0 = np.array([1000 / E1.M_W, 1.0, 1.0, 2.0])
h = 1e-5
for lab in ('user code', 'user code, current (Bollas 2008)', 'IDAES'):
    def lng(n):
        x = n / n.sum()
        if lab == 'IDAES':
            a = idaes_eval(mdl, names, x)
        else:
            a = user_eval(names, z, P, x, eps_w, E1.D_W, E1.M_W, False, full=lab != 'user code')
        return a[0] + a[1]
    print('  ' + lab)
    for salt, v in (('NaCl', [0, 1, 0, 1]), ('KCl', [0, 0, 1, 1]), ('water', [1, 0, 0, 0])):
        v = np.array(v, dtype=float)
        G = lambda n: float(np.sum(n * lng(n)))
        d = (G(n0 + h * v) - G(n0 - h * v)) / (2 * h)
        g = float(v @ lng(n0))
        print(f'    {salt:5s}: derivative {d:+.5f}   sum ln g {g:+.5f}   difference {g - d:+.5f}')

print('\nSUMMARY  (max |difference| in ln gamma)')
for name, a, b in summary:
    print(f'  {name:28s} local part {a:.1e}   long-range part {b:.1e}')
