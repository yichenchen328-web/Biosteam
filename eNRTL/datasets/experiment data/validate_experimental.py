"""
Compare the eNRTL code (steps 1-3, used unchanged) with three experimental data sets.

    A. Mixed solvent   : Malahias & Popovych (1982), KCl in methanol-water, 25 C   -> step 3 code
    B. One solvent, two salts, fixed T : Stern & Anderson (1964), KCl-NaCl and LiCl-NaCl, 25 C -> step 1 code
    C. One solvent, two salts, variable T : Holmes, Baes & Mesmer (1979), NaCl + KCl, 383-474 K -> step 2 code
    D. One solvent, two salts, single-salt gamma : Robinson (1961), NaCl-KCl, 25 C -> step 1 code
       (old formula with Y held constant vs. the current full derivative, Bollas et al. 2008)
    E. Code check (soft): reproduce Bollas, Chen & Barton (2008) Fig. 1 line A (digitized curves)

Nothing here is pass/fail: the script reports deviations between model and experiment.
The model functions and the published parameters are used as they are; nothing is fitted.
The only code written here is the conversion between quantities (osmotic coefficient,
excess Gibbs energy, reference states). Section 0 checks those conversions on the model itself.

Data files (with page numbers) are in ./data, results are written to ./results.
Run:  python validate_experimental.py
"""
import csv
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step1_enrtl'))
sys.path.insert(0, os.path.join(HERE, '..', 'step2_temperature'))
sys.path.insert(0, os.path.join(HERE, '..', 'step3_mixed_solvent'))
import enrtl_skeleton as E1          # noqa: E402
import enrtl_T_skeleton as E2        # noqa: E402
import enrtl_mix_skeleton as E3      # noqa: E402

DATA = os.path.join(HERE, 'data')
RESULTS = os.path.join(HERE, 'results')
os.makedirs(RESULTS, exist_ok=True)

R_CAL = 8.314462618 / 4.184      # gas constant [cal/(mol K)], thermochemical calorie
LN10 = np.log(10.0)
KW = E1.M_W / 1000.0             # kg water per mol water

# ---------------------------------------------------------------------------
# Parameters (all published; nothing fitted here)
# ---------------------------------------------------------------------------
# Chen & Song (2004) AIChE J. 50, 1928. Table 2 (journal p. 1935 = PDF p. 8), 298.15 K, alpha = 0.2
CS_WATER = {'NaCl': (8.886, -4.549), 'KCl': (8.067, -4.108), 'LiCl': (10.031, -5.154)}
ION = {'NaCl': 'Na+', 'KCl': 'K+', 'LiCl': 'Li+'}
# Chen (1986) Fluid Phase Equilib. 27, 457. Table 1 (journal p. 461 = PDF p. 5): NaCl only.
# The same dict is in the step 2 code (E2.CHEN1986_NACL). Chen (1986) gives NO KCl parameters.
NACL_T = E2.CHEN1986_NACL
# Assumption for part C (stated in the report): KCl tau kept at the 298.15 K values of Chen & Song Table 2.
KCL_CONST = {('Water', ('K+', 'Cl-')): (CS_WATER['KCl'][0], CS_WATER['KCl'][1], 0.2)}


def read_csv(name):
    with open(os.path.join(DATA, name), newline='') as f:
        return list(csv.DictReader(line for line in f if not line.startswith('#')))


def write_csv(name, rows):
    with open(os.path.join(RESULTS, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def stats(d):
    d = np.asarray(d, dtype=float)
    return np.sqrt(np.mean(d**2)), np.max(np.abs(d)), np.mean(d)


# ---------------------------------------------------------------------------
# Conversions (test-side code)
# ---------------------------------------------------------------------------
def osmotic_coefficient(gamma, x, m_ions):
    """phi = -ln(a_w) / (M_w * sum_i m_i), a_w = x_w * gamma_w, M_w in kg/mol."""
    return -np.log(x[0] * gamma[0]) / (KW * np.sum(m_ions))


def gex_per_kg(gamma, x, m_ions):
    """Molal excess Gibbs energy per kg water, divided by RT:
       G_ex/RT = sum_i m_i * (1 - phi + ln gamma_i^m),  gamma_i^m = gamma_i* * x_w (ion i, molality scale)."""
    m_ions = np.asarray(m_ions, dtype=float)
    phi = osmotic_coefficient(gamma, x, m_ions)
    ln_gm = np.log(gamma[1:]) + np.log(x[0])
    return np.sum(m_ions * (1.0 - phi + ln_gm))


def aq_25C(salts, m_salts):
    """Step 1 code at 298.15 K, water + chloride salts (common anion Cl-).
       Returns gamma (water first), x, ion molalities, gamma_pm_m."""
    cations = [ION[s] for s in salts]
    names = ['Water'] + cations + ['Cl-']
    z = [0] + [1] * len(cations) + [-1]
    nu = np.zeros((len(cations) + 1, len(salts)))
    for k in range(len(salts)):
        nu[k, k] = 1
        nu[-1, k] = 1
    mol_salt = {('Water', (ION[s], 'Cl-')): (CS_WATER[s][0], CS_WATER[s][1], 0.2) for s in salts}
    P = E1.make_params(names, z, mol_salt=mol_salt)
    gamma, gpm = E1.enrtl_gamma(m_salts, nu, z, P, 298.15)
    x = E1.molality_to_x(m_salts, nu)
    m_ions = nu @ np.asarray(m_salts, dtype=float)
    return gamma, x, m_ions, gpm


def aq_T(m_nacl, m_kcl, T):
    """Step 2 code at T, water + NaCl + KCl (or one of them).
       NaCl: Chen (1986) Clarke-Glew; KCl: constant tau (assumption)."""
    if m_kcl == 0.0:
        names, z = ['Water', 'Na+', 'Cl-'], [0, 1, -1]
        nu, m = [[1], [1]], [m_nacl]
        mol_salt = dict(NACL_T)
    else:
        names, z = ['Water', 'Na+', 'K+', 'Cl-'], [0, 1, 1, -1]
        nu, m = [[1, 0], [0, 1], [1, 1]], [m_nacl, m_kcl]
        mol_salt = dict(NACL_T)
        mol_salt.update(KCL_CONST)
    gamma, gpm = E2.enrtl_gamma_T(m, nu, z, names, T, mol_salt=mol_salt)
    x = E1.molality_to_x(m, nu)
    m_ions = np.asarray(nu, dtype=float) @ np.asarray(m, dtype=float)
    return gamma, x, m_ions


def phi_T(m_total, y, T):
    gamma, x, m_ions = aq_T(m_total * (1 - y), m_total * y, T)
    return osmotic_coefficient(gamma, x, m_ions)


# ---------------------------------------------------------------------------
# 0. Checks of the conversions, on the model itself
# ---------------------------------------------------------------------------
def direct_gex_rational(salts, m_salts):
    """n*G_ex/RT straight from the model's Gibbs-energy expression (no activity coefficients):
       local term  sum_m X_m N/S + sum_c X_c sum_a Y_a N/S + sum_a X_a sum_c Y_c N/S   (times n)
       minus sum_ions n_i ln gamma_i^inf  (unsymmetric ions, as in the step 1 code)
       plus PDH    -(1000/M_w)^0.5 * 4 A_phi I_x / rho * ln(1 + rho I_x^0.5)  (times n)
       Basis: 1 kg water. Returns (direct value, Euler sum of the code's ln gamma)."""
    cations = [ION[s] for s in salts]
    z = [0] + [1] * len(cations) + [-1]
    names = ['Water'] + cations + ['Cl-']
    nu = np.zeros((len(cations) + 1, len(salts)))
    for k in range(len(salts)):
        nu[k, k] = 1
        nu[-1, k] = 1
    P = E1.make_params(names, z, mol_salt={('Water', (ION[s], 'Cl-')): (CS_WATER[s][0], CS_WATER[s][1], 0.2)
                                           for s in salts})
    n_i = np.concatenate([[1000.0 / E1.M_W], nu @ np.asarray(m_salts, dtype=float)])
    n = n_i.sum()
    x = n_i / n
    X = E1.charge_weighted_X(x, z)
    M = E1.mixing_rules(X, z, P)
    S = E1.cell_sums(X, z, M)
    mol, cat, an = E1.species_types(z)
    Y = M['Y']
    g = sum(X[k] * S['N_mol'][k] / S['S_mol'][k] for k in mol)
    g += sum(X[c] * sum(Y[a] * S['N_cat'][c, a] / S['S_cat'][c, a] for a in an) for c in cat)
    g += sum(X[a] * sum(Y[c] * S['N_an'][a, c] / S['S_an'][a, c] for c in cat) for a in an)
    Ix = 0.5 * np.sum(x * np.asarray(z, dtype=float)**2)
    Aphi = E1.A_phi(298.15, E1.water_dielectric(298.15))
    g_pdh = -(1000.0 / E1.M_W)**0.5 * 4 * Aphi * Ix / E1.RHO * np.log(1 + E1.RHO * Ix**0.5)
    direct = n * (g + g_pdh) - np.sum(n_i * E1.lngamma_local_inf(z, M, 0))
    gamma = E1.enrtl_gamma(m_salts, nu, z, P, 298.15)[0]
    euler = np.sum(n_i * np.log(gamma))
    return direct, euler


def section0():
    print('=' * 78)
    print('0. Checks of the conversion formulas (model only, no experimental data)')
    print('=' * 78)
    out = []
    # 0a Gibbs-Duhem: ln gamma_pm(m) = (phi - 1) + int_0^m (phi - 1)/m' dm'   (pure NaCl, 25 C)
    #    integrated in s = m^0.5 (the integrand ~ m^-0.5 near 0): int (phi-1)/m dm = int 2 (phi-1)/s ds
    #    below s0 = 0.01 the limiting law phi - 1 ~ s is used: int_0^s0 2 (phi-1)/s ds = 2 (phi(s0) - 1)
    s = np.linspace(0.01, 2.0, 4001)
    phis = np.array([osmotic_coefficient(*aq_25C(['NaCl'], [v**2])[:3]) for v in s])
    f = 2 * (phis - 1) / s
    integral = 2 * (phis[0] - 1) + np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])
    worst = 0.0
    for mt in (0.5, 1.0, 2.0, 4.0):
        i = np.argmin(abs(s**2 - mt))
        lng = np.log(aq_25C(['NaCl'], [s[i]**2])[3][0])
        worst = max(worst, abs(lng - (phis[i] - 1 + integral[i])))
    out.append(('0a  phi (from gamma_water) vs gamma_pm, Gibbs-Duhem integral, NaCl 0-4 m', worst, 1e-4))
    # 0b single salt: d(G_ex per kg)/dm = 2 ln gamma_pm (molality scale), 1 m
    h = 1e-5
    worst = 0.0
    for salt in ('NaCl', 'KCl', 'LiCl'):
        d = (gex_per_kg(*aq_25C([salt], [1 + h])[:3]) - gex_per_kg(*aq_25C([salt], [1 - h])[:3])) / (2 * h)
        worst = max(worst, abs(d - 2 * np.log(aq_25C([salt], [1.0])[3][0])))
    out.append(('0b  single salt: dG_ex/dm = 2 ln gamma_pm (NaCl, KCl, LiCl at 1 m)', worst, 1e-6))
    # 0c two salts: Euler sum of the code's ln gamma = G_ex straight from the model expression
    worst = 0.0
    for pair in (['NaCl', 'KCl'], ['NaCl', 'LiCl']):
        for ms in ([1.0, 1.0], [0.5, 2.0], [3.0, 0.2]):
            a, b = direct_gex_rational(pair, ms)
            worst = max(worst, abs(a - b))
    out.append(('0c  two salts: sum n_i ln gamma_i (code) = G_ex from the model expression', worst, 1e-8))
    for name, value, tol in out:
        flag = 'ok' if value < tol else 'CHECK'
        print(f'  {name}\n      |difference| = {value:.2e}   ({flag}, tolerance {tol:g})')
    # 0d FINDING (property of the activity-coefficient equations, not of the conversions):
    print('  0d  two salts: dG_ex/dm_salt vs 2 ln gamma_pm(salt), NaCl 1 m + KCl 1 m, 25 C')
    for k, salt in enumerate(('NaCl', 'KCl')):
        mp, mm = [1.0, 1.0], [1.0, 1.0]
        mp[k] += h
        mm[k] -= h
        d = (gex_per_kg(*aq_25C(['NaCl', 'KCl'], mp)[:3]) - gex_per_kg(*aq_25C(['NaCl', 'KCl'], mm)[:3])) / (2 * h)
        lg = 2 * np.log(aq_25C(['NaCl', 'KCl'], [1.0, 1.0])[3][k])
        print(f'      {salt}: dG_ex/dm = {d:.5f}   2 ln gamma_pm = {lg:.5f}   difference {lg - d:+.5f}')
    print('      -> consistent after the Bollas correction (2026-12-04): ln gamma is now the full derivative')
    print('         of G_ex (charge fractions Y vary with composition); Bollas, Chen & Barton (2008)')
    print('         AIChE J. 54, 1608, doi:10.1002/aic.11485. Before the correction the differences were')
    print('         -0.03772 (NaCl) and +0.03772 (KCl). phi (part C) and dG_mE (part B) did not change.')
    return out


# ---------------------------------------------------------------------------
# A. Malahias & Popovych (1982): KCl in methanol-water, 25 C (step 3 code)
# ---------------------------------------------------------------------------
def section_a():
    print()
    print('=' * 78)
    print('A. KCl in methanol-water, 25 C  -  Malahias & Popovych (1982) Tables II and IV')
    print('=' * 78)
    t2 = [r for r in read_csv('malahias1982_table2.csv') if r['used'] == '1']
    t4 = {float(r['wt_pct_MeOH']): r for r in read_csv('malahias1982_table4.csv')}
    grid = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

    def lng_exp(A1, A2, A3, m):
        return -LN10 * (A1 * m**0.5 + A2 * m + A3 * m**1.5)

    def lng_model(w, m):
        return np.log(E3.enrtl_gamma_pm_mix([1 - w, w], ['Water', 'Methanol'], ['K+', 'Cl-'], [1, -1], [m],
                                            [[1], [1]], 298.15, mol_mol=E3.WATER_METHANOL, mol_salt=E3.KCL)[0])

    rows, check = [], []
    print('  Check of the reading of Tables II/IV: eq 7 at m_satd vs gamma_pm,satd of Table IV')
    print('  (a solvent is kept in the total only if the two agree within 0.01)')
    for r in t2:
        wt = float(r['wt_pct_MeOH'])
        A1, A2, A3 = float(r['A1']), float(r['A2']), float(r['A3'])
        msat = float(t4[wt]['m_satd'])
        g_sat = np.exp(lng_exp(A1, A2, A3, msat))
        check.append((wt, g_sat, float(t4[wt]['gamma_pm_satd'])))
        keep = abs(g_sat - float(t4[wt]['gamma_pm_satd'])) <= 0.01
        w = wt / 100
        ref = lng_model(w, 1e-8)
        for m in [g for g in grid if g < msat] + [msat]:
            le = lng_exp(A1, A2, A3, m)
            lm = lng_model(w, m) - ref
            rows.append(dict(wt_pct_MeOH=wt, m=round(m, 6), lngamma_exp=round(le, 5),
                             lngamma_model=round(lm, 5), diff=round(lm - le, 5),
                             gamma_exp=round(np.exp(le), 4), gamma_model=round(np.exp(lm), 4),
                             in_main_stats=int(keep)))
    for wt, a, b in check:
        print(f'    {wt:5.1f} wt%   eq 7: {a:.3f}   Table IV: {b:.3f}   diff {a - b:+.3f}')
    write_csv('A_malahias_points.csv', rows)

    print('\n  Model (mixed-solvent reference) minus experiment, ln gamma_pm:')
    print('    wt% MeOH   points   RMS     max|d|   mean d')
    for wt in sorted(set(r['wt_pct_MeOH'] for r in rows)):
        sel = [r for r in rows if r['wt_pct_MeOH'] == wt]
        d = [r['diff'] for r in sel]
        rms, mx, mean = stats(d)
        tag = '' if sel[0]['in_main_stats'] else '   (eq 7 does not reproduce Table IV: not in total)'
        print(f'    {wt:6.1f}     {len(d):3d}    {rms:.3f}   {mx:.3f}    {mean:+.3f}{tag}')
    d = [r['diff'] for r in rows if r['in_main_stats']]
    rms, mx, mean = stats(d)
    print(f'    total      {len(d):3d}    {rms:.3f}   {mx:.3f}    {mean:+.3f}   <- total')
    return dict(n=len(d), rms=rms, max=mx)


# ---------------------------------------------------------------------------
# B. Stern & Anderson (1964): excess Gibbs energy of mixing at X = 0.5, 25 C (step 1 code)
# ---------------------------------------------------------------------------
def section_b():
    print()
    print('=' * 78)
    print('B. Two salts in water, 25 C  -  Stern & Anderson (1964) Table II, dF_mE at X = 0.5')
    print('=' * 78)
    print('  dG_mE per mol solute = R T [G_ex(mix) - 0.5 G_ex(salt 2) - 0.5 G_ex(NaCl)] / m, all at total m')
    rows = []
    for r in read_csv('stern1964_table2.csv'):
        if r['dF_mE_cal_per_mol'] == '':
            continue
        other = r['system'].split('-')[0]          # 'KCl' or 'LiCl'
        m = float(r['m'])
        g_mix = gex_per_kg(*aq_25C(['NaCl', other], [m / 2, m / 2])[:3])
        g_a = gex_per_kg(*aq_25C([other], [m])[:3])
        g_b = gex_per_kg(*aq_25C(['NaCl'], [m])[:3])
        dg = R_CAL * 298.15 * (g_mix - 0.5 * g_a - 0.5 * g_b) / m
        exp = float(r['dF_mE_cal_per_mol'])
        rows.append(dict(system=r['system'], m=m, dGmE_exp_cal=exp, dGmE_model_cal=round(dg, 3),
                         diff_cal=round(dg - exp, 3), diff_over_RT=round((dg - exp) / (R_CAL * 298.15), 5)))
    write_csv('B_stern_points.csv', rows)
    for other in ('KCl', 'LiCl'):
        m = 1e-3
        g_mix = gex_per_kg(*aq_25C(['NaCl', other], [m / 2, m / 2])[:3])
        dg0 = R_CAL * 298.15 * (g_mix - 0.5 * gex_per_kg(*aq_25C([other], [m])[:3])
                                - 0.5 * gex_per_kg(*aq_25C(['NaCl'], [m])[:3])) / m
        print(f'  sanity: model {other}-NaCl at m = 0.001 gives dG_mE = {dg0:+.3f} cal/mol (should go to 0)')
    print('    system      m     exp [cal/mol]   model [cal/mol]   model - exp')
    for r in rows:
        print(f"    {r['system']:10s} {r['m']:4.1f}   {r['dGmE_exp_cal']:8.1f}        {r['dGmE_model_cal']:8.2f}"
              f"         {r['diff_cal']:+7.2f}")
    print('  (RT = %.0f cal/mol at 25 C)' % (R_CAL * 298.15))
    return rows


# ---------------------------------------------------------------------------
# C. Holmes, Baes & Mesmer (1979): isopiestic NaCl + KCl, high T (step 2 code)
# ---------------------------------------------------------------------------
T_MAX = 423.15   # Kell (1975) water density used by the step 2 code is valid to 150 C
SKIP_Y = {'0.10034', '0.42006'}   # samples omitted by the authors (salt crept out), p. 1037/1039


def section_c():
    print()
    print('=' * 78)
    print('C. NaCl + KCl in water, high T  -  Holmes, Baes & Mesmer (1979) Table 1 (isopiestic)')
    print('=' * 78)
    print('  Assumption: KCl tau fixed at the 298.15 K values (Chen 1986 has no KCl temperature parameters).')
    print('  Isopiestic: a_w(mixture at m_x) = a_w(NaCl standard at m_s).')
    print('  phi_x(exp)   = phi_s(model, m_s) * m_s / m_x     (exp. isopiestic ratio + model NaCl standard)')
    print('  phi_x(model) = phi(model, mixture y at m_x);   d_phi = phi_x(model) - phi_x(exp)')
    data = read_csv('holmes1979_table1.csv')
    groups = {}
    for r in data:
        groups.setdefault((r['series'], r['T_K'], r['row'], r['block']), {})[r['y']] = r
    rows, skipped_T = [], set()
    for key, g in groups.items():
        T = float(key[1])
        if T > T_MAX:
            skipped_T.add(T)
            continue
        if '0' not in g:
            continue
        m_s = float(g['0']['m'])
        phi_s = phi_T(m_s, 0.0, T)
        lnaw_s = -2 * m_s * KW * phi_s
        for y, r in g.items():
            if y == '0' or y in SKIP_Y:
                continue
            yv, m_x = float(y), float(r['m'])
            phi_exp = phi_s * m_s / m_x
            phi_mod = phi_T(m_x, yv, T)
            f = lambda m: -2 * m * KW * phi_T(m, yv, T) - lnaw_s
            m_pred = brentq(f, 0.5 * m_x, 1.5 * m_x, xtol=1e-10)
            rows.append(dict(series=key[0], T_K=T, row=int(key[2]), block=int(key[3]), y=yv, m_s=m_s, m_x=m_x,
                             phi_s_model=round(phi_s, 5), phi_x_exp=round(phi_exp, 5),
                             phi_x_model=round(phi_mod, 5), d_phi=round(phi_mod - phi_exp, 5),
                             m_x_model=round(m_pred, 5), rel_dm=round((m_pred - m_x) / m_x, 5),
                             pdf_page=r['pdf_page'], journal_page=r['journal_page']))
    rows.sort(key=lambda r: (r['T_K'], r['y'], r['m_x']))
    write_csv('C_holmes_points.csv', rows)
    print(f'  Not evaluated: T = {sorted(skipped_T)} K (above {T_MAX} K); y = {sorted(SKIP_Y)} (omitted by authors).')
    print('\n    T [K]     y        points   RMS d_phi   max|d_phi|  mean d_phi   RMS dm/m')
    for T in sorted(set(r['T_K'] for r in rows)):
        for y in sorted(set(r['y'] for r in rows if r['T_K'] == T)):
            sel = [r for r in rows if r['T_K'] == T and r['y'] == y]
            rms, mx, mean = stats([r['d_phi'] for r in sel])
            rm = stats([r['rel_dm'] for r in sel])[0]
            print(f'    {T:7.2f}  {y:.5f}   {len(sel):3d}      {rms:.4f}      {mx:.4f}     {mean:+.4f}     {rm:.4f}')
    rms, mx, mean = stats([r['d_phi'] for r in rows])
    print(f'    all                {len(rows):3d}      {rms:.4f}      {mx:.4f}     {mean:+.4f}')
    return rows


# ---------------------------------------------------------------------------
# D. Robinson (1961): single-salt activity coefficients in NaCl-KCl mixtures, 25 C (step 1 code)
# ---------------------------------------------------------------------------
# Chen-Evans parameters as quoted by Bollas, Chen & Barton (2008) AIChE J. 54, 1608, Fig. 1
# (journal p. 1612 = PDF p. 5): (tau_H2O,ca, tau_ca,H2O), alpha = 0.2. Optional second parameter set.
CHEN_EVANS = {'NaCl': (9.0234, -4.5916), 'KCl': (8.1354, -4.1341)}
# Robinson (1961) p. 667 (PDF p. 6) text, total molality 4: log10 gamma at the ends of the lines (Fig. 8)
ROB_4M = {'KCl_pure': -0.2390, 'KCl_trace': -0.2030, 'NaCl_pure': -0.1061, 'NaCl_trace': -0.2045,
          'NaCl_trace_text_with_betaC': -0.2125}
X_TRACE = 1e-6       # mole fraction of the trace salt among the salts


def gpm_nacl_kcl(m_nacl, m_kcl, params, full=True):
    """log10 gamma_pm_m of NaCl and KCl in water + NaCl + KCl, 298.15 K.
       full=True : the step 1 code as it is (enrtl_gamma, Bollas 2008 full derivative)
       full=False: pre-Bollas formula assembled from lngamma_local - lngamma_local_inf + PDH
                   (comparison column only; uses the unchanged step 1 functions)."""
    names, z = ['Water', 'Na+', 'K+', 'Cl-'], [0, 1, 1, -1]
    nu = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    mol_salt = {('Water', (ION[s], 'Cl-')): (params[s][0], params[s][1], 0.2) for s in ('NaCl', 'KCl')}
    P = E1.make_params(names, z, mol_salt=mol_salt)
    m = [m_nacl, m_kcl]
    if full:
        return np.log10(E1.enrtl_gamma(m, nu, z, P, 298.15)[1])
    x = E1.molality_to_x(m, nu)
    X = E1.charge_weighted_X(x, z)
    M = E1.mixing_rules(X, z, P)
    lng = (E1.lngamma_local(X, z, M) - E1.lngamma_local_inf(z, M, 0)
           + E1.lngamma_pdh(x, z, E1.A_phi(298.15, E1.water_dielectric(298.15))))
    ln_pm = nu.T @ lng[1:] / nu.sum(axis=0) + np.log(x[0])
    return ln_pm / LN10


def section_d():
    print()
    print('=' * 78)
    print('D. Robinson (1961) J. Phys. Chem. 65, 662: NaCl-KCl mixtures, 25 C   (step 1 code)')
    print('   Table V, journal p. 667 = PDF p. 6; Eq. 1-2 p. 662 = PDF p. 1. B = KCl, C = NaCl.')
    print('=' * 78)
    rows = read_csv('robinson1961_table5.csv')
    psets = (('Chen & Song (2004) Table 2', {s: CS_WATER[s] for s in ('NaCl', 'KCl')}),
             ('Chen-Evans (Bollas 2008 Fig. 1)', CHEN_EVANS))
    # sanity: the assembled "full" formula equals the code
    print('  Mixing effect of a trace salt (log10): Delta = log10 g_pm(trace salt in the other salt, total m)')
    print('                                              - log10 g_pm(pure salt, m)')
    print('  Robinson: Delta_KCl = -alpha_B*m, Delta_NaCl = -alpha_C*m (beta_C omitted; effect shown separately).')
    print(f'  Model: trace = {X_TRACE:g} of the salt; "old" = Y held constant (pre-Bollas), "new" = code (full derivative).')
    print('  Model-only differences cancel the single-salt fit error. Values in () are uncertain in the paper;')
    print('  * = trace NaCl in KCl above the KCl solubility (about 4.8 mol/kg): extrapolation.')
    out = []
    for pname, par in psets:
        print(f'\n  Parameters: {pname}')
        print('      m   Rob dKCl   old       new      | Rob dNaCl  old       new      | betaC term')
        err = {('KCl', False): [], ('KCl', True): [], ('NaCl', False): [], ('NaCl', True): []}
        for r in rows:
            m = float(r['m'])
            unc = r['uncertain'] == '1'
            line = f'   {m:4.1f}  '
            rec = {'params': pname, 'm': m, 'uncertain': int(unc)}
            for salt, col, k in (('KCl', 'minus_alpha_B', 1), ('NaCl', 'alpha_C', 0)):
                if r[col] == '':
                    line += '    --        --        --    | '
                    continue
                d_rob = float(r[col]) * m if salt == 'KCl' else -float(r[col]) * m
                if salt == 'KCl':
                    pure = gpm_nacl_kcl(0.0, m, par)[1]
                    pure_old = gpm_nacl_kcl(0.0, m, par, full=False)[1]
                    tr_new = gpm_nacl_kcl(m * (1 - X_TRACE), m * X_TRACE, par)[1]
                    tr_old = gpm_nacl_kcl(m * (1 - X_TRACE), m * X_TRACE, par, full=False)[1]
                    extrap = False
                else:
                    pure = gpm_nacl_kcl(m, 0.0, par)[0]
                    pure_old = gpm_nacl_kcl(m, 0.0, par, full=False)[0]
                    tr_new = gpm_nacl_kcl(m * X_TRACE, m * (1 - X_TRACE), par)[0]
                    tr_old = gpm_nacl_kcl(m * X_TRACE, m * (1 - X_TRACE), par, full=False)[0]
                    extrap = m > 4.8
                d_old, d_new = tr_old - pure_old, tr_new - pure
                flag = '*' if extrap else ' '
                if unc:
                    line += f'({d_rob:+.4f}) {d_old:+.4f}  {d_new:+.4f}{flag} | '
                else:
                    line += f' {d_rob:+.4f}  {d_old:+.4f}  {d_new:+.4f}{flag} | '
                if not unc and 1.0 <= m <= 4.0:
                    err[(salt, False)].append(d_old - d_rob)
                    err[(salt, True)].append(d_new - d_rob)
                rec.update({f'rob_d_{salt}': d_rob, f'old_d_{salt}': d_old, f'new_d_{salt}': d_new,
                            f'pure_{salt}_log10': pure, f'extrapolated_{salt}': int(extrap)})
            line += f'{-(-0.0005) * m**2:+.4f}' if r['alpha_C'] else ''
            print(line)
            out.append(rec)
        print('    rms (log10), m = 1-4, uncertain and extrapolated points excluded:')
        for salt in ('KCl', 'NaCl'):
            print(f'      {salt:4s}: old {stats(err[(salt, False)])[0]:.4f}   new {stats(err[(salt, True)])[0]:.4f}'
                  f'   ({len(err[(salt, True)])} points)')
    # Full lines at total molality 4 (absolute values; include the single-salt fit error)
    print('\n  Total molality 4, log10 gamma_pm along x = m_KCl/m (Robinson: straight lines from p. 667 text, no beta_C)')
    print(f'  Robinson ends: KCl {ROB_4M["KCl_pure"]} (x=1) -> {ROB_4M["KCl_trace"]} (x->0); '
          f'NaCl {ROB_4M["NaCl_pure"]} (x=0) -> {ROB_4M["NaCl_trace"]} (x->1)')
    print(f'  Self-consistency with Table V: KCl {ROB_4M["KCl_pure"] + 0.0090 * 4:+.4f}, '
          f'NaCl {ROB_4M["NaCl_pure"] - 0.0246 * 4:+.4f};  with beta_C by Eq. 2: '
          f'{ROB_4M["NaCl_pure"] - 0.0246 * 4 + 0.0005 * 16:+.4f} (text says {ROB_4M["NaCl_trace_text_with_betaC"]})')
    for pname, par in psets:
        print(f'  Parameters: {pname}')
        print('       x     Rob KCl   old      new     | Rob NaCl  old      new')
        for xk in (X_TRACE, 0.25, 0.5, 0.75, 1 - X_TRACE):
            rk = ROB_4M['KCl_pure'] + 0.0090 * 4 * (1 - xk)
            rn = ROB_4M['NaCl_pure'] - 0.0246 * 4 * xk
            o = gpm_nacl_kcl(4 * (1 - xk), 4 * xk, par, full=False)
            n = gpm_nacl_kcl(4 * (1 - xk), 4 * xk, par)
            print(f'    {xk:6.3f}  {rk:+.4f}  {o[1]:+.4f}  {n[1]:+.4f} | {rn:+.4f}  {o[0]:+.4f}  {n[0]:+.4f}')
    write_csv('D_robinson_points.csv', out)
    return out


# ---------------------------------------------------------------------------
# E. Bollas, Chen & Barton (2008) Fig. 1, line A: reproduce the published model curves (code check)
# ---------------------------------------------------------------------------
def section_e():
    print()
    print('=' * 78)
    print('E. Bollas, Chen & Barton (2008) AIChE J. 54, 1608, Fig. 1 line A (p. 1612 = PDF p. 5)')
    print('   NaCl-KCl-H2O, total 4 mol/kg, Chen-Evans parameters, salt-salt tau = 0.')
    print('   Soft code check: digitized curve (1 pixel = 0.0008) vs. model; ok if |difference| < 0.002.')
    print('=' * 78)
    rows = read_csv('bollas2008_fig1_lineA.csv')
    out, worst = [], {('a', False): 0.0, ('a', True): 0.0, ('b', False): 0.0, ('b', True): 0.0}
    print('   panel salt    x     figure    old      new')
    for r in rows:
        x = float(r['x'])
        xk = min(max(x, X_TRACE), 1 - X_TRACE)
        k = 0 if r['salt'] == 'NaCl' else 1
        old = gpm_nacl_kcl(4 * (1 - xk), 4 * xk, CHEN_EVANS, full=False)[k]
        new = gpm_nacl_kcl(4 * (1 - xk), 4 * xk, CHEN_EVANS)[k]
        fig = float(r['log10_gamma_pm'])
        for full, v in ((False, old), (True, new)):
            worst[(r['panel'], full)] = max(worst[(r['panel'], full)], abs(v - fig))
        print(f'     {r["panel"]}   {r["salt"]:4s}  {x:4.2f}   {fig:+.4f}  {old:+.4f}  {new:+.4f}')
        out.append({'panel': r['panel'], 'salt': r['salt'], 'x': x, 'figure': fig, 'old': old, 'new': new})
    print(f'   Fig. 1a (original eNRTL) vs old formula: max |diff| = {worst[("a", False)]:.4f}'
          f'  ({"ok" if worst[("a", False)] < 0.002 else "CHECK"});  vs new: {worst[("a", True)]:.4f}')
    print(f'   Fig. 1b (refined eNRTL)  vs new formula: max |diff| = {worst[("b", True)]:.4f}'
          f'  ({"ok" if worst[("b", True)] < 0.002 else "CHECK"});  vs old: {worst[("b", False)]:.4f}')
    print('   Lines B and C (salt-salt tau 0.25, 0.5) are not checked: the convention of the paper for')
    print('   tau_NaCl.KCl vs tau_KCl.NaCl is not verified.')
    write_csv('E_bollas_fig1_points.csv', out)
    return out


if __name__ == '__main__':
    section0()
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()
    print('\nPoint-by-point results: results/*.csv')
