"""
Self-check for Step 1 (eNRTL), GENERAL multi-component version.

Run it next to enrtl_skeleton.py and check_data.npz (local step1 folder),
or from the repo's test/ folder (it then finds ../eNRTL/enrtl_skeleton.py):
    python check_enrtl.py

Each TODO has its own test(s). Every test feeds that function FIXED inputs
(not the output of your earlier functions), so a FAIL points to the function
named in that test. Fix the first FAIL / TODO before moving on.

Reference numbers (check_data.npz) come from an independent implementation of
Chen & Song (2004). Its local-composition term was checked against numerical
derivatives of the excess Gibbs energy (Eq. 11) for a 6-species system
(water, methanol, Na+, K+, Cl-, SO4-2 with electrolyte-electrolyte parameters),
and it reproduces Robinson & Stokes (1970) data for NaCl, KCl and Na2SO4 within
a few percent. Some parameters of the 6-species "test system" are made-up
values, used only to exercise every term of the equations.
"""
import os
import sys
import numpy as np

# Find enrtl_skeleton.py both locally (same folder) and in the GitHub repo (../eNRTL)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eNRTL'))
sys.path.insert(0, HERE)

import enrtl_skeleton as S

TOL = 1e-6
results = []
REF = np.load(os.path.join(HERE, 'check_data.npz'))

# Fixed inputs used by several tests ---------------------------------------
X_NACL_1M = np.array([0.96522246, 0.01738877, 0.01738877])
X_NA2SO4_1M = np.array([0.94872529, 0.03418314, 0.01709157])
XW_NA2SO4_1M = np.array([0.94872529, 0.03418314, 0.03418314])

NAMES_NACL, Z_NACL = ['Water', 'Na+', 'Cl-'], [0, 1, -1]
NAMES_NA2SO4, Z_NA2SO4 = ['Water', 'Na+', 'SO4-2'], [0, 1, -2]
NAMES_CX = ['Water', 'Methanol', 'Na+', 'K+', 'Cl-', 'SO4-2']
Z_CX = [0, 0, 1, 1, -1, -2]


def params_nacl():
    return S.make_params(NAMES_NACL, Z_NACL, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2)})


def params_na2so4():
    return S.make_params(NAMES_NA2SO4, Z_NA2SO4, mol_salt={('Water', ('Na+', 'SO4-2')): (7.934, -3.863, 0.2)})


def params_cx():
    """6-species test system. Values for K2SO4 and the methanol-sulfate pairs are made up."""
    return S.make_params(NAMES_CX, Z_CX,
        mol_mol={('Water', 'Methanol'): (0.365, 0.152, 0.3)},
        mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2), ('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2),
                  ('Water', ('Na+', 'SO4-2')): (7.934, -3.863, 0.2), ('Water', ('K+', 'SO4-2')): (7.5, -3.7, 0.2),
                  ('Methanol', ('Na+', 'Cl-')): (8.5, -3.546, 0.2), ('Methanol', ('K+', 'Cl-')): (7.675, -2.531, 0.2),
                  ('Methanol', ('Na+', 'SO4-2')): (9.0, -3.0, 0.2), ('Methanol', ('K+', 'SO4-2')): (8.8, -2.9, 0.2)},
        salt_salt={(('Na+', 'Cl-'), ('K+', 'Cl-')): (0.3, -0.2, 0.2),
                   (('Na+', 'Cl-'), ('Na+', 'SO4-2')): (1.327, -0.575, 0.2)})


def ref_M(tag):
    """Reference mixing-rule tables, used as FIXED input for TODO 5 and 6 tests."""
    return {k: REF[f'{tag}_{k}'] for k in ('Y', 'G_mol', 'tau_mol', 'G_cat', 'tau_cat', 'G_an', 'tau_an')}


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n        {detail}" if detail else ""))


def close(got, expected, tol=TOL):
    got = np.asarray(got, float)
    expected = np.asarray(expected, float)
    return got.shape == expected.shape and np.allclose(got, expected, atol=tol, rtol=tol)


def fmt(a):
    return np.array2string(np.asarray(a, float), precision=6, suppress_small=True)


def where_wrong(got, expected, tol=TOL):
    got = np.asarray(got, float)
    expected = np.asarray(expected, float)
    if got.shape != expected.shape:
        return f"shape {got.shape}, expected {expected.shape}"
    bad = np.argwhere(~np.isclose(got, expected, atol=tol, rtol=tol))
    shown = ", ".join(f"{tuple(int(i) for i in b)}: got {got[tuple(b)]:.6f} expected {expected[tuple(b)]:.6f}" for b in bad[:4])
    return f"{len(bad)} wrong entries, e.g. " + shown


def run(name, test):
    try:
        test()
    except NotImplementedError as e:
        results.append(False)
        print(f"[TODO] {name}  ({e})")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] {name}  (error: {type(e).__name__}: {e})")


def test_1():
    got = S.molality_to_x([1.0], [[1], [1]])
    report("1a. molality_to_x, NaCl 1 mol/kg (one salt = one column)", close(got, X_NACL_1M),
           f"got {fmt(got)}, expected {fmt(X_NACL_1M)}")
    got = S.molality_to_x([1.0], [[2], [1]])
    report("1b. molality_to_x, Na2SO4 1 mol/kg (2 Na+ per salt)", close(got, X_NA2SO4_1M),
           f"got {fmt(got)}, expected {fmt(X_NA2SO4_1M)}")
    got = S.molality_to_x([1.0, 0.5], [[1, 2], [1, 0], [0, 1]])
    exp = [0.94068638, 0.03389349, 0.01694675, 0.00847337]
    report("1c. molality_to_x, KOH 1 + K2CO3 0.5 mol/kg -> [water, K+, OH-, CO3-2]", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.molality_to_x([1.0, 0.3, 0.2], [[1, 2, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    exp = [0.94388554, 0.03060789, 0.01700438, 0.00510131, 0.00340088]
    report("1d. molality_to_x, KOH + K2CO3 + KHCO3 -> [water, K+, OH-, CO3-2, HCO3-]", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")


def test_1e():
    good = np.array([0.94068638, 0.03389349, 0.01694675, 0.00847337])
    bad = np.array([0.94872529, 0.02563736, 0.01709157, 0.00854579])   # K2CO3 written as releasing 1 K+
    z = [0, 1, -1, -2]
    g, b = S.charge_balance(good, z), S.charge_balance(bad, z)
    report("1e. charge_balance: correct matrix -> 0, wrong matrix -> -0.008546",
           abs(g) < 1e-7 and close(b, -0.00854579, 1e-6),
           f"correct case got {g:.2e} (expected 0), wrong case got {b:.6f} (expected -0.008546)")


# ---------------------------------------------------------------------------
# TODO 2: water_dielectric
# ---------------------------------------------------------------------------
def test_2():
    got = [S.water_dielectric(298.15), S.water_dielectric(323.15)]
    expected = [78.52, 70.21944505]
    report("2. water_dielectric at 298.15 K and 323.15 K", close(got, expected),
           f"got {fmt(got)}, expected {fmt(expected)}")


# ---------------------------------------------------------------------------
# TODO 3: charge_weighted_X
# ---------------------------------------------------------------------------
def test_3():
    got = S.charge_weighted_X(X_NA2SO4_1M, (0, 1, -2))
    report("3a. charge_weighted_X, Na2SO4 (anion charge -2)", close(got, XW_NA2SO4_1M),
           f"got {fmt(got)}, expected {fmt(XW_NA2SO4_1M)}")
    x5 = [0.94388554, 0.03060789, 0.01700438, 0.00510131, 0.00340088]
    exp = [0.94388554, 0.03060789, 0.01700438, 0.01020262, 0.00340088]
    got = S.charge_weighted_X(x5, [0, 1, -1, -2, -1])
    report("3b. charge_weighted_X, KOH + K2CO3 + KHCO3 (5 species, lists as input)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.charge_weighted_X([0.70, 0.20, 0.06, 0.03], [0, 0, 1, -2])
    exp = [0.70, 0.20, 0.06, 0.06]
    report("3c. charge_weighted_X, water + methanol + K+ + CO3-2 (two molecules, C = 1)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")


# ---------------------------------------------------------------------------
# TODO 4a: charge_fractions_Y
# ---------------------------------------------------------------------------
def test_4a():
    # Deliberately NOT electroneutral: cations sum to 0.04, the anion to 0.05.
    # A real solution always has equal sums, so this input catches code that
    # divides by the wrong sum (e.g. the anion sum for the cations, or the total).
    got = S.charge_fractions_Y([0.91, 0.02, 0.02, 0.05], [0, 1, 1, -1])
    exp = [0.0, 0.5, 0.5, 1.0]
    report("4a-1. charge_fractions_Y, [water, Na+, K+, Cl-] (cation sum 0.04 != anion sum 0.05)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.charge_fractions_Y(REF['cx_X'], Z_CX)
    report("4a-2. charge_fractions_Y, 6-species test system", close(got, REF['cx_Y']),
           f"got {fmt(got)}, expected {fmt(REF['cx_Y'])}")


# ---------------------------------------------------------------------------
# TODO 4b-4d: cell tables
# ---------------------------------------------------------------------------
def test_4b():
    G, T = S.molecule_cell_tables(REF['nacl_Y'], Z_NACL, params_nacl())
    ok = close(G, REF['nacl_G_mol']) and close(T, REF['nacl_tau_mol'])
    report("4b-1. molecule_cell_tables, NaCl (G_mol[Na+, water] = 2.483826, tau = -4.549)", ok,
           "" if ok else "G: " + where_wrong(G, REF['nacl_G_mol']) + " | tau: " + where_wrong(T, REF['nacl_tau_mol']))
    G, T = S.molecule_cell_tables(REF['cx_Y'], Z_CX, params_cx())
    ok = close(G, REF['cx_G_mol']) and close(T, REF['cx_tau_mol'])
    report("4b-2. molecule_cell_tables, 6-species test system", ok,
           "" if ok else "G: " + where_wrong(G, REF['cx_G_mol']) + " | tau: " + where_wrong(T, REF['cx_tau_mol']))


def test_4c():
    G, T = S.cation_cell_tables(REF['nacl_Y'], Z_NACL, params_nacl(), REF['nacl_tau_mol'])
    ok = close(G, REF['nacl_G_cat']) and close(T, REF['nacl_tau_cat'])
    report("4c-1. cation_cell_tables, NaCl (G_cat[water, Na+, Cl-] = 0.169111)", ok,
           "" if ok else "G: " + where_wrong(G, REF['nacl_G_cat']) + " | tau: " + where_wrong(T, REF['nacl_tau_cat']))
    G, T = S.cation_cell_tables(REF['cx_Y'], Z_CX, params_cx(), REF['cx_tau_mol'])
    ok = close(G, REF['cx_G_cat']) and close(T, REF['cx_tau_cat'])
    report("4c-2. cation_cell_tables, 6-species test system", ok,
           "" if ok else "G: " + where_wrong(G, REF['cx_G_cat']) + " | tau: " + where_wrong(T, REF['cx_tau_cat']))


def test_4d():
    G, T = S.anion_cell_tables(REF['nacl_Y'], Z_NACL, params_nacl(), REF['nacl_tau_mol'])
    ok = close(G, REF['nacl_G_an']) and close(T, REF['nacl_tau_an'])
    report("4d-1. anion_cell_tables, NaCl", ok,
           "" if ok else "G: " + where_wrong(G, REF['nacl_G_an']) + " | tau: " + where_wrong(T, REF['nacl_tau_an']))
    G, T = S.anion_cell_tables(REF['cx_Y'], Z_CX, params_cx(), REF['cx_tau_mol'])
    ok = close(G, REF['cx_G_an']) and close(T, REF['cx_tau_an'])
    report("4d-2. anion_cell_tables, 6-species test system", ok,
           "" if ok else "G: " + where_wrong(G, REF['cx_G_an']) + " | tau: " + where_wrong(T, REF['cx_tau_an']))


# ---------------------------------------------------------------------------
# TODO 5a: cell_sums
# ---------------------------------------------------------------------------
def test_5a():
    got = S.cell_sums(REF['cx_X'], Z_CX, ref_M('cx'))
    bad = []
    for k in ('S_mol', 'N_mol', 'S_cat', 'N_cat', 'S_an', 'N_an'):
        if k not in got:
            bad.append(f"missing key {k}")
        elif not close(got[k], REF[f'cx_{k}']):
            bad.append(f"{k}: " + where_wrong(got[k], REF[f'cx_{k}']))
    report("5a. cell_sums, 6-species test system", not bad, "\n        ".join(bad))


# ---------------------------------------------------------------------------
# TODO 5b: lngamma_local
# ---------------------------------------------------------------------------
def _gE_lc_total(n, z, M):
    """n * G^E,lc / RT (Eq. 11) with the mixing tables M (and Y) held fixed. Used only to differentiate numerically."""
    n = np.asarray(n, float)
    z = np.asarray(z, float)
    x = n / n.sum()
    X = np.where(z == 0, 1.0, np.abs(z)) * x
    mol, cat, an = np.where(z == 0)[0], np.where(z > 0)[0], np.where(z < 0)[0]
    g = 0.0
    for m in mol:
        g += X[m] * (X * M['G_mol'][:, m] * M['tau_mol'][:, m]).sum() / (X * M['G_mol'][:, m]).sum()
    for c in cat:
        for a in an:
            g += X[c] * M['Y'][a] * (X * M['G_cat'][:, c, a] * M['tau_cat'][:, c, a]).sum() / (X * M['G_cat'][:, c, a]).sum()
    for a in an:
        for c in cat:
            g += X[a] * M['Y'][c] * (X * M['G_an'][:, a, c] * M['tau_an'][:, a, c]).sum() / (X * M['G_an'][:, a, c]).sum()
    return n.sum() * g


def test_5b():
    got = S.lngamma_local(REF['nacl_X'], Z_NACL, ref_M('nacl'))
    report("5b-1. lngamma_local, NaCl 1 mol/kg", close(got, REF['nacl_lg_local']),
           f"got {fmt(got)}, expected {fmt(REF['nacl_lg_local'])}")
    got = S.lngamma_local(REF['na2so4_X'], Z_NA2SO4, ref_M('na2so4'))
    report("5b-2. lngamma_local, Na2SO4 1 mol/kg (charge 2)", close(got, REF['na2so4_lg_local']),
           f"got {fmt(got)}, expected {fmt(REF['na2so4_lg_local'])}")
    got = S.lngamma_local(REF['cx_X'], Z_CX, ref_M('cx'))
    report("5b-3. lngamma_local, 6-species test system", close(got, REF['cx_lg_local']),
           f"got {fmt(got)}, expected {fmt(REF['cx_lg_local'])}")
    n = np.array([30.0, 5.0, 0.9, 0.6, 1.2, 0.15])
    z = np.asarray(Z_CX, float)
    X = np.where(z == 0, 1.0, np.abs(z)) * n / n.sum()
    M = ref_M('cx')
    got = S.lngamma_local(X, Z_CX, M)
    num = _num_grad(lambda nn: _gE_lc_total(nn, Z_CX, M), n)
    report("5b-4. lngamma_local = numerical derivative of G^E (Eq. 11), 6 species", close(got, num, 1e-5),
           f"got {fmt(got)}, derivative {fmt(num)}")


# ---------------------------------------------------------------------------
# TODO 6: lngamma_local_inf
# ---------------------------------------------------------------------------
def test_6():
    for tag, z, label in (('nacl', Z_NACL, 'NaCl'), ('na2so4', Z_NA2SO4, 'Na2SO4'), ('cx', Z_CX, '6-species test system')):
        got = S.lngamma_local_inf(z, ref_M(tag), 0)
        report(f"6. lngamma_local_inf, {label}", close(got, REF[f'{tag}_lg_inf']),
               f"got {fmt(got)}, expected {fmt(REF[f'{tag}_lg_inf'])}")
    x = np.array([1.0, 1e-9, 1e-9]) / (1 + 2e-9)
    X = S.charge_weighted_X(x, Z_NACL)
    M = S.mixing_rules(X, Z_NACL, params_nacl())
    diff = S.lngamma_local(X, Z_NACL, M) - S.lngamma_local_inf(Z_NACL, M, 0)
    report("6. dilute limit: lngamma_local - lngamma_local_inf -> 0 (uses TODO 3-6 together)",
           np.abs(diff).max() < 1e-6, f"got {fmt(diff)}")


def _num_grad(f, n, h=1e-7):
    n = np.asarray(n, float)
    g = np.zeros_like(n)
    for i in range(len(n)):
        e = np.zeros_like(n)
        e[i] = h * n.sum()
        g[i] = (f(n + e) - f(n - e)) / (2 * h * n.sum())
    return g


# ---------------------------------------------------------------------------
# TODO 7: A_phi and lngamma_pdh
# ---------------------------------------------------------------------------
def _gE_pdh_total(n, z, Aphi, M_s=18.0153, rho=14.9):
    """n * G^E,PDH / RT from Eq. 55. Used only to differentiate numerically."""
    n = np.asarray(n, float)
    x = n / n.sum()
    z = np.asarray(z, float)
    Ix = 0.5 * (x * z ** 2).sum()
    return -n.sum() * (1000 / M_s) ** 0.5 * (4 * Aphi * Ix / rho) * np.log(1 + rho * np.sqrt(Ix))


def test_7():
    got = [S.A_phi(298.15, 78.52), S.A_phi(323.15, 70.21944505)]
    exp = [0.39037837, 0.40908738]
    report("7a. A_phi at 298.15 K and 323.15 K", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    A = 0.39037837
    got = S.lngamma_pdh(X_NACL_1M, (0, 1, -1), A)
    exp = [0.00449885, -0.54915271, -0.54915271]
    report("7b. lngamma_pdh, NaCl 1 mol/kg", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.lngamma_pdh(X_NA2SO4_1M, (0, 1, -2), A)
    exp = [0.01544104, -0.71122891, -2.89123876]
    report("7c. lngamma_pdh, Na2SO4 1 mol/kg (uses true x, not X)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    n = np.array([30.0, 2.0, 1.0])
    got = S.lngamma_pdh(n / n.sum(), (0, 1, -2), A)
    num = _num_grad(lambda nn: _gE_pdh_total(nn, (0, 1, -2), A), n)
    report("7d. lngamma_pdh = numerical derivative of G^E,PDH (Eq. 55)", close(got, num, 1e-5),
           f"got {fmt(got)}, derivative {fmt(num)}")


# ---------------------------------------------------------------------------
# TODO 8: enrtl_gamma
# ---------------------------------------------------------------------------
EXPERIMENT = {  # Robinson & Stokes (1970), 25 C, molality-scale mean ionic activity coefficients
    'NaCl': ((['Water', 'Na+', 'Cl-'], [0, 1, -1], [[1], [1]], (8.886, -4.549)),
             {0.1: 0.778, 0.5: 0.681, 1.0: 0.657, 2.0: 0.668, 4.0: 0.783, 6.0: 0.986}),
    'KCl': ((['Water', 'K+', 'Cl-'], [0, 1, -1], [[1], [1]], (8.067, -4.108)),
            {0.1: 0.770, 0.5: 0.649, 1.0: 0.604, 2.0: 0.573, 4.0: 0.577}),
    'Na2SO4': ((['Water', 'Na+', 'SO4-2'], [0, 1, -2], [[2], [1]], (7.934, -3.863)),
               {0.1: 0.445, 0.5: 0.266, 1.0: 0.201, 2.0: 0.152}),
}


def test_8():
    g, gpm = S.enrtl_gamma([1.0], [[1], [1]], Z_NACL, params_nacl(), 298.15)
    ok = close(g, REF['nacl_gamma']) and close(gpm, REF['nacl_gpm'])
    report("8a. enrtl_gamma, NaCl 1 mol/kg", ok,
           f"gamma got {fmt(g)}, expected {fmt(REF['nacl_gamma'])}; gamma_pm_m got {fmt(gpm)}, expected {fmt(REF['nacl_gpm'])}")
    g, gpm = S.enrtl_gamma([1.0], [[2], [1]], Z_NA2SO4, params_na2so4(), 298.15)
    ok = close(g, REF['na2so4_gamma']) and close(gpm, REF['na2so4_gpm'])
    report("8b. enrtl_gamma, Na2SO4 1 mol/kg", ok,
           f"gamma got {fmt(g)}, expected {fmt(REF['na2so4_gamma'])}; gamma_pm_m got {fmt(gpm)}, expected {fmt(REF['na2so4_gpm'])}")
    names, z = ['Water', 'Na+', 'K+', 'Cl-'], [0, 1, 1, -1]
    nu = [[1, 0], [0, 1], [1, 1]]
    P = S.make_params(names, z, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2),
                                          ('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2)})
    g, gpm = S.enrtl_gamma([0.5, 0.5], nu, z, P, 298.15)
    ok = close(g, REF['mix_gamma']) and close(gpm, REF['mix_gpm'])
    report("8c. enrtl_gamma, NaCl 0.5 + KCl 0.5 mol/kg (two salts, one gamma_pm per salt)", ok,
           f"gamma got {fmt(g)}, expected {fmt(REF['mix_gamma'])}; gamma_pm_m got {fmt(gpm)}, expected {fmt(REF['mix_gpm'])}")
    g, gpm = S.enrtl_gamma([1.0, 1e-10], nu, z, P, 298.15)
    ok = close(g[[0, 1, 3]], REF['nacl_gamma'], 1e-6) and close(gpm[0], REF['nacl_gpm'][0], 1e-6)
    report("8d. mixture limit: NaCl 1 + KCl ~0 reproduces pure NaCl", ok,
           f"water/Na+/Cl- got {fmt(g[[0, 1, 3]])}, pure NaCl {fmt(REF['nacl_gamma'])}")
    worst = 0.0
    for m in (0.5, 2.0, 5.0):
        h = 1e-6
        x = S.molality_to_x([m], [[1], [1]])
        lg_p = np.log(S.enrtl_gamma([m + h], [[1], [1]], Z_NACL, params_nacl(), 298.15)[0])
        lg_m = np.log(S.enrtl_gamma([m - h], [[1], [1]], Z_NACL, params_nacl(), 298.15)[0])
        worst = max(worst, abs((x * (lg_p - lg_m) / (2 * h)).sum()))
    report("8e. Gibbs-Duhem consistency (NaCl)", worst < 1e-6, f"largest residual = {worst:.2e}")
    worst = 0.0
    lines = []
    for salt, ((nm, zz, nu1, (t1, t2)), data) in EXPERIMENT.items():
        P1 = S.make_params(nm, zz, mol_salt={(nm[0], (nm[1], nm[2])): (t1, t2, 0.2)})
        for m, g_exp in data.items():
            g_calc = S.enrtl_gamma([m], nu1, zz, P1, 298.15)[1][0]
            dev = 100 * (g_calc / g_exp - 1)
            worst = max(worst, abs(dev))
            lines.append(f"{salt:7s} m = {m:3.1f}  calc {g_calc:.4f}  exp {g_exp:.3f}  ({dev:+.1f}%)")
    report("8f. agreement with Robinson & Stokes data (within 5%)", worst < 5.0, "\n        ".join(lines))


if __name__ == "__main__":
    run("1. molality_to_x", test_1)
    run("1e. charge_balance", test_1e)
    run("2. water_dielectric", test_2)
    run("3. charge_weighted_X", test_3)
    run("4a. charge_fractions_Y", test_4a)
    run("4b. molecule_cell_tables", test_4b)
    run("4c. cation_cell_tables", test_4c)
    run("4d. anion_cell_tables", test_4d)
    run("5a. cell_sums", test_5a)
    run("5b. lngamma_local", test_5b)
    run("6. lngamma_local_inf", test_6)
    run("7. A_phi / lngamma_pdh", test_7)
    run("8. enrtl_gamma", test_8)
    print(f"\n{sum(results)} / {len(results)} checks passed")
