"""
Self-check for Step 3 (mixed solvents + Born term).

Run it next to enrtl_mix_skeleton.py (local step3 folder; it also needs the
finished Steps 1 and 2 in ../step1_enrtl and ../step2_temperature), or from the
repo's test/ folder (it then finds the files in ../eNRTL):
    python check_enrtl_mix.py

Each TODO has its own test(s); fix the first FAIL / TODO before moving on.
Reference numbers come from an independent implementation. Test 6f compares
with Chen & Song (2004) Fig. 3 (KCl at infinite dilution in water-methanol,
computed by the authors in Aspen Properties); test 6g with the Akerlof (1930)
data in their Fig. 2 (values read from the log-scale figure, about +-10 %).
"""
import os
import sys
import numpy as np

# Find enrtl_mix_skeleton.py both locally (same folder) and in the GitHub repo (../eNRTL)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eNRTL'))
sys.path.insert(0, HERE)
import enrtl_mix_skeleton as S

TOL = 1e-6
results = []
N4, Z4 = ['Water', 'Methanol', 'K+', 'Cl-'], [0, 0, 1, -1]
WM = {('Water', 'Methanol'): (('ab', 4.824, -1329.544), ('ab', -2.626, 828.387), 0.3)}
KCL = {('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2), ('Methanol', ('K+', 'Cl-')): (7.675, -2.531, 0.2)}
NACL = {('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2), ('Methanol', ('Na+', 'Cl-')): (8.500, -3.546, 0.2)}


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n        {detail}" if detail else ""))


def close(got, expected, tol=TOL):
    got = np.asarray(got, float)
    expected = np.asarray(expected, float)
    return got.shape == expected.shape and np.allclose(got, expected, atol=tol, rtol=tol)


def fmt(a):
    return np.array2string(np.asarray(a, float), precision=6, suppress_small=True)


def run(name, test):
    try:
        test()
    except NotImplementedError as e:
        results.append(False)
        print(f"[TODO] {name}  ({e})")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] {name}  (error: {type(e).__name__}: {e})")


# ---------------------------------------------------------------------------
# TODO 1: dielectric
# ---------------------------------------------------------------------------
def test_1():
    got = [S.dielectric('Methanol', 298.15), S.dielectric('Methanol', 323.15), S.dielectric('Ethanol', 298.15)]
    exp = [32.6146, 29.29177286, 24.1113]
    report("1a. dielectric: methanol 298 / 323 K, ethanol 298 K", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    got = [S.dielectric('Water', T) for T in (273.15, 298.15, 350.0)]
    exp = [S.E1.water_dielectric(T) for T in (273.15, 298.15, 350.0)]
    report("1b. dielectric('Water', T) == Step 1 water_dielectric(T)", close(got, exp), f"got {fmt(got)}")


# ---------------------------------------------------------------------------
# TODO 2: salt_free_fractions
# ---------------------------------------------------------------------------
def test_2():
    xp, wp = S.salt_free_fractions([0.6, 0.3, 0.05, 0.05], Z4, N4)
    ok = close(xp, [2 / 3, 1 / 3, 0, 0]) and close(wp, [0.52929666, 0.47070334, 0, 0])
    report("2a. salt-free mole and mass fractions, [water, methanol, K+, Cl-]", ok,
           f"x' got {fmt(xp)}, w' got {fmt(wp)} (expected [0.529297 0.470703 0 0])")
    xp, wp = S.salt_free_fractions([0.05, 0.6, 0.05, 0.3], [1, 0, -1, 0], ['K+', 'Water', 'Cl-', 'Methanol'])
    ok = close(xp, [0, 2 / 3, 0, 1 / 3]) and close(wp, [0, 0.52929666, 0, 0.47070334])
    report("2b. same, species in a different order (decide by z, not by position)", ok,
           f"x' got {fmt(xp)}, w' got {fmt(wp)}")


# ---------------------------------------------------------------------------
# TODO 3: solvent_properties
# ---------------------------------------------------------------------------
def test_3():
    x = [0.6, 0.3, 0.05, 0.05]
    got = S.solvent_properties(x, Z4, N4, 298.15)
    exp = [22.69086667, 0.91540948, 56.91217502]
    report("3a. M_s, d_s, eps_s of water-methanol (x' = 2/3, 1/3) at 298.15 K", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.solvent_properties(x, Z4, N4, 323.15)
    exp = [22.69086667, 0.89975737, 50.95465316]
    report("3b. same at 323.15 K", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.solvent_properties([0.9, 0.05, 0.05], [0, 1, -1], ['Water', 'K+', 'Cl-'], 330.0)
    exp = [18.0153, S.E2.water_density(330.0), S.E1.water_dielectric(330.0)]
    report("3c. pure water limit: (18.0153, water_density, water_dielectric)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")


# ---------------------------------------------------------------------------
# TODO 4: lngamma_born
# ---------------------------------------------------------------------------
def test_4():
    got = S.lngamma_born([0, 1, -1], ['Water', 'K+', 'Cl-'], 310.0, S.E1.water_dielectric(310.0))
    report("4a. pure water: Born correction is 0", close(got, [0, 0, 0]), f"got {fmt(got)}")
    got = S.lngamma_born([0, 1, -1], ['Methanol', 'K+', 'Cl-'], 298.15, 32.6146)
    exp = [0.0, 2.31256296, 2.59312687]
    report("4b. K+ and Cl- in pure methanol at 298.15 K (mean 2.453 = Chen & Song Fig. 3)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}, mean of ions {np.mean(np.asarray(got)[1:]):.4f}")


# ---------------------------------------------------------------------------
# TODO 5: solvent_salt_x
# ---------------------------------------------------------------------------
def test_5():
    got = S.solvent_salt_x([1.0], ['Water'], [1.0, 0.5], [[1, 2], [1, 0], [0, 1]])
    exp = S.E1.molality_to_x([1.0, 0.5], [[1, 2], [1, 0], [0, 1]])
    report("5a. water only reproduces Step 1 molality_to_x (KOH 1 + K2CO3 0.5 mol/kg)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.solvent_salt_x([0.5, 0.5], ['Water', 'Methanol'], [1.0], [[1], [1]])
    exp = [0.6118822448, 0.3440247864, 0.0220464844, 0.0220464844]
    report("5b. KCl 1 mol/kg in 50 wt% methanol", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.solvent_salt_x([0.7, 0.2, 0.1], ['Water', 'Methanol', 'Ethanol'], [0.5, 0.3], [[1, 0], [0, 1], [1, 1]])
    exp = [0.7951134101, 0.1277270602, 0.044418486, 0.0102315762, 0.0061389457, 0.0163705218]
    report("5c. three solvents, two salts", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")


# ---------------------------------------------------------------------------
# TODO 6: enrtl_gamma_mix
# ---------------------------------------------------------------------------
X50 = np.array([0.6118822448, 0.3440247864, 0.0220464844, 0.0220464844])
N5, Z5, NU5 = ['Water', 'Methanol', 'Na+', 'K+', 'Cl-'], [0, 0, 1, 1, -1], [[1, 0], [0, 1], [1, 1]]


def test_6():
    T = 323.15
    names, z = ['Water', 'Na+', 'Cl-'], [0, 1, -1]
    ms = {('Water', ('Na+', 'Cl-')): (('cg', 8.898, 1.349, 2.954), ('cg', -4.551, -0.180, -3.042), 0.2)}
    x = S.E1.molality_to_x([1.0], [[1], [1]])
    got = S.enrtl_gamma_mix(x, z, names, T, mol_salt=ms)
    exp = S.E2.enrtl_gamma_T([1.0], [[1], [1]], z, names, T, mol_salt=ms)[0]
    report("6a. water as the only solvent reproduces Step 2 enrtl_gamma_T (NaCl 1 mol/kg, 323.15 K)",
           close(got, exp, 1e-10), f"got {fmt(got)}, expected {fmt(exp)}")
    x4 = np.array([x[0], 0.0, x[1], x[2]])
    got4 = S.enrtl_gamma_mix(x4, [0, 0, 1, -1], ['Water', 'Methanol', 'Na+', 'Cl-'], T, mol_mol=WM,
                             mol_salt={**ms, ('Methanol', ('Na+', 'Cl-')): (8.5, -3.546, 0.2)})
    report("6b. adding methanol with x = 0 changes nothing for water and the ions", close(got4[[0, 2, 3]], exp, 1e-10),
           f"got {fmt(got4[[0, 2, 3]])}")
    got = S.enrtl_gamma_mix(X50, Z4, N4, 298.15, WM, KCL)
    exp = [1.01500998, 1.38185974, 2.69576191, 2.92711644]
    report("6c. KCl 1 mol/kg in 50 wt% methanol, 298.15 K", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    got = S.enrtl_gamma_mix(X50, Z4, N4, 323.15, WM, KCL)
    exp = [1.03532275, 1.41772501, 2.63664195, 2.86935784]
    report("6d. same at 323.15 K (tau of water-methanol and eps, d change with T)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    x5 = S.solvent_salt_x([0.7, 0.3], ['Water', 'Methanol'], [0.5, 0.5], NU5)
    got = S.enrtl_gamma_mix(x5, Z5, N5, 308.15, WM, {**KCL, **NACL})
    exp = [1.00762291, 1.55797594, 1.14742641, 1.32282232, 1.21723042]
    report("6e. NaCl 0.5 + KCl 0.5 mol/kg in 30 wt% methanol, 308.15 K", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    # Chen & Song (2004) Fig. 3: KCl at infinite dilution, ln gamma_pm* split into NRTL and Born parts
    fig3 = {0.5: (2.0, 1.3, 0.72), 1.0: (7.25, 4.8, 2.45)}   # (total, NRTL, Born) read from the figure
    lines, ok = [], True
    for wm, (t_fig, n_fig, b_fig) in fig3.items():
        xx = S.solvent_salt_x([1 - wm, wm], ['Water', 'Methanol'], [1e-9], [[1], [1]])
        g = S.enrtl_gamma_mix(xx, Z4, N4, 298.15, WM, KCL)
        es = S.solvent_properties(xx, Z4, N4, 298.15)[2]
        b = S.lngamma_born(Z4, N4, 298.15, es)
        total, born = 0.5 * np.log(g[2] * g[3]), 0.5 * (b[2] + b[3])
        nrtl = total - born
        ok = ok and abs(total - t_fig) < 0.15 and abs(nrtl - n_fig) < 0.15 and abs(born - b_fig) < 0.15
        lines.append(f"w_MeOH = {wm}: total {total:.3f} (fig ~{t_fig}), NRTL {nrtl:.3f} (fig ~{n_fig}), "
                     f"Born {born:.3f} (fig ~{b_fig})")
    report("6f. reproduces Chen & Song (2004) Fig. 3 (KCl, infinite dilution, within 0.15 in ln gamma)", ok,
           "\n        ".join(lines))
    # Akerlof (1930) data, Chen & Song (2004) Fig. 2 (KCl squares, read from the log-scale figure)
    akerlof = {0.1: 1.45, 0.2: 2.15, 0.3: 3.2, 0.4: 5.2, 0.5: 8.3, 0.6: 16.0, 0.7: 31.0, 0.8: 72.0, 0.9: 200.0}
    lines, calc = [], {}
    for wm, g_exp in akerlof.items():
        xx = S.solvent_salt_x([1 - wm, wm], ['Water', 'Methanol'], [1e-9], [[1], [1]])
        g = S.enrtl_gamma_mix(xx, Z4, N4, 298.15, WM, KCL)
        calc[wm] = np.sqrt(g[2] * g[3])
        lines.append(f"w_MeOH = {wm}: model {calc[wm]:8.2f}   Akerlof ~{g_exp:6.1f}")
    ok = calc[0.3] < akerlof[0.3] and calc[0.9] > akerlof[0.9]
    report("6g. same failure as the paper: too LOW at low methanol, too HIGH at high methanol", ok,
           "\n        ".join(lines))
    x = S.solvent_salt_x([1.0], ['Water'], [1e-10], [[1], [1]])
    got = S.enrtl_gamma_mix(x, [0, 1, -1], ['Water', 'K+', 'Cl-'], 298.15,
                            mol_salt={('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2)})
    report("6h. infinite dilution in pure water: gamma* of the ions -> 1 (reference state)",
           close(got[1:], [1, 1], 1e-4), f"got {fmt(got)}")
    order = [1, 0, 3, 2]   # [Methanol, Water, Cl-, K+]: water is no longer species 0
    got = S.enrtl_gamma_mix(X50[order], [Z4[i] for i in order], [N4[i] for i in order], 298.15, WM, KCL)
    exp = np.array([1.01500998, 1.38185974, 2.69576191, 2.92711644])[order]
    report("6i. species in another order (water not first) gives the same gamma (use names.index('Water'))",
           close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")


# ---------------------------------------------------------------------------
# TODO 7: gamma_pm_molal
# ---------------------------------------------------------------------------
def test_7():
    g = np.array([1.01500998, 1.38185974, 2.69576191, 2.92711644])
    got = S.gamma_pm_molal(g, X50, Z4, [[1], [1]])
    report("7a. KCl in 50 wt% methanol: x_S is water + methanol together", close(got, [2.68519866]),
           f"got {fmt(got)}, expected [2.685199]")
    x5 = S.solvent_salt_x([0.7, 0.3], ['Water', 'Methanol'], [0.5, 0.5], NU5)
    g = np.array([1.00762291, 1.55797594, 1.14742641, 1.32282232, 1.21723042])
    got = S.gamma_pm_molal(g, x5, Z5, NU5)
    report("7b. two salts: one gamma_pm per salt", close(got, [1.13474638, 1.21839229]),
           f"got {fmt(got)}, expected [1.134746 1.218392]")
    T = 323.15
    names, z = ['Water', 'Na+', 'Cl-'], [0, 1, -1]
    ms = {('Water', ('Na+', 'Cl-')): (('cg', 8.898, 1.349, 2.954), ('cg', -4.551, -0.180, -3.042), 0.2)}
    x = S.E1.molality_to_x([1.0], [[1], [1]])
    g = S.enrtl_gamma_mix(x, z, names, T, mol_salt=ms)
    got = S.gamma_pm_molal(g, x, z, [[1], [1]])
    exp = S.E2.enrtl_gamma_T([1.0], [[1], [1]], z, names, T, mol_salt=ms)[1]
    report("7c. water only: same gamma_pm (molality) as Step 2 (needs TODO 6)", close(got, exp, 1e-10),
           f"got {fmt(got)}, expected {fmt(exp)}")


if __name__ == "__main__":
    run("1. dielectric", test_1)
    run("2. salt_free_fractions", test_2)
    run("3. solvent_properties", test_3)
    run("4. lngamma_born", test_4)
    run("5. solvent_salt_x", test_5)
    run("6. enrtl_gamma_mix", test_6)
    run("7. gamma_pm_molal", test_7)
    print(f"\n{sum(results)} / {len(results)} checks passed")
