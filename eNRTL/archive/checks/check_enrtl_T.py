"""
Self-check for Step 2 (temperature dependence).

Run it next to enrtl_T_skeleton.py (local step2 folder; it also needs the
finished Step 1 file in ../step1_enrtl), or from the repo's test/ folder
(it then finds ../eNRTL/enrtl_T_skeleton.py and ../eNRTL/enrtl_skeleton.py):
    python check_enrtl_T.py

Each TODO has its own test(s); fix the first FAIL / TODO before moving on.
Reference numbers come from an independent implementation (a separate eNRTL
code and a Clarke-Glew formula written from dG, dH, dCp in J/mol, not from the
table numbers). The A_phi comparison uses water properties from the IAPWS
standards (IAPWS-95 density, IAPWS 1997 dielectric constant).
Experimental NaCl data: Robinson & Stokes (1970) at 25 C, and Clarke & Glew (1985)
J. Phys. Chem. Ref. Data 14, 489, Table 20 A, at 0-100 C.
"""
import os
import sys
import numpy as np

# Find enrtl_T_skeleton.py both locally (same folder) and in the GitHub repo (../eNRTL)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eNRTL'))
sys.path.insert(0, HERE)
import enrtl_T_skeleton as S

TOL = 1e-6
results = []
TS = [273.15, 298.15, 323.15, 348.15, 373.15]
NAMES_NACL, Z_NACL = ['Water', 'Na+', 'Cl-'], [0, 1, -1]

# Chen (1986) Table 1 and Table 3: (dG/(R theta), dH/(R theta), dCp/R), alpha = 0.2
NACL = {('Water', ('Na+', 'Cl-')): (('cg', 8.898, 1.349, 2.954), ('cg', -4.551, -0.180, -3.042), 0.2)}
NA2SO4 = {('Water', ('Na+', 'SO4-2')): (('cg', 7.934, 5.324, 34.312), ('cg', -3.863, -1.553, -18.214), 0.2)}
NACL_NA2SO4 = {(('Na+', 'Cl-'), ('Na+', 'SO4-2')): (('cg', 1.327, -9.328, 0), ('cg', -0.575, -0.940, 0), 0.2)}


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
# TODO 1: tau_ab
# ---------------------------------------------------------------------------
def test_1():
    got = S.tau_ab(4.824, -1329.544, 298.15)
    report("1a. tau_ab, water -> methanol at 298.15 K", close(got, 0.36468757), f"got {got}, expected 0.364688")
    a = np.array([[0.0, 4.824], [-2.626, 0.0]])
    b = np.array([[0.0, -1329.544], [828.387, 0.0]])
    got = S.tau_ab(a, b, 338.15)
    exp = [[0.0, 0.89218276], [-0.17623806, 0.0]]
    report("1b. tau_ab with 2x2 arrays at 338.15 K (same as Step 0 compute_tau)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")


# ---------------------------------------------------------------------------
# TODO 2: tau_clarke_glew
# ---------------------------------------------------------------------------
def test_2():
    got = [S.tau_clarke_glew(8.898, 1.349, 2.954, 298.15), S.tau_clarke_glew(-4.551, -0.180, -3.042, 298.15)]
    report("2a. Clarke-Glew at T = theta gives dG/(R theta) exactly", close(got, [8.898, -4.551]),
           f"got {fmt(got)}, expected [8.898, -4.551]")
    exp = {273.15: (9.00980107, -4.55546105), 323.15: (8.78431257, -4.52747268), 373.15: (8.5577618, -4.44366242)}
    lines, ok = [], True
    for T, (e1, e2) in exp.items():
        g1 = S.tau_clarke_glew(8.898, 1.349, 2.954, T)
        g2 = S.tau_clarke_glew(-4.551, -0.180, -3.042, T)
        ok = ok and close([g1, g2], [e1, e2])
        lines.append(f"T = {T}: H2O-NaCl got {g1:.6f} (exp {e1:.6f}), NaCl-H2O got {g2:.6f} (exp {e2:.6f})")
    g = S.tau_clarke_glew(8.898, 1.349, 2.954, 373.15)
    if abs(g - 8.82799001) < 1e-6:
        lines.append("HINT: you used dH/(R theta) as if it were dH/R. Multiply by theta first.")
    report("2b. Clarke-Glew, Chen (1986) H2O-NaCl pair at 273 / 323 / 373 K", ok, "\n        ".join(lines))
    got = [S.tau_clarke_glew(7.934, 5.324, 34.312, 373.15), S.tau_clarke_glew(-3.863, -1.553, -18.214, 373.15)]
    exp = [6.06128745, -3.1247944]
    report("2c. Clarke-Glew, H2O-Na2SO4 pair at 373.15 K (large dCp)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")
    # Gibbs-Helmholtz: d tau / d(1/T) at T = theta must equal dH/R = theta * dH/(R theta)
    h = 1e-8      # step in 1/T [1/K]
    th = 298.15
    d = (S.tau_clarke_glew(8.898, 1.349, 2.954, 1 / (1 / th + h)) -
         S.tau_clarke_glew(8.898, 1.349, 2.954, 1 / (1 / th - h))) / (2 * h)
    report("2d. Gibbs-Helmholtz: d tau / d(1/T) at theta = dH/R = 1.349 * 298.15 = 402.204 K",
           abs(d - 1.349 * th) < 1e-3, f"numerical derivative = {d:.4f} K")


# ---------------------------------------------------------------------------
# TODO 3: cg_to_ab
# ---------------------------------------------------------------------------
def test_3():
    got = S.cg_to_ab(8.898, 1.349)
    report("3a. cg_to_ab for H2O-NaCl: (a, b) = (7.549, 402.20435)", close(got, [7.549, 402.20435]),
           f"got {fmt(got)}")
    worst = 0.0
    for T in (260.0, 298.15, 350.0, 420.0):
        for dG, dH in ((8.898, 1.349), (-4.551, -0.180), (1.327, -9.328)):
            a, b = S.cg_to_ab(dG, dH)
            worst = max(worst, abs(S.tau_ab(a, b, T) - S.tau_clarke_glew(dG, dH, 0.0, T)))
    report("3b. tau_ab(cg_to_ab(...)) == Clarke-Glew with dCp = 0 at every T", worst < 1e-9,
           f"largest difference = {worst:.2e}")


# ---------------------------------------------------------------------------
# TODO 4: tau_at_T
# ---------------------------------------------------------------------------
def test_4():
    got = [S.tau_at_T(5.0, 300.0), S.tau_at_T(5.0, 400.0)]
    report("4a. constant spec (a plain number) ignores T", close(got, [5.0, 5.0]), f"got {fmt(got)}")
    got = S.tau_at_T(('ab', 4.824, -1329.544), 298.15)
    report("4b. ('ab', a, b) spec", close(got, 0.36468757), f"got {got}")
    got = S.tau_at_T(('cg', 8.898, 1.349, 2.954), 373.15)
    report("4c. ('cg', dG, dH, dCp) spec", close(got, 8.5577618), f"got {got}")
    try:
        S.tau_at_T(('xyz', 1.0), 300.0)
        report("4d. unknown spec kind raises ValueError", False, "no error was raised")
    except ValueError as e:
        report("4d. unknown spec kind raises ValueError", True, f"message: {e}")


# ---------------------------------------------------------------------------
# TODO 5: params_at_T
# ---------------------------------------------------------------------------
def test_5():
    P = S.params_at_T(['Water', 'Methanol', 'Na+', 'Cl-'], [0, 0, 1, -1], 350.0,
                      mol_mol={('Water', 'Methanol'): (('ab', 4.824, -1329.544), ('ab', -2.626, 828.387), 0.3)},
                      mol_salt=NACL)
    got = [P['tau_m_ca'][0, 2, 3], P['tau_ca_m'][0, 2, 3], P['tau_mol'][0, 1], P['tau_mol'][1, 0],
           P['alpha_m_ca'][0, 2, 3], P['alpha_mol'][0, 1]]
    exp = [8.66213545, -4.48724141, 1.02530286, -0.25918, 0.2, 0.3]
    report("5a. params_at_T at 350 K: [tau_m_ca, tau_ca_m, tau_mol[W,M], tau_mol[M,W], alpha_m_ca, alpha_mol]",
           close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    P = S.params_at_T(['Water', 'Na+', 'Cl-', 'SO4-2'], [0, 1, -1, -2], 323.15,
                      mol_salt={**NACL, **NA2SO4}, salt_salt=NACL_NA2SO4)
    got = [P['tau_cc'][1, 2, 3], P['tau_cc'][1, 3, 2]]
    exp = [2.04864629, -0.50227835]
    report("5b. params_at_T passes salt-salt specs through (Chen 1986 Table 3, NaCl-Na2SO4)", close(got, exp),
           f"got {fmt(got)}, expected {fmt(exp)}")


# ---------------------------------------------------------------------------
# TODO 6: A_phi_water
# ---------------------------------------------------------------------------
def test_6():
    got = [S.A_phi_water(T) for T in TS]
    exp = [0.37358404, 0.39038716, 0.40724424, 0.42454376, 0.44248936]
    report("6a. A_phi_water at 273 / 298 / 323 / 348 / 373 K", close(got, exp), f"got {fmt(got)}, expected {fmt(exp)}")
    iapws = [0.37637, 0.39122, 0.40990, 0.43267, 0.45967]
    dev = [100 * (g / r - 1) for g, r in zip(got, iapws)]
    lines = [f"T = {T}: yours {g:.5f}, IAPWS-based {r:.5f} ({d:+.1f}%)" for T, g, r, d in zip(TS, got, iapws, dev)]
    report("6b. comparison with A_phi from IAPWS water properties (within 5%; see how it drifts with T)",
           max(abs(d) for d in dev) < 5.0, "\n        ".join(lines))


# ---------------------------------------------------------------------------
# TODO 7: enrtl_gamma_T
# ---------------------------------------------------------------------------
REF_NACL_1M = {  # gamma [water, Na+, Cl-], gamma_pm (molality)
    273.15: ([1.00231059, 0.65353746, 0.65353746], 0.63080903),
    298.15: ([1.00171839, 0.6695089, 0.6695089], 0.64622502),
    323.15: ([1.00147414, 0.67189562, 0.67189562], 0.64852874),
    348.15: ([1.00148724, 0.66387528, 0.66387528], 0.64078733),
    373.15: ([1.00168891, 0.64834329, 0.64834329], 0.6257955),
}
REF_NACL_4M = {273.15: 0.74074199, 298.15: 0.79576502, 323.15: 0.81058687, 348.15: 0.79408765, 373.15: 0.75616704}


def test_7():
    lines, ok = [], True
    for T, (g_exp, gpm_exp) in REF_NACL_1M.items():
        g, gpm = S.enrtl_gamma_T([1.0], [[1], [1]], Z_NACL, NAMES_NACL, T, mol_salt=NACL)
        ok = ok and close(g, g_exp) and close(gpm, [gpm_exp])
        lines.append(f"T = {T}: gamma_pm got {fmt(gpm)}, expected {gpm_exp:.6f}")
    report("7a. enrtl_gamma_T, NaCl 1 mol/kg, Chen (1986) parameters, 5 temperatures", ok, "\n        ".join(lines))
    got = [S.enrtl_gamma_T([4.0], [[1], [1]], Z_NACL, NAMES_NACL, T, mol_salt=NACL)[1][0] for T in TS]
    report("7b. enrtl_gamma_T, NaCl 4 mol/kg, 5 temperatures", close(got, list(REF_NACL_4M.values())),
           f"got {fmt(got)}, expected {fmt(list(REF_NACL_4M.values()))}")
    g, gpm = S.enrtl_gamma_T([1.0, 0.5], [[1, 2], [1, 0], [0, 1]], [0, 1, -1, -2], ['Water', 'Na+', 'Cl-', 'SO4-2'],
                             323.15, mol_salt={**NACL, **NA2SO4}, salt_salt=NACL_NA2SO4)
    ok = close(g, [1.00617544, 0.57850421, 0.76679914, 0.04701631]) and close(gpm, [0.62652575, 0.23572125])
    report("7c. NaCl 1 + Na2SO4 0.5 mol/kg at 323.15 K with salt-salt parameters (Chen 1986 Table 3)", ok,
           f"gamma got {fmt(g)}, gamma_pm got {fmt(gpm)}, expected [0.626526 0.235721]")
    # Same constant parameters as Step 1 at 25 C: only the water density differs (0.997 vs 0.997045)
    P1 = S.E1.make_params(NAMES_NACL, Z_NACL, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2)})
    g1, gpm1 = S.E1.enrtl_gamma([1.0], [[1], [1]], Z_NACL, P1, 298.15)
    g2, gpm2 = S.enrtl_gamma_T([1.0], [[1], [1]], Z_NACL, NAMES_NACL, 298.15,
                               mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2)})
    diff = np.abs(np.log(g2) - np.log(g1)).max()
    report("7d. constant parameters at 298.15 K reproduce Step 1 (difference only from density 0.997 vs 0.997045)",
           1e-6 < diff < 1e-4, f"largest |ln gamma difference| = {diff:.2e} (expected about 1.2e-05)")
    worst = 0.0
    for m in (0.5, 2.0, 5.0):
        h = 1e-6
        x = S.E1.molality_to_x([m], [[1], [1]])
        lg_p = np.log(S.enrtl_gamma_T([m + h], [[1], [1]], Z_NACL, NAMES_NACL, 350.0, mol_salt=NACL)[0])
        lg_m = np.log(S.enrtl_gamma_T([m - h], [[1], [1]], Z_NACL, NAMES_NACL, 350.0, mol_salt=NACL)[0])
        worst = max(worst, abs((x * (lg_p - lg_m) / (2 * h)).sum()))
    report("7e. Gibbs-Duhem consistency at 350 K", worst < 1e-6, f"largest residual = {worst:.2e}")
    data = {0.1: 0.778, 0.5: 0.681, 1.0: 0.657, 2.0: 0.668, 4.0: 0.783, 6.0: 0.986}  # Robinson & Stokes, 25 C
    lines, worst = [], 0.0
    for m, g_exp in data.items():
        g_calc = S.enrtl_gamma_T([m], [[1], [1]], Z_NACL, NAMES_NACL, 298.15, mol_salt=NACL)[1][0]
        dev = 100 * (g_calc / g_exp - 1)
        worst = max(worst, abs(dev))
        lines.append(f"m = {m:3.1f}  calc {g_calc:.4f}  exp {g_exp:.3f}  ({dev:+.1f}%)")
    report("7f. Chen (1986) parameters vs Robinson & Stokes NaCl data at 25 C (within 5%)", worst < 5.0,
           "\n        ".join(lines))
    # Clarke & Glew (1985) J. Phys. Chem. Ref. Data 14, 489, Table 20 A (molality-scale gamma_pm of NaCl)
    ms = (0.1, 0.5, 1.0, 2.0, 4.0, 6.0)
    cg85 = {273.15: (0.77998, 0.67159, 0.63501, 0.62778, 0.71595, 0.89948),
            298.15: (0.77753, 0.68139, 0.65805, 0.67131, 0.78809, 0.98882),
            323.15: (0.77024, 0.67657, 0.65790, 0.67873, 0.80213, 0.99308),
            343.15: (0.76219, 0.66687, 0.64845, 0.66946, 0.78725, 0.95873),
            373.15: (0.74695, 0.64550, 0.62393, 0.63900, 0.73698, 0.87116)}
    lines, worst = [], 0.0
    for T, row in cg85.items():
        devs = []
        for m, g_exp in zip(ms, row):
            g_calc = S.enrtl_gamma_T([m], [[1], [1]], Z_NACL, NAMES_NACL, T, mol_salt=NACL)[1][0]
            devs.append(100 * (g_calc / g_exp - 1))
        worst = max(worst, max(abs(d) for d in devs))
        lines.append(f"{T - 273.15:5.1f} C: " + "  ".join(f"m={m:g} {d:+.1f}%" for m, d in zip(ms, devs)))
    report("7g. Chen (1986) parameters vs Clarke & Glew (1985) NaCl data, 0-100 C (within 5%)", worst < 5.0,
           "\n        ".join(lines))


if __name__ == "__main__":
    run("1. tau_ab", test_1)
    run("2. tau_clarke_glew", test_2)
    run("3. cg_to_ab", test_3)
    run("4. tau_at_T", test_4)
    run("5. params_at_T", test_5)
    run("6. A_phi_water", test_6)
    run("7. enrtl_gamma_T", test_7)
    print(f"\n{sum(results)} / {len(results)} checks passed")
