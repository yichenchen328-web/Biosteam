"""
Self-check for Step 0 (NRTL warm-up).

Run it next to nrtl_skeleton.py (local step0 folder), or from the repo's
test/ folder (it then finds ../eNRTL/nrtl_skeleton.py):
    python check_nrtl.py

Each test prints PASS / FAIL / SKIP. Fix the first FAIL before moving on.
The expected values were computed with the Chen & Song (2004) Table 1
parameters and cross-checked against the independent NRTL implementation in
Caleb Bell's `thermo` library (agreement to 1e-15).
"""
import os
import sys
import numpy as np

# Find nrtl_skeleton.py both locally (same folder) and in the GitHub repo (../eNRTL)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eNRTL'))
sys.path.insert(0, HERE)

from nrtl_skeleton import compute_tau, compute_G, nrtl_gamma

# ---------------------------------------------------------------------------
# Parameters: Water (0) - Methanol (1), Chen & Song (2004) Table 1
# ---------------------------------------------------------------------------
a = np.array([[0.0, 4.824], [-2.626, 0.0]])
b = np.array([[0.0, -1329.544], [828.387, 0.0]])
alpha = np.array([[0.0, 0.3], [0.3, 0.0]])

TOL = 1e-4
results = []


def report(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    results.append(ok)
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))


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
# Test 1: tau matrix
# ---------------------------------------------------------------------------
def test_tau():
    tau = compute_tau(298.15, a, b)
    expected = np.array([[0.0, 0.36469], [0.15242, 0.0]])
    ok = np.allclose(tau, expected, atol=TOL)
    report("1. tau at 298.15 K", ok, f"got {np.round(tau, 5).tolist()}, expected {expected.tolist()}")


# ---------------------------------------------------------------------------
# Test 2: G matrix
# ---------------------------------------------------------------------------
def test_G():
    tau = compute_tau(298.15, a, b)
    G = compute_G(tau, alpha)
    expected = np.array([[1.0, 0.89637], [0.95530, 1.0]])
    ok = np.allclose(G, expected, atol=TOL)
    report("2. G at 298.15 K (diagonal must be 1)", ok, f"got {np.round(G, 5).tolist()}")


# ---------------------------------------------------------------------------
# Test 3: pure-component limit (gamma_i = 1 when x_i = 1)
# ---------------------------------------------------------------------------
def test_pure():
    g_w = nrtl_gamma([1.0, 0.0], 298.15, a, b, alpha)[0]
    g_m = nrtl_gamma([0.0, 1.0], 298.15, a, b, alpha)[1]
    ok = abs(g_w - 1) < TOL and abs(g_m - 1) < TOL
    report("3. pure-component limit gamma_i -> 1", ok, f"gamma_water(pure)={g_w:.5f}, gamma_methanol(pure)={g_m:.5f}")


# ---------------------------------------------------------------------------
# Test 4: infinite dilution against the closed-form binary result
#   ln gamma_1(inf) = tau_21 + tau_12 * G_12   (component 1 infinitely dilute in 2)
# ---------------------------------------------------------------------------
def test_infinite_dilution():
    T = 298.15
    tau = a + b / T
    G = np.exp(-alpha * tau)
    lng_w_inf = tau[1, 0] + tau[0, 1] * G[0, 1]   # water in methanol
    lng_m_inf = tau[0, 1] + tau[1, 0] * G[1, 0]   # methanol in water
    g_w = nrtl_gamma([0.0, 1.0], T, a, b, alpha)[0]
    g_m = nrtl_gamma([1.0, 0.0], T, a, b, alpha)[1]
    ok = abs(np.log(g_w) - lng_w_inf) < TOL and abs(np.log(g_m) - lng_m_inf) < TOL
    report("4. infinite dilution (closed form)", ok,
           f"gamma_water_inf={g_w:.5f} vs {np.exp(lng_w_inf):.5f}, gamma_methanol_inf={g_m:.5f} vs {np.exp(lng_m_inf):.5f}")


# ---------------------------------------------------------------------------
# Test 5: reference table at two temperatures
# ---------------------------------------------------------------------------
REFERENCE = {
    298.15: {1.0: (1.00000, 1.66579), 0.8: (1.02144, 1.37417), 0.5: (1.13574, 1.12701),
             0.2: (1.36877, 1.01866), 0.0: (1.61497, 1.00000)},
    338.15: {1.0: (1.00000, 2.02663), 0.8: (1.03431, 1.47771), 0.5: (1.18848, 1.13158),
             0.2: (1.44178, 1.01631), 0.0: (1.65937, 1.00000)},
}


def test_reference():
    worst = 0.0
    for T, table in REFERENCE.items():
        for x_water, expected in table.items():
            gamma = nrtl_gamma([x_water, 1 - x_water], T, a, b, alpha)
            worst = max(worst, np.abs(gamma - np.array(expected)).max())
    report("5. reference values at 298.15 K and 338.15 K", worst < TOL, f"largest error = {worst:.2e}")


# ---------------------------------------------------------------------------
# Test 6: Gibbs-Duhem consistency (independent of any reference numbers)
#   x_1 d(ln gamma_1)/dx_1 + x_2 d(ln gamma_2)/dx_1 = 0 at constant T
# ---------------------------------------------------------------------------
def test_gibbs_duhem():
    T, h = 320.0, 1e-6
    worst = 0.0
    for x1 in (0.2, 0.5, 0.8):
        lg_p = np.log(nrtl_gamma([x1 + h, 1 - x1 - h], T, a, b, alpha))
        lg_m = np.log(nrtl_gamma([x1 - h, 1 - x1 + h], T, a, b, alpha))
        d = (lg_p - lg_m) / (2 * h)
        worst = max(worst, abs(x1 * d[0] + (1 - x1) * d[1]))
    report("6. Gibbs-Duhem consistency", worst < 1e-6, f"largest residual = {worst:.2e}")


# ---------------------------------------------------------------------------
# Test 7 (optional, needs thermosteam): 1-atm bubble point
# Uses thermosteam vapour pressures. Expected values come from the same
# parameters; they are close to textbook 1-atm methanol-water data
# (roughly y = 0.27 / 0.42 / 0.67 at x = 0.05 / 0.10 / 0.30).
# If you swap the index convention (a_ij <-> a_ji), y at x = 0.05 drops to ~0.23.
# ---------------------------------------------------------------------------
def test_bubble_point():
    try:
        import thermosteam as tmo
        from scipy.optimize import brentq
    except ImportError:
        print("[SKIP] 7. bubble point at 1 atm (thermosteam not installed)")
        return
    water, methanol = tmo.Chemical('Water'), tmo.Chemical('Methanol')
    expected = {0.05: (92.70, 0.270), 0.10: (88.05, 0.415), 0.30: (78.39, 0.669)}
    worst_T = worst_y = 0.0
    for x_m, (T_exp, y_exp) in expected.items():
        x = np.array([1 - x_m, x_m])

        def residual(T):
            Psat = np.array([water.Psat(T), methanol.Psat(T)])
            return (x * nrtl_gamma(x, T, a, b, alpha) * Psat).sum() - 101325.0

        T = brentq(residual, 330.0, 380.0)
        Psat = np.array([water.Psat(T), methanol.Psat(T)])
        y_m = (x * nrtl_gamma(x, T, a, b, alpha) * Psat)[1] / 101325.0
        worst_T = max(worst_T, abs(T - 273.15 - T_exp))
        worst_y = max(worst_y, abs(y_m - y_exp))
    report("7. bubble point at 1 atm", worst_T < 0.3 and worst_y < 0.005,
           f"largest error: T {worst_T:.2f} C, y {worst_y:.3f}")


if __name__ == "__main__":
    run("1. tau", test_tau)
    run("2. G", test_G)
    run("3. pure-component limit", test_pure)
    run("4. infinite dilution", test_infinite_dilution)
    run("5. reference values", test_reference)
    run("6. Gibbs-Duhem", test_gibbs_duhem)
    run("7. bubble point", test_bubble_point)
    print(f"\n{sum(results)} / {len(results)} checks passed")
