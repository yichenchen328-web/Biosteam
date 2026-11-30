"""
Step 2: temperature dependence of the eNRTL model.

Step 1 gave activity coefficients at ONE temperature with constant tau values.
Here every tau becomes a function of T, and the long-range (PDH) term uses
water properties at T. Your Step 1 functions are reused, not rewritten:
this file imports them from ../step1_enrtl/enrtl_skeleton.py.

Two temperature forms for tau (Layer 10 of the doc "eNRTL 模型逐层拆解"):
    1. tau = a + b/T                                 (Chen & Song 2004, water-methanol)
    2. Clarke-Glew, Chen (1986) Eq. 13, theta = 298.15 K:
           tau = dG/(R theta) - (dH/R) * (1/theta - 1/T)
                 - (dCp/R) * (theta/T - 1 + ln(T/theta))
       Chen (1986) Table 1 lists the three numbers as
           dG/(R theta)   dH/(R theta)   dCp/R
       Careful: the TABLE gives dH/(R theta), while the EQUATION needs dH/R.

A "tau spec" says how to get one tau at temperature T. It is either
    - a plain number              -> constant tau (as in Step 1)
    - ('ab', a, b)                -> tau = a + b/T
    - ('cg', dG_Rth, dH_Rth, dCp_R) -> Clarke-Glew with the Table 1 numbers

Work through the TODOs in order. After each one, run:
    python check_enrtl_T.py
Replace each `raise NotImplementedError(...)` with your own code.
"""
import os
import sys
import numpy as np

# Reuse the Step 1 functions (local layout: ../step1_enrtl, repo layout: same folder)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step1_enrtl'))
sys.path.insert(0, HERE)
import enrtl_skeleton as E1

THETA = 298.15  # reference temperature of the Clarke-Glew form [K]


# ---------------------------------------------------------------------------
# TODO 1 (Layer 10): tau = a + b/T
# ---------------------------------------------------------------------------
def tau_ab(a, b, T):
    """
    tau = a + b / T,  T in K.
    a and b may be plain numbers OR numpy arrays (then tau is an array of the
    same shape). numpy does the element-wise work for you.

    Check: water -> methanol, a = 4.824, b = -1329.544, T = 298.15 K gives 0.364688.
    """
    tau = a + b / T
    return tau


# ---------------------------------------------------------------------------
# TODO 2 (Layer 10): Clarke-Glew, Chen (1986) Eq. 13
# ---------------------------------------------------------------------------
def tau_clarke_glew(dG_Rth, dH_Rth, dCp_R, T, theta=THETA):
    """
    Chen (1986) Eq. 13:
        tau = dG/(R theta) - (dH/R) * (1/theta - 1/T) - (dCp/R) * (theta/T - 1 + ln(T/theta))

    Inputs are the three numbers EXACTLY as printed in Chen (1986) Table 1:
        dG_Rth = dG/(R theta)   [-]
        dH_Rth = dH/(R theta)   [-]     <- not dH/R! Convert it first.
        dCp_R  = dCp/R          [-]
    T in K, theta = 298.15 K.

    Hints:
      - At T = theta the last two terms vanish, so tau = dG_Rth exactly.
      - dH/R has the unit K. How do you get it from dH/(R theta)?
      - np.log is the natural logarithm.

    Example: H2O-NaCl (8.898, 1.349, 2.954) at 373.15 K gives 8.557762.
    """
    dH_R = dH_Rth * theta  # convert dH/(R theta) to dH/R
    tau = dG_Rth - dH_R * (1/theta - 1/T) - dCp_R * (theta/T - 1 + np.log(T/theta))
    return tau

# ---------------------------------------------------------------------------
# TODO 3 (Layer 10): the two forms are the same when dCp = 0
# ---------------------------------------------------------------------------
def cg_to_ab(dG_Rth, dH_Rth, theta=THETA):
    """
    With dCp = 0, Eq. 13 is exactly of the form tau = a + b/T.
    Expand Eq. 13 by hand (dCp = 0) and collect:
        the part without T  -> a
        the part with 1/T   -> b   (unit K)
    Return (a, b).

    Check: tau_ab(a, b, T) must equal tau_clarke_glew(dG_Rth, dH_Rth, 0, T) at EVERY T.
    """
    dH_R = dH_Rth * theta 
    a = dG_Rth - dH_R / theta
    b = dH_R
    return a, b
    


# ---------------------------------------------------------------------------
# TODO 4: one tau spec -> one number at temperature T
# ---------------------------------------------------------------------------
def tau_at_T(spec, T):
    """
    spec is one of (see the top of this file):
        5.0                          -> return 5.0 (constant, T is ignored)
        ('ab', a, b)                 -> use tau_ab
        ('cg', dG_Rth, dH_Rth, dCp_R) -> use tau_clarke_glew
    Any other first entry (e.g. ('xyz', 1.0)) -> raise ValueError with a clear message.

    Hints:
      - isinstance(spec, tuple) tells you whether spec is a tuple.
      - spec[0] is the kind ('ab' or 'cg'); spec[1:] are the numbers.
    """
    if not isinstance(spec, tuple):
        return float(spec)                      # constant tau: T is ignored

    kind = spec[0]
    if kind == 'ab':
        return tau_ab(spec[1], spec[2], T)
    if kind == 'cg':
        return tau_clarke_glew(spec[1], spec[2], spec[3], T)
    raise ValueError(f"Unknown tau spec kind: {kind!r}")


# ---------------------------------------------------------------------------
# TODO 5: parameter dicts with tau specs -> Step 1 parameter arrays at T
# ---------------------------------------------------------------------------
def params_at_T(names, z, T, mol_mol=None, mol_salt=None, salt_salt=None, alpha_default=0.2):
    """
    Same input format as Step 1 make_params, except that every tau may be a
    tau SPEC instead of a number. alpha is NOT temperature dependent.

        mol_mol   : {(m1, m2): (spec_12, spec_21, alpha)}
        mol_salt  : {(m, (c, a)): (spec_m_ca, spec_ca_m, alpha)}
        salt_salt : {((c1, a1), (c2, a2)): (spec_12, spec_21, alpha)}

    Steps:
      1. For each of the three dicts, build a NEW dict with the same keys, where
         every (spec_1, spec_2, alpha) becomes (number_1, number_2, alpha)
         using tau_at_T. A missing dict (None) stays None.
      2. Call Step 1 make_params (E1.make_params) with the new dicts and return
         what it returns.

    Hint: "for key, (s1, s2, al) in some_dict.items():" unpacks one entry.
    """
    def convert(d):
        if d is None:
            return None                         # "not given" must stay None for make_params
        return {key: (tau_at_T(s1, T), tau_at_T(s2, T), al) for key, (s1, s2, al) in d.items()}

    return E1.make_params(names, z, mol_mol=convert(mol_mol), mol_salt=convert(mol_salt),
                          salt_salt=convert(salt_salt), alpha_default=alpha_default)
    


# ---------------------------------------------------------------------------
# GIVEN: density of liquid water at 1 atm
# ---------------------------------------------------------------------------
def water_density(T):
    """
    Density of liquid water [g/cm3], Kell (1975) J. Chem. Eng. Data 20, 97.
    Valid 0-150 C (above 100 C at its saturation pressure). T in K.
    0.999840 at 273.15 K, 0.997045 at 298.15 K, 0.958364 at 373.15 K.
    (Step 1 used the constant 0.997.)
    """
    t = T - 273.15
    num = (999.83952 + 16.945176 * t - 7.9870401e-3 * t**2 - 46.170461e-6 * t**3
           + 105.56302e-9 * t**4 - 280.54253e-12 * t**5)
    return num / (1 + 16.879850e-3 * t) / 1000


# ---------------------------------------------------------------------------
# TODO 6 (Layer 8): Debye-Huckel parameter of water at T
# ---------------------------------------------------------------------------
def A_phi_water(T):
    """
    A_phi of pure water at T, with BOTH water properties evaluated at T:
        dielectric constant: Step 1 water_dielectric(T)
        density:             water_density(T) above
    and Step 1 A_phi(T, eps, d). One line.

    Check: 0.390387 at 298.15 K, 0.442489 at 373.15 K.
    """
    eps = E1.water_dielectric(T)
    d = water_density(T)
    aphi = E1.A_phi(T, eps, d)
    return aphi


# ---------------------------------------------------------------------------
# TODO 7 (Layer 10): activity coefficients at any temperature
# ---------------------------------------------------------------------------
def enrtl_gamma_T(m_salts, nu, z, names, T, mol_mol=None, mol_salt=None, salt_salt=None):
    """
    Like Step 1 enrtl_gamma, but:
      - the parameters come from params_at_T(names, z, T, ...)  (tau specs allowed)
      - the PDH term uses A_phi_water(T)  (Step 1 used water at a fixed density)

    Steps (same as Step 1 TODO 8; call the Step 1 functions through E1.):
        1. P = params_at_T(...)
        2. x = E1.molality_to_x(m_salts, nu);  X = E1.charge_weighted_X(x, z)
        3. M = E1.mixing_rules(X, z, P)
        4. ln gamma* = E1.lngamma_local(X, z, M) - E1.lngamma_local_inf(z, M, 0)
                       + E1.lngamma_pdh(x, z, A_phi_water(T))
        5. ln g_pm[s] = sum_i nu[i, s] * ln gamma*_ion_i / sum_i nu[i, s]
           ln g_pm_m[s] = ln g_pm[s] + ln(x_water)

    Returns
    -------
    gamma      : 1D numpy array, shape (n,), [water, ions...]
    gamma_pm_m : 1D numpy array, shape (n_salts,), molality scale
    """
    gamma = np.zeros(len(z))
    gamma_pm_m = np.zeros(len(m_salts))
    nu = np.asarray(nu, dtype=float)
    m_salts = np.asarray(m_salts, dtype=float)
    x = E1.molality_to_x(m_salts, nu)
    X = E1.charge_weighted_X(x, z)
    P = params_at_T(names, z, T, mol_mol, mol_salt, salt_salt)
    M = E1.mixing_rules(X, z, P)
    ln_gamma_star = E1.lngamma_local(X, z, M) - E1.lngamma_local_inf(z, M, 0) + E1.lngamma_pdh(x, z, A_phi_water(T))
    for s in range(len(m_salts)):
        ln_gamma_pm = np.sum(nu[:, s] * ln_gamma_star[1:]) / np.sum(nu[:, s])
        ln_gamma_pm_m = ln_gamma_pm + np.log(x[0])  # x[0] is water
        gamma_pm_m[s] = np.exp(ln_gamma_pm_m)
    gamma = np.exp(ln_gamma_star)
    return gamma, gamma_pm_m
    


# Chen (1986) Table 1, alpha = 0.2: (dG/(R theta), dH/(R theta), dCp/R)
CHEN1986_NACL = {('Water', ('Na+', 'Cl-')): (('cg', 8.898, 1.349, 2.954), ('cg', -4.551, -0.180, -3.042), 0.2)}


if __name__ == "__main__":
    names, z = ['Water', 'Na+', 'Cl-'], [0, 1, -1]
    print("NaCl, Chen (1986) Table 1 parameters, molality-scale gamma_pm")
    print("  T [K]    m = 1      m = 4")
    for T in [273.15, 298.15, 323.15, 348.15, 373.15]:
        g1 = enrtl_gamma_T([1.0], [[1], [1]], z, names, T, mol_salt=CHEN1986_NACL)[1][0]
        g4 = enrtl_gamma_T([4.0], [[1], [1]], z, names, T, mol_salt=CHEN1986_NACL)[1][0]
        print(f"  {T:6.2f}   {g1:.4f}     {g4:.4f}")
