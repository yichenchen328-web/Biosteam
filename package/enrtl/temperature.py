"""
Temperature dependence of tau (Chen 1986, Fluid Phase Equilib. 27, 457, Eq. 13) and
liquid water density (Kell 1975).

A "tau spec" is one of
    5.0                              constant tau
    ('ab', a, b)                     tau = a + b/T
    ('cg', dG_Rth, dH_Rth, dCp_R)    Clarke-Glew form with the numbers of Chen (1986) Table 1

Copied unchanged from code/step2_temperature/enrtl_T_skeleton.py.
"""
import numpy as np

from .core import make_params


THETA = 298.15


def tau_ab(a, b, T):
    """
    tau = a + b / T,  T in K.
    a and b may be plain numbers OR numpy arrays (then tau is an array of the
    same shape). numpy does the element-wise work for you.

    Check: water -> methanol, a = 4.824, b = -1329.544, T = 298.15 K gives 0.364688.
    """
    tau = a + b / T
    return tau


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
      2. Call Step 1 make_params (make_params) with the new dicts and return
         what it returns.

    Hint: "for key, (s1, s2, al) in some_dict.items():" unpacks one entry.
    """
    def convert(d):
        if d is None:
            return None                         # "not given" must stay None for make_params
        return {key: (tau_at_T(s1, T), tau_at_T(s2, T), al) for key, (s1, s2, al) in d.items()}

    return make_params(names, z, mol_mol=convert(mol_mol), mol_salt=convert(mol_salt),
                          salt_salt=convert(salt_salt), alpha_default=alpha_default)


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
