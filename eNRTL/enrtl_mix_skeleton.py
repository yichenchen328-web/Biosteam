"""
Step 3: mixed solvents (e.g. water + methanol) and the Born correction.

Model: Chen & Song (2004), AIChE J. 50, 1928, methanol treated as ONE molecule
(no segments; Layer 9 of the doc "eNRTL 模型逐层拆解").

What changes compared with Steps 1-2 (pure water):
  1. Composition: salts dissolve in a MIXED solvent. Molality is now
     mol salt per kg of mixed solvent (Eq. 73).
  2. Long-range PDH term (Eq. 59) uses properties of the mixed solvent
     (Eqs. 61-65): molar mass M_s, density d_s, dielectric constant eps_s.
     They are mole- or mass-fraction averages over the SALT-FREE solvent.
  3. Reference state of ions is still "infinite dilution in pure WATER".
     The PDH term, however, is referenced to the mixed solvent. The Born term
     (Eq. 67) moves the ion from the mixed solvent to water:
         d ln gamma_i^Born = Q_e^2 / (2 k T) * (1/eps_s - 1/eps_w) * z_i^2 / r_i * 1e-2
     (cgs units; r_i in METRES, the 1e-2 converts 1/m to 1/cm).
  4. Molality-scale mean ionic coefficient: gamma_pm_m = gamma_pm * x_S (Eq. 71),
     with x_S = mole fraction of ALL solvent molecules together.

Everything else (local composition, mixing rules, tau(T)) is reused from
Step 1 (E1) and Step 2 (E2).

Work through the TODOs in order. After each one, run:
    python check_enrtl_mix.py
Replace each `raise NotImplementedError(...)` with your own code.
"""
import os
import sys
import numpy as np

# Reuse Steps 1 and 2 (local layout: ../step1_enrtl, ../step2_temperature; repo layout: same folder)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'step1_enrtl'))
sys.path.insert(0, os.path.join(HERE, '..', 'step2_temperature'))
sys.path.insert(0, HERE)
import enrtl_skeleton as E1
import enrtl_T_skeleton as E2


# ---------------------------------------------------------------------------
# GIVEN: pure-solvent data
# ---------------------------------------------------------------------------
# M [g/mol]; dielectric constant eps = A + B * (1/T - 1/C), Chen & Song (2004) Table 1
SOLVENTS = {
    'Water':    dict(M=18.0153, eps=(78.52, 31989.4, 298.15)),
    'Methanol': dict(M=32.042, eps=(32.6146, 12805.8, 298.15)),
    'Ethanol':  dict(M=46.069, eps=(24.1113, 12601.6, 298.15)),
}

# Born radii [m], Chen & Song (2004) Table 1 (Rashin & Honig 1985). Table 1 prints them in 1e-10 m.
BORN_RADIUS = {'K+': 2.172e-10, 'Na+': 1.680e-10, 'Li+': 1.316e-10, 'H+': 1.316e-10, 'Cl-': 1.937e-10}


def solvent_density(name, T):
    """
    GIVEN. Density of a pure solvent [g/cm3] at T [K].
    Water: Kell (1975) from Step 2. Methanol and ethanol: linear fits to handbook
    data, good to about 0.5 % between 0 and 60 C (the density only enters A_phi
    as d**0.5, so this is accurate enough here).
    """
    if name == 'Water':
        return E2.water_density(T)
    if name == 'Methanol':
        return 0.7866 - 9.3e-4 * (T - 298.15)
    if name == 'Ethanol':
        return 0.7851 - 8.6e-4 * (T - 298.15)
    raise KeyError(f"no density data for solvent {name!r}")


# ---------------------------------------------------------------------------
# TODO 1 (Layer 8): dielectric constant of any solvent in SOLVENTS
# ---------------------------------------------------------------------------
def dielectric(name, T):
    """
    eps = A + B * (1/T - 1/C), with (A, B, C) = SOLVENTS[name]['eps'].
    Step 1 water_dielectric(T) is the special case name = 'Water'.

    Check: Methanol at 298.15 K gives 32.6146; at 323.15 K gives 29.291773.
    """
    (A, B, C) = SOLVENTS[name]['eps']
    return A + B * (1/T - 1/C)


# ---------------------------------------------------------------------------
# TODO 2 (Layer 9): salt-free mole and mass fractions of the solvents
# ---------------------------------------------------------------------------
def salt_free_fractions(x, z, names):
    """
    Eqs. 64-65. Only MOLECULES (z == 0) count; ions get 0.
        x'_S = x_S / sum_S' x_S'                       (salt-free mole fraction)
        w'_S = M_S x_S / sum_S' M_S' x_S'              (salt-free mass fraction)
    M_S = SOLVENTS[names[S]]['M'].

    Example: names [Water, Methanol, K+, Cl-], x = [0.6, 0.3, 0.05, 0.05]
        x' = [2/3, 1/3, 0, 0]
        w' = [0.6*18.0153, 0.3*32.042, 0, 0] / (0.6*18.0153 + 0.3*32.042)
           = [0.529297, 0.470703, 0, 0]

    Returns
    -------
    x_prime, w_prime : 1D numpy arrays, shape (n,)
    """
    x_prime = np.zeros(len(x))
    w_prime = np.zeros(len(x))
    mol = E1.species_types(z)[0]                     # iterate POSITIONS, not the charge values
    for i in mol:
        x_prime[i] = x[i]
        w_prime[i] = x[i] * SOLVENTS[names[i]]['M']  # ions stay 0
    x_prime /= np.sum(x_prime)
    w_prime /= np.sum(w_prime)
    return x_prime, w_prime


# ---------------------------------------------------------------------------
# TODO 3 (Layer 9): properties of the mixed solvent
# ---------------------------------------------------------------------------
def solvent_properties(x, z, names, T):
    """
    Eqs. 61-63, sums over the solvent molecules S only:
        M_s     = sum_S x'_S * M_S                     [g/mol]
        1 / d_s = sum_S x'_S / d_S                     [g/cm3]   (d_S = solvent_density)
        eps_s   = sum_S w'_S * eps_S                   [-]       (eps_S = dielectric, MASS fractions!)

    Check: pure water (any salt) gives (18.0153, water_density(T), water_dielectric(T)).

    Returns
    -------
    M_s, d_s, eps_s : floats
    """
    x_prime, w_prime = salt_free_fractions(x, z, names)
    M_s = 0.0
    d_s_inv = 0.0
    eps_s = 0.0
    for i in E1.species_types(z)[0]:                 # solvent molecules only
        M_S = SOLVENTS[names[i]]['M']
        d_S = solvent_density(names[i], T)
        eps_S = dielectric(names[i], T)
        M_s += x_prime[i] * M_S                      # molar average
        d_s_inv += x_prime[i] / d_S                  # 1/d adds up, d itself does not
        eps_s += w_prime[i] * eps_S                  # mass fractions here
    return M_s, 1.0 / d_s_inv, eps_s


# ---------------------------------------------------------------------------
# TODO 4 (Layer 9): Born correction, Eq. 67
# ---------------------------------------------------------------------------
def lngamma_born(z, names, T, eps_s):
    """
    For every ION i (z != 0):
        d ln gamma_i = Q_E**2 / (2 * K_B * T) * (1/eps_s - 1/eps_w) * z_i**2 / r_i * 1e-2
    eps_w = dielectric('Water', T); r_i = BORN_RADIUS[names[i]] in metres;
    Q_E and K_B are the Step 1 constants (E1.Q_E, E1.K_B, cgs units).
    Molecules: 0.

    Checks: pure water (eps_s = eps_w) gives 0 for every species.
            K+ and Cl- in pure methanol at 298.15 K: mean of the two = 2.453
            (Chen & Song 2004, Fig. 3, Born term at weight fraction 1.0).

    Returns
    -------
    1D numpy array, shape (n,)
    """
    ln_born = np.zeros(len(z))
    z = np.asarray(z, dtype=float)
    eps_w = dielectric('Water', T)                   
    prefactor = E1.Q_E**2 / (2 * E1.K_B * T) * (1 / eps_s - 1 / eps_w) * 1e-2
    for i in np.where(z != 0)[0]:                    
        ln_born[i] = prefactor * z[i]**2 / BORN_RADIUS[names[i]]
    return ln_born


# ---------------------------------------------------------------------------
# TODO 5 (Layer 0): salts in a mixed solvent -> true mole fractions
# ---------------------------------------------------------------------------
def solvent_salt_x(w_solvents, solvent_names, m_salts, nu):
    """
    Generalises Step 1 molality_to_x to a mixed solvent.

    w_solvents    : salt-free MASS fractions of the solvents, sums to 1, e.g. [0.5, 0.5]
    solvent_names : e.g. ['Water', 'Methanol']
    m_salts       : molality of each salt [mol / kg of MIXED solvent]
    nu            : dissociation matrix (rows = ions, columns = salts), as in Step 1

    Basis 1 kg (1000 g) of mixed solvent:
        moles of solvent S = 1000 * w_S / M_S
        moles of ion i     = sum_s nu[i, s] * m_salts[s]
    Return x in the order [solvents..., ions...], summing to 1.

    Check: w_solvents = [1.0], ['Water'] must give exactly Step 1 molality_to_x.
    """
    w_solvents = np.asarray(w_solvents, dtype=float)
    m_salts = np.asarray(m_salts, dtype=float)
    nu = np.asarray(nu, dtype=float)
    moles_solvents = 1000.0 * w_solvents / np.array([SOLVENTS[s]['M'] for s in solvent_names])
    moles_ions = (nu * m_salts).sum(axis=1)          # nu[i, s] * m_s, summed over salts
    moles = np.concatenate([moles_solvents, moles_ions])
    return moles / moles.sum()


# ---------------------------------------------------------------------------
# TODO 6 (Layer 10): activity coefficients in a mixed solvent
# ---------------------------------------------------------------------------
def enrtl_gamma_mix(x, z, names, T, mol_mol=None, mol_salt=None, salt_salt=None):
    """
    Unsymmetric activity coefficients gamma* of every species, for TRUE mole
    fractions x (this is the form BioSTEAM will call later). names must contain
    'Water' (the ion reference state).

    Steps:
        1. P = E2.params_at_T(names, z, T, mol_mol, mol_salt, salt_salt)
        2. X = E1.charge_weighted_X(x, z);  M = E1.mixing_rules(X, z, P)
        3. w = names.index('Water');  M_s, d_s, eps_s = solvent_properties(x, z, names, T)
        4. ln gamma* = E1.lngamma_local(X, z, M) - E1.lngamma_local_inf(z, M, w)
                       + E1.lngamma_pdh(x, z, E1.A_phi(T, eps_s, d_s), M_s)
                       + lngamma_born(z, names, T, eps_s)
    Return gamma* = exp(ln gamma*), shape (n,).

    Checks: with water as the only solvent it must equal Step 2 enrtl_gamma_T;
            adding a solvent with x = 0 must change nothing.
    """
    P = E2.params_at_T(names, z, T, mol_mol, mol_salt, salt_salt)
    X = E1.charge_weighted_X(x, z)
    M = E1.mixing_rules(X, z, P)
    w = names.index('Water')                         # ion reference = infinite dilution in WATER
    M_s, d_s, eps_s = solvent_properties(x, z, names, T)
    ln_gamma = (E1.lngamma_local(X, z, M)
                - E1.lngamma_local_inf(z, M, w)
                + E1.lngamma_pdh(x, z, E1.A_phi(T, eps_s, d_s), M_s)
                + lngamma_born(z, names, T, eps_s))
    return np.exp(ln_gamma)


# ---------------------------------------------------------------------------
# TODO 7 (Layer 10): mean ionic activity coefficients, molality scale
# ---------------------------------------------------------------------------
def gamma_pm_molal(gamma, x, z, nu):
    """
    Eqs. 69 and 71 for every salt s:
        ln g_pm[s]   = sum_i nu[i, s] * ln gamma_ion_i / sum_i nu[i, s]
        g_pm_m[s]    = g_pm[s] * x_S,     x_S = sum of x over ALL molecules (z == 0)
    The rows of nu belong to the ions in the order they appear in x (skip the molecules).

    Check: with water as the only solvent this is exactly what Step 1 TODO 8 did.

    Returns
    -------
    1D numpy array, shape (n_salts,)
    """
    z = np.asarray(z, dtype=float)
    x = np.asarray(x, dtype=float)
    nu = np.asarray(nu, dtype=float)
    ions = np.where(z != 0)[0]                       # rows of nu follow the ion order in x
    ln_gamma_ions = np.log(np.asarray(gamma, dtype=float)[ions])
    ln_gpm = (nu * ln_gamma_ions[:, None]).sum(axis=0) / nu.sum(axis=0)
    x_S = x[z == 0].sum()                            # ALL solvent molecules, not just water
    return np.exp(ln_gpm + np.log(x_S))


# ---------------------------------------------------------------------------
# GIVEN: everything in one call
# ---------------------------------------------------------------------------
def enrtl_gamma_pm_mix(w_solvents, solvent_names, ion_names, z_ions, m_salts, nu, T,
                       mol_mol=None, mol_salt=None, salt_salt=None):
    """Molality-scale mean ionic activity coefficient of every salt in a mixed solvent."""
    names = list(solvent_names) + list(ion_names)
    z = [0] * len(solvent_names) + list(z_ions)
    x = solvent_salt_x(w_solvents, solvent_names, m_salts, nu)
    gamma = enrtl_gamma_mix(x, z, names, T, mol_mol, mol_salt, salt_salt)
    return gamma_pm_molal(gamma, x, z, nu)


# Chen & Song (2004) parameters, methanol as ONE molecule, alpha = 0.3 (solvents), 0.2 (salts)
WATER_METHANOL = {('Water', 'Methanol'): (('ab', 4.824, -1329.544), ('ab', -2.626, 828.387), 0.3)}  # Table 1
KCL = {('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2),                                              # Table 2
       ('Methanol', ('K+', 'Cl-')): (7.675, -2.531, 0.2)}                                          # Table 3
NACL = {('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2),
        ('Methanol', ('Na+', 'Cl-')): (8.500, -3.546, 0.2)}


if __name__ == "__main__":
    print("KCl in water-methanol at 298.15 K, molality-scale gamma_pm")
    print("  w_methanol   m = 0.1    m = 0.5    m = 1.0")
    for wm in [0.0, 0.2, 0.4, 0.6, 0.8]:
        row = [enrtl_gamma_pm_mix([1 - wm, wm], ['Water', 'Methanol'], ['K+', 'Cl-'], [1, -1], [m], [[1], [1]],
                                  298.15, mol_mol=WATER_METHANOL, mol_salt=KCL)[0] for m in (0.1, 0.5, 1.0)]
        print(f"  {wm:.1f}          " + "   ".join(f"{g:.4f}" for g in row))
