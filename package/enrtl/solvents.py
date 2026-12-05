"""
Pure-solvent data, mixed-solvent properties and the Born term (Chen & Song 2004, Eqs. 61-68),
and composition helpers.

Copied from code/step3_mixed_solvent/enrtl_mix_skeleton.py; two functions got an option:
solvent_properties(volume_rule=...) and gamma_pm_molal(molality_rule=...). The defaults
reproduce the step 3 code exactly.
"""
import numpy as np

from .core import species_types, Q_E, K_B
from .temperature import water_density


SOLVENTS = {
    'Water':    dict(M=18.0153, eps=(78.52, 31989.4, 298.15)),
    'Methanol': dict(M=32.042, eps=(32.6146, 12805.8, 298.15)),
    'Ethanol':  dict(M=46.069, eps=(24.1113, 12601.6, 298.15)),
}


BORN_RADIUS = {'K+': 2.172e-10, 'Na+': 1.680e-10, 'Li+': 1.316e-10, 'H+': 1.316e-10, 'Cl-': 1.937e-10}


def solvent_density(name, T):
    """
    GIVEN. Density of a pure solvent [g/cm3] at T [K].
    Water: Kell (1975) from Step 2. Methanol and ethanol: linear fits to handbook
    data, good to about 0.5 % between 0 and 60 C (the density only enters A_phi
    as d**0.5, so this is accurate enough here).
    """
    if name == 'Water':
        return water_density(T)
    if name == 'Methanol':
        return 0.7866 - 9.3e-4 * (T - 298.15)
    if name == 'Ethanol':
        return 0.7851 - 8.6e-4 * (T - 298.15)
    raise KeyError(f"no density data for solvent {name!r}")


def dielectric(name, T):
    """
    eps = A + B * (1/T - 1/C), with (A, B, C) = SOLVENTS[name]['eps'].
    Step 1 water_dielectric(T) is the special case name = 'Water'.

    Check: Methanol at 298.15 K gives 32.6146; at 323.15 K gives 29.291773.
    """
    (A, B, C) = SOLVENTS[name]['eps']
    return A + B * (1/T - 1/C)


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
    mol = species_types(z)[0]                     # iterate POSITIONS, not the charge values
    for i in mol:
        x_prime[i] = x[i]
        w_prime[i] = x[i] * SOLVENTS[names[i]]['M']  # ions stay 0
    x_prime /= np.sum(x_prime)
    w_prime /= np.sum(w_prime)
    return x_prime, w_prime


def solvent_properties(x, z, names, T, volume_rule='chen_song_2004'):
    """
    Eqs. 61-63, sums over the solvent molecules S only:
        M_s     = sum_S x'_S * M_S                     [g/mol]
        eps_s   = sum_S w'_S * eps_S                   [-]       (MASS fractions)
    Density of the mixed solvent, two options:
        volume_rule = 'chen_song_2004':  1 / d_s = sum_S x'_S / d_S        (Eq. 62 as printed)
        volume_rule = 'ideal':           M_s / d_s = sum_S x'_S * M_S / d_S (ideal molar volumes, as in IDAES)
    Both give the same result for a single solvent. See decisions.md D-3 and issues.md I-7.

    Returns
    -------
    M_s, d_s, eps_s : floats
    """
    x_prime, w_prime = salt_free_fractions(x, z, names)
    M_s = 0.0
    d_s_inv = 0.0
    v_s = 0.0
    eps_s = 0.0
    for i in species_types(z)[0]:                    # solvent molecules only
        M_S = SOLVENTS[names[i]]['M']
        d_S = solvent_density(names[i], T)
        eps_S = dielectric(names[i], T)
        M_s += x_prime[i] * M_S                      # molar average
        d_s_inv += x_prime[i] / d_S                  # 1/d adds up, d itself does not
        v_s += x_prime[i] * M_S / d_S                # ideal molar volume [cm3/mol]
        eps_s += w_prime[i] * eps_S                  # mass fractions here
    if volume_rule == 'chen_song_2004':
        d_s = 1.0 / d_s_inv
    elif volume_rule == 'ideal':
        d_s = M_s / v_s
    else:
        raise ValueError(f"volume_rule must be 'chen_song_2004' or 'ideal', not {volume_rule!r}")
    return M_s, d_s, eps_s


def lngamma_born(z, names, T, eps_s):
    """
    For every ION i (z != 0):
        d ln gamma_i = Q_E**2 / (2 * K_B * T) * (1/eps_s - 1/eps_w) * z_i**2 / r_i * 1e-2
    eps_w = dielectric('Water', T); r_i = BORN_RADIUS[names[i]] in metres;
    Q_E and K_B are the Step 1 constants (Q_E, K_B, cgs units).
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
    prefactor = Q_E**2 / (2 * K_B * T) * (1 / eps_s - 1 / eps_w) * 1e-2
    for i in np.where(z != 0)[0]:                    
        ln_born[i] = prefactor * z[i]**2 / BORN_RADIUS[names[i]]
    return ln_born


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


def gamma_pm_molal(gamma, x, z, nu, names=None, molality_rule='chen_song_2004'):
    """
    Eqs. 69 and 71 for every salt s:
        ln g_pm[s]   = sum_i nu[i, s] * ln gamma_ion_i / sum_i nu[i, s]
        g_pm_m[s]    = g_pm[s] * x_S,     x_S = sum of x over ALL molecules (z == 0)
    The rows of nu belong to the ions in the order they appear in x (skip the molecules).

    molality_rule = 'consistent' adds ln(M_s / M_W) (issues.md I-9): with the ion reference
    state "infinite dilution in water" and m per kg of MIXED solvent, the consistent
    conversion is ln g_pm_m = ln g_pm + ln x_S + ln(M_s / M_W). Needs names. Identical to
    'chen_song_2004' when water is the only solvent.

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
    ln_gpm_m = ln_gpm + np.log(x_S)
    if molality_rule == 'consistent':
        x_prime = salt_free_fractions(x, z, names)[0]
        M_s = sum(x_prime[i] * SOLVENTS[names[i]]['M'] for i in species_types(z)[0])
        ln_gpm_m = ln_gpm_m + np.log(M_s / SOLVENTS['Water']['M'])
    elif molality_rule != 'chen_song_2004':
        raise ValueError(f"molality_rule must be 'chen_song_2004' or 'consistent', not {molality_rule!r}")
    return np.exp(ln_gpm_m)
