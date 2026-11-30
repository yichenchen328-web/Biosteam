"""
Step 1: electrolyte NRTL (eNRTL), GENERAL multi-component version.

Any number of molecules (z = 0), cations (z > 0) and anions (z < 0).
Model: Chen & Song (2004), AIChE J. 50, 1928 (unsymmetric convention,
reference state = infinite dilution in pure water). Segment numbers r = 1.
Equation numbers refer to that paper; "Layer N" refers to the doc "eNRTL 模型逐层拆解".

Species are identified by their charge z, NOT by their position:
    z == 0 -> molecule (water, methanol, ...)
    z  > 0 -> cation   (Na+, K+, ...)
    z  < 0 -> anion    (Cl-, OH-, CO3-2, ...)
Charges are stored WITH sign. Water must be species 0 (it is the reference solvent).

Notation for the "cell tables" built by the mixing rules (TODO 4):
    G_mol[k, m],    tau_mol[k, m]      neighbour k around a MOLECULE m
    G_cat[k, c, a], tau_cat[k, c, a]   neighbour k around a CATION c, with anion a as the reference
    G_an[k, a, c],  tau_an[k, a, c]    neighbour k around an ANION a, with cation c as the reference
Entries that are not used stay 0 (e.g. a cation around a cation: like-ion repulsion).

Work through the TODOs in order. After each one, run:
    python check_enrtl.py
Replace each `raise NotImplementedError(...)` with your own code.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Constants (given; cgs units, exactly as in Chen & Song 2004)
# ---------------------------------------------------------------------------
N_A = 6.022045e23     # Avogadro's number [1/mol]
Q_E = 4.80298e-10     # electron charge [esu]
K_B = 1.380622e-16    # Boltzmann constant [erg/K]
RHO = 14.9            # closest approach parameter [-]
M_W = 18.0153         # molecular weight of water [g/mol]
D_W = 0.997           # density of water at 25 C [g/cm3]


# ---------------------------------------------------------------------------
# GIVEN helpers (already written for you; read them, do not change them)
# ---------------------------------------------------------------------------
def species_types(z):
    """
    Return three index arrays (molecules, cations, anions), decided from z.
    Example: z = [0, 0, 1, 1, -1, -2] -> mol = [0, 1], cat = [2, 3], an = [4, 5]
    np.where(condition)[0] gives the positions where the condition is True.
    """
    z = np.asarray(z, dtype=float)
    return np.where(z == 0)[0], np.where(z > 0)[0], np.where(z < 0)[0]


def make_params(names, z, mol_mol=None, mol_salt=None, salt_salt=None, alpha_default=0.2):
    """
    Build the parameter arrays from readable, name-based input.

    names : list of species names, e.g. ['Water', 'Na+', 'Cl-'] (same order as x and z)
    mol_mol   : {(m1, m2): (tau_m1_m2, tau_m2_m1, alpha)}             molecule-molecule (plain NRTL)
    mol_salt  : {(m, (c, a)): (tau_m_ca, tau_ca_m, alpha)}            molecule-electrolyte
                e.g. {('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2)}
    salt_salt : {((c1, a1), (c2, a2)): (tau_12, tau_21, alpha)}       electrolyte-electrolyte,
                the two salts must share one ion (common cation or common anion)
    Missing pairs keep the defaults: tau = 0, alpha = alpha_default.

    Returns a dict of arrays, indexed by species position:
        'tau_mol'[i, j], 'alpha_mol'[i, j]          tau_ij for molecule i around molecule j
        'tau_m_ca'[m, c, a], 'tau_ca_m'[m, c, a], 'alpha_m_ca'[m, c, a]
        'tau_cc'[c, a_nb, a_ref], 'alpha_cc'[...]   common cation c: anion a_nb around c, reference a_ref
        'tau_aa'[a, c_nb, c_ref], 'alpha_aa'[...]   common anion a: cation c_nb around a, reference c_ref
    """
    n = len(names)
    idx = {s: i for i, s in enumerate(names)}
    P = dict(
        tau_mol=np.zeros((n, n)), alpha_mol=np.zeros((n, n)),
        tau_m_ca=np.zeros((n, n, n)), tau_ca_m=np.zeros((n, n, n)), alpha_m_ca=np.full((n, n, n), alpha_default),
        tau_cc=np.zeros((n, n, n)), alpha_cc=np.full((n, n, n), alpha_default),
        tau_aa=np.zeros((n, n, n)), alpha_aa=np.full((n, n, n), alpha_default),
    )
    for (i, j), (tij, tji, al) in (mol_mol or {}).items():
        i, j = idx[i], idx[j]
        P['tau_mol'][i, j] = tij
        P['tau_mol'][j, i] = tji
        P['alpha_mol'][i, j] = P['alpha_mol'][j, i] = al
    for (m, (c, a)), (t_m_ca, t_ca_m, al) in (mol_salt or {}).items():
        m, c, a = idx[m], idx[c], idx[a]
        P['tau_m_ca'][m, c, a] = t_m_ca
        P['tau_ca_m'][m, c, a] = t_ca_m
        P['alpha_m_ca'][m, c, a] = al
    for ((c1, a1), (c2, a2)), (t12, t21, al) in (salt_salt or {}).items():
        if c1 == c2:
            c, i1, i2 = idx[c1], idx[a1], idx[a2]
            P['tau_cc'][c, i1, i2] = t12
            P['tau_cc'][c, i2, i1] = t21
            P['alpha_cc'][c, i1, i2] = P['alpha_cc'][c, i2, i1] = al
        elif a1 == a2:
            a, i1, i2 = idx[a1], idx[c1], idx[c2]
            P['tau_aa'][a, i1, i2] = t12
            P['tau_aa'][a, i2, i1] = t21
            P['alpha_aa'][a, i1, i2] = P['alpha_aa'][a, i2, i1] = al
        else:
            raise ValueError("salt-salt pairs must share one ion")
    return P


# ---------------------------------------------------------------------------
# TODO 1 (Layer 0): salt molalities -> true-species mole fractions (GENERAL)
# ---------------------------------------------------------------------------
def molality_to_x(m_salts, nu, M_w=M_W):
    """
    General version: any number of salts and ions, one solvent (water).
    The salts are assumed to dissociate completely.

    Parameters
    ----------
    m_salts : 1D array-like, shape (n_salts,)
        Molality of each salt [mol salt / kg water].
    nu : 2D array-like, shape (n_ions, n_salts)
        Dissociation matrix. nu[i, s] = how many ions i one unit of salt s releases.
        Rows = ions, columns = salts.
    Both may be given as plain Python lists: convert them with np.asarray first.

    Example: KOH 1 mol/kg + K2CO3 0.5 mol/kg, ions in the order [K+, OH-, CO3-2]
        m_salts = [1.0, 0.5]
        nu = [[1, 2],     # K+   : 1 per KOH, 2 per K2CO3
              [1, 0],     # OH-  : 1 per KOH
              [0, 1]]     # CO3-2: 1 per K2CO3
        moles of ion i = sum over salts s of nu[i, s] * m_salts[s]
                       = [1*1 + 2*0.5,  1*1 + 0*0.5,  0*1 + 1*0.5] = [2.0, 1.0, 0.5]
    Basis: 1 kg (1000 g) of water, so moles of water = 1000 / M_w.
    Then x_i = moles_i / (total moles).

    One salt is just the special case with one column, e.g. NaCl 1 mol/kg:
        m_salts = [1.0], nu = [[1], [1]]

    Returns
    -------
    x : 1D numpy array, shape (1 + n_ions,), sums to 1
        Order: [water, ion 1, ion 2, ...], ions in the same order as the rows of nu.
    """
    nu_array = np.asarray(nu, dtype=float)
    ion_terms = nu_array * np.asarray(m_salts, dtype=float)
    moles_of_ions = np.sum(ion_terms, axis=1)
    moles_of_water = 1000 / M_w
    moleculars_terms = np.insert(moles_of_ions, 0, moles_of_water)
    total_moles = np.sum(moleculars_terms)
    return moleculars_terms / total_moles



def charge_balance(x, z):
    """
    Electroneutrality check: return sum_i z_i * x_i. It must be (almost) 0.

    x : array, shape (n,), mole fractions in the order [water, ions...]
    z : array-like, shape (n,), charges WITH sign, same order (water: 0)

    Example: KOH + K2CO3 above, z = [0, +1, -1, -2]
        +1*x_K - 1*x_OH - 2*x_CO3 = 0  if the dissociation matrix is right.
    A wrong matrix (e.g. writing 1 K+ per K2CO3 instead of 2) gives a non-zero value.
    """
    z = np.asarray(z, dtype = float)
    sum_ion = x * z
    return np.sum(sum_ion) 
        


# ---------------------------------------------------------------------------
# TODO 2 (Layer 8): dielectric constant of water
# ---------------------------------------------------------------------------
def water_dielectric(T):
    """
    Relative dielectric constant of water, Chen & Song (2004) Table 1:
        eps = A + B * (1/T - 1/C),   A = 78.52, B = 31989.4 K, C = 298.15 K
    T in K. At 298.15 K this must give exactly 78.52.
    """
    A = 78.52
    B = 31989.4
    C = 298.15
    return A + B * (1/T - 1/C)


# ---------------------------------------------------------------------------
# TODO 3 (Layer 4): charge-weighted mole fractions (GENERAL)
# ---------------------------------------------------------------------------
def charge_weighted_X(x, z):
    """
    General version: any number of species, any number of molecular solvents.

        X_j = C_j * x_j      (Eq. 8)
        C_j = |z_j|  for ions      (z_j != 0)
        C_j = 1      for molecules (z_j == 0)

    Parameters
    ----------
    x : array-like, shape (n,)   mole fractions, e.g. [water, ion 1, ion 2, ...]
    z : array-like, shape (n,)   charges WITH sign, same order as x
    Both may be plain Python lists: convert them with np.asarray first.

    Examples
    --------
    KOH + K2CO3 + KHCO3, species [water, K+, OH-, CO3-2, HCO3-]:
        z = [0, +1, -1, -2, -1]  ->  C = [1, 1, 1, 2, 1]
    water + methanol + K+ + CO3-2 (two molecular solvents):
        z = [0, 0, +1, -2]       ->  C = [1, 1, 1, 2]

    Decide "molecule or ion" from z itself, NOT from the position:
    a molecule is not always at index 0, and there may be more than one.

    Returns
    -------
    X : 1D numpy array, shape (n,)
    """
    C = np.zeros(len(z))
    for i in range(len(z)):
        if z[i] == 0:
            C[i] += 1
        else:
            C[i] += abs(z[i])
    return C * x


# ---------------------------------------------------------------------------
# TODO 4a (Layer 5): charge fractions Y
# ---------------------------------------------------------------------------
def charge_fractions_Y(X, z):
    """
    Eqs. 30-31:
        Y_a = X_a / (sum of X over ALL anions)     for every anion a
        Y_c = X_c / (sum of X over ALL cations)    for every cation c
        Y   = 0                                    for molecules

    Example: species [water, Na+, K+, Cl-] with X = [0.91, 0.02, 0.02, 0.05]
        Y = [0, 0.02/0.04, 0.02/0.04, 0.05/0.05] = [0, 0.5, 0.5, 1.0]
        (cations are divided by the cation sum 0.04, the anion by the anion sum 0.05)
    Use species_types(z) to get the index arrays.

    Returns
    -------
    Y : 1D numpy array, shape (n,)
    """
    X = np.asarray(X, dtype=float)
    z = np.asarray(z, dtype=float)
    Y = np.zeros(len(z))
    mol, cat, an = species_types(z)
    sum_c = np.sum(X[cat])
    sum_a = np.sum(X[an])
    Y[cat] = X[cat] / sum_c if sum_c > 0 else 0
    Y[an] = X[an] / sum_a if sum_a > 0 else 0
    Y[mol] = 0
    return Y
    
# ---------------------------------------------------------------------------
# TODO 4b (Layer 6): cell table around MOLECULES
# ---------------------------------------------------------------------------
def molecule_cell_tables(Y, z, P):
    """
    Fill G_mol[k, m] and tau_mol[k, m] for every molecule m (centre) and every
    species k (neighbour). Columns of ions are not used and stay 0.

    neighbour k is a MOLECULE (plain NRTL):
        tau_mol[k, m] = P['tau_mol'][k, m]
        G_mol[k, m]   = exp(-P['alpha_mol'][k, m] * tau_mol[k, m])      (k == m gives tau 0, G 1)
    neighbour k is a CATION c  (Eqs. 28, 32, 34; average over all anions a):
        alpha_cm      = sum_a Y_a * P['alpha_m_ca'][m, c, a]
        G_mol[c, m]   = sum_a Y_a * exp(-P['alpha_m_ca'][m, c, a] * P['tau_ca_m'][m, c, a])
        tau_mol[c, m] = -ln(G_mol[c, m]) / alpha_cm
    neighbour k is an ANION a  (Eqs. 29, 33, 35; average over all cations c):
        alpha_am      = sum_c Y_c * P['alpha_m_ca'][m, c, a]
        G_mol[a, m]   = sum_c Y_c * exp(-P['alpha_m_ca'][m, c, a] * P['tau_ca_m'][m, c, a])
        tau_mol[a, m] = -ln(G_mol[a, m]) / alpha_am
    
    Returns
    -------
    G_mol, tau_mol : 2D numpy arrays, shape (n, n)
    """
    n = len(z)
    G_mol = np.zeros((n, n))
    tau_mol = np.zeros((n, n))
    mol, cat, an = species_types(z)
    for m in mol:
        for k in mol:
            if k == m:
                tau_mol[k, m] = 0
                G_mol[k, m] = 1
            if k != m:
                tau_mol[k, m] = P['tau_mol'][k, m]
                G_mol[k, m] = np.exp(-P['alpha_mol'][k, m] * tau_mol[k, m])
        for c in cat:
            alpha_cm = 0
            G_cm = 0
            for a in an:
                alpha_cm += Y[a] * P['alpha_m_ca'][m, c, a]
                G_cm += Y[a] * np.exp(-P['alpha_m_ca'][m, c, a] * P['tau_ca_m'][m, c, a])
            G_mol[c, m] = G_cm
            tau_mol[c, m] = -np.log(G_mol[c, m]) / alpha_cm
        for a in an:
            alpha_am = 0
            G_am = 0
            for c in cat:
                alpha_am += Y[c] * P['alpha_m_ca'][m, c, a]
                G_am += Y[c] * np.exp(-P['alpha_m_ca'][m, c, a] * P['tau_ca_m'][m, c, a])
            G_mol[a, m] = G_am
            tau_mol[a, m] = -np.log(G_mol[a, m]) / alpha_am
    return G_mol, tau_mol



# ---------------------------------------------------------------------------
# TODO 4c (Layer 6): cell table around CATIONS
# ---------------------------------------------------------------------------
def cation_cell_tables(Y, z, P, tau_mol):
    """
    Fill G_cat[k, c, a] and tau_cat[k, c, a]: neighbour k around cation c,
    with anion a as the reference, for every cation c and every anion a.

    neighbour k is a MOLECULE m  (Eqs. 36, 38, 40):
        alpha_cm         = sum_a' Y_a' * P['alpha_m_ca'][m, c, a']        (same as in TODO 4b)
        tau_cat[m, c, a] = tau_mol[c, m] - P['alpha_m_ca'][m, c, a] / alpha_cm
                                          * (P['tau_ca_m'][m, c, a] - P['tau_m_ca'][m, c, a])
        G_cat[m, c, a]   = exp(-alpha_cm * tau_cat[m, c, a])
    neighbour k is the reference anion itself (k == a):
        tau_cat[a, c, a] = 0,  G_cat[a, c, a] = 1
    neighbour k is ANOTHER anion a2 (a2 != a), electrolyte-electrolyte parameter:
        tau_cat[a2, c, a] = P['tau_cc'][c, a2, a]
        G_cat[a2, c, a]   = exp(-P['alpha_cc'][c, a2, a] * tau_cat[a2, c, a])
    neighbour k is a CATION: stays 0 (like-ion repulsion).

    Returns
    -------
    G_cat, tau_cat : 3D numpy arrays, shape (n, n, n)
    """
    n = len(z)
    G_cat = np.zeros((n, n, n))
    tau_cat = np.zeros((n, n, n))
    mol, cat, an = species_types(z)
    for c in cat:
        for a in an:
            for m in mol:
                alpha_cm = 0
                for a_prime in an:
                    alpha_cm += Y[a_prime] * P['alpha_m_ca'][m, c, a_prime]
                tau_cat[m, c, a] = tau_mol[c, m] - P['alpha_m_ca'][m, c, a] / alpha_cm * (P['tau_ca_m'][m, c, a] - P['tau_m_ca'][m, c, a])
                G_cat[m, c, a] = np.exp(-alpha_cm * tau_cat[m, c, a])
            tau_cat[a, c, a] = 0
            G_cat[a, c, a] = 1
            for a2 in an:
                if a2 != a:
                    tau_cat[a2, c, a] = P['tau_cc'][c, a2, a]
                    G_cat[a2, c, a] = np.exp(-P['alpha_cc'][c, a2, a] * tau_cat[a2, c, a])
    return G_cat, tau_cat



# ---------------------------------------------------------------------------
# TODO 4d (Layer 6): cell table around ANIONS (mirror of TODO 4c)
# ---------------------------------------------------------------------------
def anion_cell_tables(Y, z, P, tau_mol):
    """
    Fill G_an[k, a, c] and tau_an[k, a, c]: neighbour k around anion a,
    with cation c as the reference. Exactly the mirror of TODO 4c:

    neighbour k is a MOLECULE m  (Eqs. 37, 39, 41):
        alpha_am        = sum_c' Y_c' * P['alpha_m_ca'][m, c', a]
        tau_an[m, a, c] = tau_mol[a, m] - P['alpha_m_ca'][m, c, a] / alpha_am
                                         * (P['tau_ca_m'][m, c, a] - P['tau_m_ca'][m, c, a])
        G_an[m, a, c]   = exp(-alpha_am * tau_an[m, a, c])
    neighbour k is the reference cation itself (k == c):  tau 0, G 1
    neighbour k is ANOTHER cation c2 (c2 != c):
        tau_an[c2, a, c] = P['tau_aa'][a, c2, c]
        G_an[c2, a, c]   = exp(-P['alpha_aa'][a, c2, c] * tau_an[c2, a, c])
    neighbour k is an ANION: stays 0.

    Returns
    -------
    G_an, tau_an : 3D numpy arrays, shape (n, n, n)
    """
    n = len(z)
    G_an = np.zeros((n, n, n))
    tau_an = np.zeros((n, n, n))
    mol, cat, an = species_types(z)
    for a in an:
        for c in cat:
            for m in mol:
                alpha_am = 0
                for c_prime in cat:
                    alpha_am += Y[c_prime] * P['alpha_m_ca'][m, c_prime, a]
                tau_an[m, a, c] = tau_mol[a, m] - P['alpha_m_ca'][m, c, a] / alpha_am * (P['tau_ca_m'][m, c, a] - P['tau_m_ca'][m, c, a])
                G_an[m, a, c] = np.exp(-alpha_am * tau_an[m, a, c])
            tau_an[c, a, c] = 0
            G_an[c, a, c] = 1
            for c2 in cat:
                if c2 != c:
                    tau_an[c2, a, c] = P['tau_aa'][a, c2, c]
                    G_an[c2, a, c] = np.exp(-P['alpha_aa'][a, c2, c] * tau_an[c2, a, c])
    return G_an, tau_an

def mixing_rules(X, z, P):
    """GIVEN: runs TODO 4a-4d and collects the results in one dict."""
    Y = charge_fractions_Y(X, z)
    G_mol, tau_mol = molecule_cell_tables(Y, z, P)
    G_cat, tau_cat = cation_cell_tables(Y, z, P, tau_mol)
    G_an, tau_an = anion_cell_tables(Y, z, P, tau_mol)
    return dict(Y=Y, G_mol=G_mol, tau_mol=tau_mol, G_cat=G_cat, tau_cat=tau_cat, G_an=G_an, tau_an=tau_an)


# ---------------------------------------------------------------------------
# TODO 5a (Layer 5): the "parts" of every cell
# ---------------------------------------------------------------------------
def cell_sums(X, z, M):
    """
    For every cell, the total weight S and the weighted tau sum N
    (sum over ALL species k; unused table entries are 0, so they drop out):

        molecule m centre:            S_mol[m]    = sum_k X_k * G_mol[k, m]
                                      N_mol[m]    = sum_k X_k * G_mol[k, m] * tau_mol[k, m]
        cation c centre, ref anion a: S_cat[c, a] = sum_k X_k * G_cat[k, c, a]
                                      N_cat[c, a] = sum_k X_k * G_cat[k, c, a] * tau_cat[k, c, a]
        anion a centre, ref cation c: S_an[a, c]  = sum_k X_k * G_an[k, a, c]
                                      N_an[a, c]  = sum_k X_k * G_an[k, a, c] * tau_an[k, a, c]

    M is the dict returned by mixing_rules.

    Returns
    -------
    dict with keys 'S_mol', 'N_mol' (shape (n,)), 'S_cat', 'N_cat', 'S_an', 'N_an' (shape (n, n))
    """
    mol, cat, an = species_types(z)
    n = len(z)
    S_mol = np.zeros(n)
    N_mol = np.zeros(n)
    S_cat = np.zeros((n, n))
    N_cat = np.zeros((n, n))
    S_an = np.zeros((n, n))
    N_an = np.zeros((n, n))
    for m in mol:
        S_mol[m] = np.sum(X * M['G_mol'][:, m])
        N_mol[m] = np.sum(X * M['G_mol'][:, m] * M['tau_mol'][:, m])
    for c in cat:
        for a in an:
            S_cat[c, a] = np.sum(X * M['G_cat'][:, c, a])
            N_cat[c, a] = np.sum(X * M['G_cat'][:, c, a] * M['tau_cat'][:, c, a])
    for a in an:
        for c in cat:
            S_an[a, c] = np.sum(X * M['G_an'][:, a, c])
            N_an[a, c] = np.sum(X * M['G_an'][:, a, c] * M['tau_an'][:, a, c])
    return dict(S_mol=S_mol, N_mol=N_mol, S_cat=S_cat, N_cat=N_cat, S_an=S_an, N_an=N_an)



# ---------------------------------------------------------------------------
# TODO 5b (Layer 7): local-composition ln(gamma), Appendix A, Eqs. A1-A3
# ---------------------------------------------------------------------------
def lngamma_local(X, z, M):
    """
    Assemble ln(gamma_i^lc) for every species from the cell parts (TODO 5a).
    Short names: Gm, Tm = M['G_mol'], M['tau_mol'];  Gc, Tc = M['G_cat'], M['tau_cat'];
                 Ga, Ta = M['G_an'], M['tau_an'];     Y = M['Y']
    Sums over m' run over molecules, over c / c' over cations, over a / a' over anions.

    MOLECULE m (A1):
        ln g_m = N_mol[m]/S_mol[m]
               + sum_m'      X_m' * Gm[m, m'] / S_mol[m'] * (Tm[m, m'] - N_mol[m']/S_mol[m'])
               + sum_c sum_a Y_a * X_c * Gc[m, c, a] / S_cat[c, a] * (Tc[m, c, a] - N_cat[c, a]/S_cat[c, a])
               + sum_a sum_c Y_c * X_a * Ga[m, a, c] / S_an[a, c]  * (Ta[m, a, c] - N_an[a, c]/S_an[a, c])

    CATION c (A2):
        ln g_c / |z_c| = sum_a Y_a * N_cat[c, a]/S_cat[c, a]
               + sum_m       X_m * Gm[c, m] / S_mol[m] * (Tm[c, m] - N_mol[m]/S_mol[m])
               + sum_a sum_c' Y_c' * X_a * Ga[c, a, c'] / S_an[a, c'] * (Ta[c, a, c'] - N_an[a, c']/S_an[a, c'])

    ANION a (A3):
        ln g_a / |z_a| = sum_c Y_c * N_an[a, c]/S_an[a, c]
               + sum_m       X_m * Gm[a, m] / S_mol[m] * (Tm[a, m] - N_mol[m]/S_mol[m])
               + sum_c sum_a' Y_a' * X_c * Gc[a, c, a'] / S_cat[c, a'] * (Tc[a, c, a'] - N_cat[c, a']/S_cat[c, a'])

    Same pattern as Step 0: line 1 = the species as the centre of its own cell,
    the other lines = the species as a neighbour in the other cells.

    Returns
    -------
    ln_gamma_lc : 1D numpy array, shape (n,)
    """
    z = np.asarray(z, dtype=float)
    g_mol = np.zeros(len(z))
    g_cat = np.zeros(len(z))
    g_an = np.zeros(len(z))
    mol, cat, an = species_types(z)
# M only holds the TODO 4 tables; the cell parts come from TODO 5a
    C = cell_sums(X, z, M)
    S_mol, N_mol = C['S_mol'], C['N_mol']
    S_cat, N_cat = C['S_cat'], C['N_cat']
    S_an, N_an = C['S_an'], C['N_an']
#   ----- part A1 molecule -----
    for m in mol:
        g_mol[m] = N_mol[m] / S_mol[m]
        for m_prime in mol:
            g_mol[m] += X[m_prime] * M['G_mol'][m, m_prime] / S_mol[m_prime] * (M['tau_mol'][m, m_prime] - N_mol[m_prime] / S_mol[m_prime])
        for c in cat:
            for a in an:
                g_mol[m] += M['Y'][a] * X[c] * M['G_cat'][m, c, a] / S_cat[c, a] * (M['tau_cat'][m, c, a] - N_cat[c, a] / S_cat[c, a])
        for a in an:
            for c in cat:
                g_mol[m] += M['Y'][c] * X[a] * M['G_an'][m, a, c] / S_an[a, c] * (M['tau_an'][m, a, c] - N_an[a, c] / S_an[a, c])
#   ----- part A2 cation -----
    for c in cat:
        g_cat[c] = 0
        for a in an:
            g_cat[c] += M['Y'][a] * N_cat[c, a] / S_cat[c, a]
        for m in mol:
            g_cat[c] += X[m] * M['G_mol'][c, m] / S_mol[m] * (M['tau_mol'][c, m] - N_mol[m] / S_mol[m])
        for a in an:
            for c_prime in cat:
                g_cat[c] += M['Y'][c_prime] * X[a] * M['G_an'][c, a, c_prime] / S_an[a, c_prime] * (M['tau_an'][c, a, c_prime] - N_an[a, c_prime] / S_an[a, c_prime])
#   ----- part A3 anion -----
    for a in an:
        g_an[a] = 0
        for c in cat:
            g_an[a] += M['Y'][c] * N_an[a, c] / S_an[a, c]
        for m in mol:
            g_an[a] += X[m] * M['G_mol'][a, m] / S_mol[m] * (M['tau_mol'][a, m] - N_mol[m] / S_mol[m])
        for c in cat:
            for a_prime in an:
                g_an[a] += M['Y'][a_prime] * X[c] * M['G_cat'][a, c, a_prime] / S_cat[c, a_prime] * (M['tau_cat'][a, c, a_prime] - N_cat[c, a_prime] / S_cat[c, a_prime])
 # A2/A3 give ln(gamma)/|z|; undo that division (molecules are untouched because their |z| would zero them)
    z = np.asarray(z, dtype=float)
    ln_gamma = g_mol + g_cat + g_an
    ln_gamma[cat] *= np.abs(z[cat])
    ln_gamma[an] *= np.abs(z[an])
    return ln_gamma


# ---------------------------------------------------------------------------
# TODO 6 (Layer 7): infinite-dilution values for the reference correction
# ---------------------------------------------------------------------------
def lngamma_local_inf(z, M, w=0):
    """
    ln(gamma_i^inf,lc) for ions at infinite dilution in pure water w (Eqs. 47-48):
        cation c:  |z_c| * ( sum_a Y_a * tau_cat[w, c, a] + G_mol[c, w] * tau_mol[c, w] )
        anion a:   |z_a| * ( sum_c Y_c * tau_an[w, a, c]  + G_mol[a, w] * tau_mol[a, w] )
        molecules: 0  (they keep the symmetric reference: pure liquid)

    Returns
    -------
    1D numpy array, shape (n,)
    """
    ln_gamma_inf = np.zeros(len(z))
    mol, cat, an = species_types(z)
    for c in cat:
        ln_gamma_inf[c] = np.abs(z[c]) * (np.sum(M['Y'][an] * M['tau_cat'][w, c, an]) + M['G_mol'][c, w] * M['tau_mol'][c, w])
    for a in an:
        ln_gamma_inf[a] = np.abs(z[a]) * (np.sum(M['Y'][cat] * M['tau_an'][w, a, cat]) + M['G_mol'][a, w] * M['tau_mol'][a, w]) 
    return ln_gamma_inf
    


# ---------------------------------------------------------------------------
# TODO 7 (Layer 8): long-range Pitzer-Debye-Huckel term (already general)
# ---------------------------------------------------------------------------
def A_phi(T, eps, d=D_W):
    """
    Debye-Huckel parameter (Eq. 57, cgs units, NO 4*pi*eps0 needed):
        A_phi = (1/3) * (2*pi*N_A*d/1000)**0.5 * (Q_E**2 / (eps*K_B*T))**1.5
    Check: water at 298.15 K gives about 0.3904.
    """
    aphi = (1/3) * (2 * np.pi * N_A * d / 1000)**0.5 * (Q_E**2 / (eps * K_B * T))**1.5
    return aphi


def lngamma_pdh(x, z, Aphi, M_s=M_W):
    """
    Long-range contribution for every species (Eq. 59):
        I_x = 0.5 * sum_i x_i * z_i**2
        ln g_i = -(1000/M_s)**0.5 * Aphi * [ (2*z_i**2/RHO) * ln(1 + RHO*I_x**0.5)
                                             + (z_i**2 * I_x**0.5 - 2*I_x**1.5) / (1 + RHO*I_x**0.5) ]
    Uses the TRUE mole fractions x (not X). Works for any number of species.

    Returns
    -------
    ln_gamma_pdh : 1D numpy array, shape (n,)
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    I_x = 0.5 * np.sum(x * z**2)
    ln_gamma_pdh = -(1000/M_s)**0.5 * Aphi * ((2*z**2/RHO) * np.log(1 + RHO*I_x**0.5) + (z**2 * I_x**0.5 - 2*I_x**1.5) / (1 + RHO*I_x**0.5))
    return ln_gamma_pdh


# ---------------------------------------------------------------------------
# TODO 8 (Layer 10): put everything together (water + any salts)
# ---------------------------------------------------------------------------
def enrtl_gamma(m_salts, nu, z, P, T):
    """
    eNRTL activity coefficients of an aqueous solution of any number of salts.
    Species order: [water, ion 1, ion 2, ...], ions in the order of the rows of nu.

    Steps:
        1. x = molality_to_x(m_salts, nu);  X = charge_weighted_X(x, z)
        2. M = mixing_rules(X, z, P)
        3. ln gamma* = lngamma_local(X, z, M) - lngamma_local_inf(z, M, 0)
                       + lngamma_pdh(x, z, A_phi(T, water_dielectric(T)))
        4. mean ionic activity coefficient of every salt s (Eq. 69), over the ions i:
               ln g_pm[s] = sum_i nu[i, s] * ln gamma*_ion_i / sum_i nu[i, s]
           (careful: rows of nu are ions only, while ln gamma* also has water at position 0)
        5. molality scale (Eq. 71): ln g_pm_m[s] = ln g_pm[s] + ln(x_water)

    Returns
    -------
    gamma      : 1D numpy array, shape (n,), [water, ions...]
    gamma_pm_m : 1D numpy array, shape (n_salts,), one value per salt (molality scale)
    """
    gamma = np.zeros(len(z))
    gamma_pm_m = np.zeros(len(m_salts))
    nu = np.asarray(nu, dtype=float)
    m_salts = np.asarray(m_salts, dtype=float)
    x = molality_to_x(m_salts, nu)
    X = charge_weighted_X(x, z)
    M = mixing_rules(X, z, P)
    ln_gamma_local = lngamma_local(X, z, M)
    ln_gamma_local_inf = lngamma_local_inf(z, M, 0)
    ahi = A_phi(T, water_dielectric(T))
    ln_gamma_pdh = lngamma_pdh(x, z, ahi)
    ln_gamma_star = ln_gamma_local - ln_gamma_local_inf + ln_gamma_pdh
    ln_gamma_pm = np.zeros(len(m_salts))
    for s in range(len(m_salts)):
        ln_gamma_pm[s] = np.sum(nu[:, s] * ln_gamma_star[1:]) / np.sum(nu[:, s])
    ln_gamma_pm_m = ln_gamma_pm + np.log(x[0])
    gamma = np.exp(ln_gamma_star)
    gamma_pm_m = np.exp(ln_gamma_pm_m)
    return gamma, gamma_pm_m
    


if __name__ == "__main__":
    names = ['Water', 'Na+', 'Cl-']
    z = [0, 1, -1]
    P = make_params(names, z, mol_salt={('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2)})
    for m in [0.1, 0.5, 1.0, 2.0, 4.0, 6.0]:
        gamma, gamma_pm_m = enrtl_gamma([m], [[1], [1]], z, P, 298.15)
        print(f"NaCl m = {m:4.1f} mol/kg   gamma_pm (molality) = {gamma_pm_m[0]:.4f}")
