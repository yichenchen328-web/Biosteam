"""
Local-composition (NRTL) and long-range (Pitzer-Debye-Hueckel) parts of the eNRTL model.

Chen & Song (2004) AIChE J. 50, 1928 (Eqs. 11-59, Appendix A), with the complete
derivative of Bollas, Chen & Barton (2008) AIChE J. 54, 1608 for systems with more
than one cation or anion (lngamma_local_dY, lngamma_local_inf_dY).

The functions in this file were written in the step-by-step exercises
(code/step1_enrtl/enrtl_skeleton.py) and are copied here unchanged.
Units: cgs (Eq. 57), so A_phi needs no 4*pi*eps0.
"""
import numpy as np

N_A = 6.022045e23     # Avogadro's number [1/mol]
Q_E = 4.80298e-10     # electron charge [esu]
K_B = 1.380622e-16    # Boltzmann constant [erg/K]
RHO = 14.9            # closest approach parameter [-]
M_W = 18.0153         # molecular weight of water [g/mol]
D_W = 0.997           # density of water at 25 C [g/cm3] (default argument of A_phi only)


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


def lngamma_local_dY(X, z, M, P):
    """
    lngamma_local (TODO 5b) differentiates G^E with Y and every table built from Y
    held constant (Chen & Song 2004, Eqs. A1-A3). With two or more cations (or anions)
    adding an ion changes Y, so the tables change too. This function returns the
    missing part of the derivative (Bollas, Chen & Barton 2008, AIChE J. 54, 1608, Eqs. 6-7).
    Full local term:  lngamma_local(X, z, M) + lngamma_local_dY(X, z, M, P)

    Chain rule. g = G^E,lc/RT per mole (Eq. 11). For an ion i:
        dY_k/dn_i = |z_i| * (delta_ik - Y_k) / (sum of X over ions of the same sign as i)
        correction_i = |z_i| * ( D[i] - sum_k Y_k * D[k] )      (k = ions of the same sign as i)
        D[k] = dg/dY_k / (sum of X over the ions of the same sign as k)
    Every term of dg/dY_a carries exactly one factor X_c of a cation, so in D that factor
    becomes X_c / sum_a X_a = Y_c (electroneutral solution: sum_a X_a = sum_c X_c), and the
    mirror for dg/dY_c. This keeps D finite when the ions go to infinite dilution, which
    lngamma_local_inf_dY uses.

    Where Y_a (anion fractions) enters g; the Y_c side is the mirror image:
      (1) the weight of cation cell (c, a):  X_c * Y_a
      (2) G_mol[c, m] = sum_a Y_a * exp(-alpha_m_ca[m, c, a] * tau_ca_m[m, c, a])
          alpha_cm    = sum_a Y_a * alpha_m_ca[m, c, a]
          tau_mol[c, m] = -ln(G_mol[c, m]) / alpha_cm
      (3) tau_cat[m, c, a2] = tau_mol[c, m] - alpha_m_ca[m, c, a2] / alpha_cm * (tau_ca_m - tau_m_ca)[m, c, a2]
          G_cat[m, c, a2]   = exp(-alpha_cm * tau_cat[m, c, a2])          (for every reference anion a2)
    Derivative of a cell term  W * N/S  with respect to the G and tau of one neighbour j:
          d/dG_j = W * X_j * (tau_j - N/S) / S          d/dtau_j = W * X_j * G_j / S

    Molecules get 0 (their Y is always 0). Single salt: Y_k = 1, so D[i] - sum_k Y_k D[k] = 0.

    Returns
    -------
    d_ln_gamma : 1D numpy array, shape (n,)
    """
    X = np.asarray(X, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(z)
    mol, cat, an = species_types(z)
    Y = M['Y']
    Gm, Tm = M['G_mol'], M['tau_mol']
    Gc, Tc = M['G_cat'], M['tau_cat']
    Ga, Ta = M['G_an'], M['tau_an']
    C = cell_sums(X, z, M)
    S_mol, N_mol = C['S_mol'], C['N_mol']
    S_cat, N_cat = C['S_cat'], C['N_cat']
    S_an, N_an = C['S_an'], C['N_an']
    al, t_ca_m, t_m_ca = P['alpha_m_ca'], P['tau_ca_m'], P['tau_m_ca']
    D = np.zeros(n)
#   ----- (1) explicit weights: cation cell (c, a) has X_c * Y_a, anion cell (a, c) has X_a * Y_c -----
    for a in an:
        for c in cat:
            D[a] += Y[c] * N_cat[c, a] / S_cat[c, a]
    for c in cat:
        for a in an:
            D[c] += Y[a] * N_an[a, c] / S_an[a, c]
#   ----- (2) + (3) for anion fractions Y_a: cation c around molecule m, molecule m in cation cells -----
    for m in mol:
        for c in cat:
            alpha_cm = 0
            for a2 in an:
                alpha_cm += Y[a2] * al[m, c, a2]
            dg_dG = X[m] * Y[c] * (Tm[c, m] - N_mol[m] / S_mol[m]) / S_mol[m]
            dg_dT = X[m] * Y[c] * Gm[c, m] / S_mol[m]
            for a in an:
                dG = np.exp(-al[m, c, a] * t_ca_m[m, c, a])                         # dG_mol[c, m]/dY_a
                dT = -dG / (alpha_cm * Gm[c, m]) - Tm[c, m] * al[m, c, a] / alpha_cm  # dtau_mol[c, m]/dY_a
                D[a] += dg_dG * dG + dg_dT * dT
                for a2 in an:
                    dTc = dT + al[m, c, a2] * (t_ca_m[m, c, a2] - t_m_ca[m, c, a2]) * al[m, c, a] / alpha_cm**2
                    dGc = -Gc[m, c, a2] * (al[m, c, a] * Tc[m, c, a2] + alpha_cm * dTc)
                    W = Y[c] * Y[a2]                                                  # weight X_c * Y_a2, X_c -> Y_c
                    D[a] += W * X[m] * (Tc[m, c, a2] - N_cat[c, a2] / S_cat[c, a2]) / S_cat[c, a2] * dGc
                    D[a] += W * X[m] * Gc[m, c, a2] / S_cat[c, a2] * dTc
#   ----- (2) + (3) for cation fractions Y_c: anion a around molecule m, molecule m in anion cells -----
        for a in an:
            alpha_am = 0
            for c2 in cat:
                alpha_am += Y[c2] * al[m, c2, a]
            dg_dG = X[m] * Y[a] * (Tm[a, m] - N_mol[m] / S_mol[m]) / S_mol[m]
            dg_dT = X[m] * Y[a] * Gm[a, m] / S_mol[m]
            for c in cat:
                dG = np.exp(-al[m, c, a] * t_ca_m[m, c, a])
                dT = -dG / (alpha_am * Gm[a, m]) - Tm[a, m] * al[m, c, a] / alpha_am
                D[c] += dg_dG * dG + dg_dT * dT
                for c2 in cat:
                    dTa = dT + al[m, c2, a] * (t_ca_m[m, c2, a] - t_m_ca[m, c2, a]) * al[m, c, a] / alpha_am**2
                    dGa = -Ga[m, a, c2] * (al[m, c, a] * Ta[m, a, c2] + alpha_am * dTa)
                    W = Y[a] * Y[c2]
                    D[c] += W * X[m] * (Ta[m, a, c2] - N_an[a, c2] / S_an[a, c2]) / S_an[a, c2] * dGa
                    D[c] += W * X[m] * Ga[m, a, c2] / S_an[a, c2] * dTa
#   ----- chain rule dY_k/dn_i: the Y of one sign always sum to 1 -----
    d_ln_gamma = np.zeros(n)
    for c in cat:
        d_ln_gamma[c] = np.abs(z[c]) * (D[c] - np.sum(Y[cat] * D[cat]))
    for a in an:
        d_ln_gamma[a] = np.abs(z[a]) * (D[a] - np.sum(Y[an] * D[an]))
    return d_ln_gamma


def lngamma_local_inf_dY(z, M, P, w=0):
    """
    The same correction at the ion reference state: pure solvent w (X_w = 1, everything
    else 0) with the charge fractions Y of the actual solution (Bollas et al. 2008, Eqs. 9-10).
    Full reference term:  lngamma_local_inf(z, M, w) + lngamma_local_inf_dY(z, M, P, w)
    D in lngamma_local_dY stays finite at X_ion = 0, so this is the exact limit.
    """
    X_ref = np.zeros(len(z))
    X_ref[w] = 1
    return lngamma_local_dY(X_ref, z, M, P)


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
