"""
Step 0 warm-up: NRTL activity coefficients for a molecular (non-electrolyte) mixture.

Goal
----
Write a function that takes the liquid composition x, temperature T and the
NRTL parameters, and returns the activity coefficient of every component.


NRTL equation (same as Chen & Song 2004, Eq. 18, with X_j = x_j for molecules)
--------------------------------------------------------------------------
    G_ij = exp(-alpha_ij * tau_ij)

    ln(gamma_i) =   sum_j( x_j * tau_ji * G_ji ) / sum_k( x_k * G_ki )
                  + sum_j [ x_j * G_ij / sum_k( x_k * G_kj )
                            * ( tau_ij - sum_m( x_m * tau_mj * G_mj ) / sum_k( x_k * G_kj ) ) ]

Watch the order of the indices: the first term uses tau_ji and G_ji (j -> i),
the second term uses G_ij and tau_ij (i -> j).
"""
import numpy as np


def compute_tau(T, a, b):
    """
    Return the matrix of binary interaction parameters tau_ij = a_ij + b_ij / T.

    Parameters
    ----------
    T : float
        Temperature [K].
    a, b : 2D numpy arrays, shape (n, n)
        NRTL parameters. Diagonal entries are zero.

    Returns
    -------
    tau : 2D numpy array, shape (n, n)
    """
    return a + b / T
    


def compute_G(tau, alpha):
    """
    Return the matrix G_ij = exp(-alpha_ij * tau_ij).

    Parameters
    ----------
    tau : 2D numpy array, shape (n, n)
    alpha : 2D numpy array, shape (n, n), symmetric

    Returns
    -------
    G : 2D numpy array, shape (n, n). Diagonal entries should equal 1.
    """
    return np.exp(-alpha * tau)


def nrtl_gamma(x, T, a, b, alpha):
    """
    Return NRTL activity coefficients.

    Parameters
    ----------
    x : 1D array-like, shape (n,)
        Liquid mole fractions (should sum to 1).
    T : float
        Temperature [K].
    a, b, alpha : 2D numpy arrays, shape (n, n)

    Returns
    -------
    gamma : 1D numpy array, shape (n,)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    tau = compute_tau(T, a, b)
    G = compute_G(tau, alpha)
    ln_gamma = np.zeros(n)
    first_term_numerator = x * tau.T * G.T
    first_term_denominator = x * G.T

    S = np.zeros(n)
    F = np.zeros(n)
    for i in range(n):
        numerator = 0
        denominator = 0
        for j in range(n):
            numerator += first_term_numerator[i, j]
            denominator += first_term_denominator[i, j]
        S[i] = denominator
        F[i] = numerator / denominator

    for i in range(n):
        second_term = 0
        for j in range(n):
            second_term += x[j] * G[i, j] / S[j] * (tau[i, j] - F[j])
        ln_gamma[i] = F[i] + second_term
    
    return np.exp(ln_gamma)    


if __name__ == "__main__":
    # Water (0) - Methanol (1), Chen & Song (2004) Table 1
    a = np.array([[0.0, 4.824],
                  [-2.626, 0.0]])
    b = np.array([[0.0, -1329.544],
                  [828.387, 0.0]])
    alpha = np.array([[0.0, 0.3],
                      [0.3, 0.0]])

    for x_water in [1.0, 0.8, 0.5, 0.2, 0.0]:
        x = [x_water, 1.0 - x_water]
        gamma = nrtl_gamma(x, 298.15, a, b, alpha)
        print(f"x_water = {x_water:.1f}  gamma_water = {gamma[0]:.5f}  gamma_methanol = {gamma[1]:.5f}")
