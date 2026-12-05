"""
ENRTL: one object that holds the species, the parameters and the options, and returns
activity coefficients. This is the only part that is new in the package; it calls the
functions of core.py, temperature.py and solvents.py in the same order as the step 3
function enrtl_gamma_mix.

Conventions (see interface.md):
    - species order = solvents first (in the order given), then ions (in the order given)
    - molecules: symmetric reference state (pure liquid)
    - ions: unsymmetric reference state, infinite dilution in the reference solvent (water)
    - ln_gamma / gamma: mole-fraction (rational) scale, true species
    - gamma_pm: mean ionic activity coefficient of each salt, molality scale
"""
import warnings

import numpy as np

from .core import (charge_weighted_X, mixing_rules, lngamma_local, lngamma_local_inf,
                   lngamma_local_dY, lngamma_local_inf_dY, A_phi, lngamma_pdh)
from .temperature import params_at_T
from .solvents import (SOLVENTS, BORN_RADIUS, solvent_properties, lngamma_born,
                       solvent_salt_x, gamma_pm_molal)


def _flat(key):
    """All species names in a parameter key, e.g. ('Water', ('K+', 'Cl-')) -> ['Water', 'K+', 'Cl-']."""
    out = []
    for part in key:
        out.extend(part if isinstance(part, tuple) else [part])
    return out


def split_parameters(parameters):
    """One parameter dict -> (mol_mol, mol_salt, salt_salt), sorted by the shape of the key."""
    mol_mol, mol_salt, salt_salt = {}, {}, {}
    for key, value in (parameters or {}).items():
        if len(value) != 3:
            raise ValueError(f"parameter {key}: expected (tau_12, tau_21, alpha), got {value!r}")
        a, b = key
        if isinstance(a, str) and isinstance(b, str):
            mol_mol[key] = value
        elif isinstance(a, str) and isinstance(b, tuple):
            mol_salt[key] = value
        elif isinstance(a, tuple) and isinstance(b, tuple):
            salt_salt[key] = value
        else:
            raise ValueError(f"cannot tell what kind of pair {key!r} is")
    return mol_mol, mol_salt, salt_salt


class ENRTL:
    """
    Electrolyte NRTL activity coefficient model (Chen & Song 2004 with the
    Bollas, Chen & Barton 2008 derivative for mixed electrolytes).

    Parameters
    ----------
    solvents : list of str
        Molecular species, names from solvents.SOLVENTS (e.g. ['Water', 'Methanol']).
        Must contain the reference solvent (default 'Water').
    ions : dict {name: charge}
        e.g. {'K+': 1, 'Cl-': -1}. Charges are integers with sign.
    parameters : dict, optional
        Binary parameters, format described in parameters.py. Pairs not given get tau = 0.
        Pairs that name a species not in this model are skipped (listed in self.unused_parameters),
        so whole literature tables can be passed in.
    salts : dict {salt name: {ion: stoichiometric number}}, optional
        Needed only for x_from_molality and gamma_pm, e.g. {'KCl': {'K+': 1, 'Cl-': 1}}.
    born : bool
        Add the Born term (only matters with more than one solvent). Default True (D-2).
    volume_rule : 'chen_song_2004' or 'ideal'
        Density of the mixed solvent in the long-range term (D-3).
    molality_rule : 'chen_song_2004' or 'consistent'
        Conversion of gamma_pm to the molality scale in mixed solvents (I-9).
    reference_solvent : str
        Ion reference state = infinite dilution in this solvent. Default 'Water'.
    alpha_default : float
        alpha for pairs that are not given. Default 0.2.
    warn_missing : bool
        Warn about solvent-salt pairs without parameters.
    """

    def __init__(self, solvents, ions, parameters=None, salts=None, born=True,
                 volume_rule='chen_song_2004', molality_rule='chen_song_2004',
                 reference_solvent='Water', alpha_default=0.2, warn_missing=True):
        self.solvents = list(solvents)
        self.ions = dict(ions)
        self.names = self.solvents + list(self.ions)
        self.z = [0] * len(self.solvents) + [int(c) for c in self.ions.values()]
        self.born = bool(born)
        self.volume_rule = volume_rule
        self.molality_rule = molality_rule
        self.reference_solvent = reference_solvent
        self.alpha_default = alpha_default
        self.unused_parameters = []
        used = {}
        for key, value in (parameters or {}).items():
            if all(name in self.names for name in _flat(key)):
                used[key] = value
            else:
                self.unused_parameters.append(key)        # pair for species not in this model
        self.mol_mol, self.mol_salt, self.salt_salt = split_parameters(used)
        self.salts = {k: dict(v) for k, v in (salts or {}).items()}
        self._check(warn_missing)

    # ------------------------------------------------------------------ input checks
    def _check(self, warn_missing):
        for s in self.solvents:
            if s not in SOLVENTS:
                raise KeyError(f"solvent {s!r} has no data in solvents.SOLVENTS; add M and eps there first")
        if self.reference_solvent not in self.solvents:
            raise ValueError(f"the reference solvent {self.reference_solvent!r} must be one of the solvents")
        if any(c == 0 for c in self.ions.values()):
            raise ValueError("an ion cannot have charge 0; put neutral species in solvents")
        cations = [i for i, c in self.ions.items() if c > 0]
        anions = [i for i, c in self.ions.items() if c < 0]
        for (m1, m2) in self.mol_mol:
            for m in (m1, m2):
                if m not in self.solvents:
                    raise KeyError(f"parameter ({m1!r}, {m2!r}): {m!r} is not in solvents")
        for (m, (c, a)) in self.mol_salt:
            if m not in self.solvents or c not in cations or a not in anions:
                raise KeyError(f"parameter ({m!r}, ({c!r}, {a!r})): need a solvent, a cation and an anion "
                               f"of this model, cation first")
        for ((c1, a1), (c2, a2)) in self.salt_salt:
            if c1 != c2 and a1 != a2:
                raise ValueError(f"salt-salt pair {((c1, a1), (c2, a2))}: the two salts must share one ion")
        for name, comp in self.salts.items():
            for ion in comp:
                if ion not in self.ions:
                    raise KeyError(f"salt {name!r}: ion {ion!r} is not in ions")
            if sum(self.ions[i] * n for i, n in comp.items()) != 0:
                raise ValueError(f"salt {name!r} is not electroneutral")
        if self.born and len(self.solvents) > 1:
            missing = [i for i in self.ions if i not in BORN_RADIUS]
            if missing:
                raise KeyError(f"Born term needs radii for {missing}; add them to solvents.BORN_RADIUS "
                               f"or use born=False")
        if warn_missing:
            for m in self.solvents:
                for c in cations:
                    for a in anions:
                        if (m, (c, a)) not in self.mol_salt:
                            warnings.warn(f"no parameters for {m} - ({c}, {a}); tau = 0 is used", stacklevel=3)

    # ------------------------------------------------------------------ main result
    def ln_gamma(self, x, T):
        """
        ln of the activity coefficients of all species at true mole fractions x and T [K].
        x: array in the order of self.names, sums to 1, electroneutral.
        """
        x = np.asarray(x, dtype=float)
        z = self.z
        if x.shape != (len(self.names),):
            raise ValueError(f"x must have {len(self.names)} entries in the order {self.names}")
        if abs(x.sum() - 1) > 1e-8:
            raise ValueError(f"x must sum to 1 (sum = {x.sum()})")
        if abs(np.dot(x, z)) > 1e-10 * max(1.0, np.abs(x[len(self.solvents):]).sum()):
            raise ValueError("x is not electroneutral (sum of x_i * z_i must be 0)")
        P = params_at_T(self.names, z, T, self.mol_mol or None, self.mol_salt or None,
                        self.salt_salt or None, self.alpha_default)
        X = charge_weighted_X(x, z)
        M = mixing_rules(X, z, P)
        w = self.names.index(self.reference_solvent)
        M_s, d_s, eps_s = solvent_properties(x, z, self.names, T, self.volume_rule)
        ln_g = (lngamma_local(X, z, M) + lngamma_local_dY(X, z, M, P)
                - lngamma_local_inf(z, M, w) - lngamma_local_inf_dY(z, M, P, w)
                + lngamma_pdh(x, z, A_phi(T, eps_s, d_s), M_s))
        if self.born and len(self.solvents) > 1:      # the Born term is 0 for a single solvent
            ln_g = ln_g + lngamma_born(z, self.names, T, eps_s)
        return ln_g

    def gamma(self, x, T):
        """Activity coefficients (exp of ln_gamma)."""
        return np.exp(self.ln_gamma(x, T))

    # ------------------------------------------------------------------ molality input
    def _nu(self):
        if not self.salts:
            raise ValueError("define salts={...} when creating the model to use molalities")
        ion_names = list(self.ions)
        salt_names = list(self.salts)
        nu = np.zeros((len(ion_names), len(salt_names)))
        for j, s in enumerate(salt_names):
            for ion, n in self.salts[s].items():
                nu[ion_names.index(ion), j] = n
        return salt_names, nu

    def _w(self, w_solvents):
        if w_solvents is None:
            if len(self.solvents) > 1:
                raise ValueError("give w_solvents (salt-free mass fractions) for a mixed solvent")
            return [1.0]
        if isinstance(w_solvents, dict):
            w = [float(w_solvents.get(s, 0.0)) for s in self.solvents]
        else:
            w = [float(v) for v in w_solvents]
        if abs(sum(w) - 1) > 1e-8:
            raise ValueError(f"w_solvents must sum to 1 (sum = {sum(w)})")
        return w

    def x_from_molality(self, molalities, w_solvents=None):
        """
        True mole fractions (order self.names) from salt molalities [mol per kg of MIXED solvent]
        and salt-free mass fractions of the solvents.
        molalities: dict {salt: m}; salts not listed are 0.
        w_solvents: dict {solvent: mass fraction} or list in the order of self.solvents.
        """
        salt_names, nu = self._nu()
        m = [float(molalities.get(s, 0.0)) for s in salt_names]
        unknown = set(molalities) - set(salt_names)
        if unknown:
            raise KeyError(f"unknown salts {sorted(unknown)}; known: {salt_names}")
        return solvent_salt_x(self._w(w_solvents), self.solvents, m, nu)

    def gamma_pm(self, molalities, T, w_solvents=None):
        """
        Molality-scale mean ionic activity coefficient of every salt, as a dict {salt: value}.
        Salts with m = 0 get their trace value in the solution.
        """
        salt_names, nu = self._nu()
        x = self.x_from_molality(molalities, w_solvents)
        g = self.gamma(x, T)
        gpm = gamma_pm_molal(g, x, self.z, nu, self.names, self.molality_rule)
        return dict(zip(salt_names, gpm))

    def __repr__(self):
        return (f"ENRTL(solvents={self.solvents}, ions={self.ions}, born={self.born}, "
                f"volume_rule={self.volume_rule!r}, molality_rule={self.molality_rule!r})")
