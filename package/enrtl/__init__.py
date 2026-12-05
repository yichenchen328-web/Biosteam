"""
eNRTL activity coefficient model for aqueous and mixed-solvent electrolyte systems.

    from enrtl import ENRTL, parameters as lit

    model = ENRTL(solvents=['Water'], ions={'Na+': 1, 'Cl-': -1},
                  parameters=lit.CHEN_SONG_2004_WATER, salts={'NaCl': {'Na+': 1, 'Cl-': 1}})
    model.gamma_pm({'NaCl': 1.0}, T=298.15)          # {'NaCl': 0.64...}

References: Chen & Song (2004) AIChE J. 50, 1928; Chen (1986) Fluid Phase Equilib. 27, 457;
Bollas, Chen & Barton (2008) AIChE J. 54, 1608.
"""
from .model import ENRTL, split_parameters
from . import parameters
from .solvents import SOLVENTS, BORN_RADIUS

__all__ = ['ENRTL', 'split_parameters', 'parameters', 'SOLVENTS', 'BORN_RADIUS']
