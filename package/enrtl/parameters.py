"""
Literature parameter sets, in the input format of ENRTL(parameters=...).

One dict holds all three kinds of pairs; the shape of the key says which kind it is:

    ('Water', 'Methanol')                    molecule - molecule
        value: (tau_12, tau_21, alpha)       tau_12 = molecule 1 around molecule 2
    ('Water', ('K+', 'Cl-'))                 molecule - salt (ion pair, cation first)
        value: (tau_m_ca, tau_ca_m, alpha)
    (('Na+', 'Cl-'), ('K+', 'Cl-'))          salt - salt with a common ion
        value: (tau_12, tau_21, alpha)

Every tau may be a number or a tau spec: ('ab', a, b) for tau = a + b/T, or
('cg', dG/(R theta), dH/(R theta), dCp/R) for the Clarke-Glew form of Chen (1986).
Pairs that are not given get tau = 0 (no interaction information!).

Combine sets with combine(A, B, ...). Later sets win when a key appears twice.
"""

# Chen & Song (2004) AIChE J. 50, 1928, Table 1 (from Aspen Properties), alpha = 0.3
WATER_METHANOL = {
    ('Water', 'Methanol'): (('ab', 4.824, -1329.544), ('ab', -2.626, 828.387), 0.3),
}

# Chen & Song (2004) Table 2 (journal p. 1935): water - salt, 25 C, fitted to Robinson & Stokes, alpha = 0.2
CHEN_SONG_2004_WATER = {
    ('Water', ('K+', 'Cl-')): (8.067, -4.108, 0.2),
    ('Water', ('Na+', 'Cl-')): (8.886, -4.549, 0.2),
    ('Water', ('Li+', 'Cl-')): (10.031, -5.154, 0.2),
    ('Water', ('H+', 'Cl-')): (10.090, -5.212, 0.2),
}

# Chen & Song (2004) Table 3 (journal p. 1936): methanol as ONE molecule, 25 C, fitted to
# Akerlof (1930) infinite-dilution data, reference state = infinite dilution in water, alpha = 0.2.
# Known limit: poor at finite concentration in mixed solvents (issues.md, model limits).
CHEN_SONG_2004_METHANOL = {
    ('Methanol', ('K+', 'Cl-')): (7.675, -2.531, 0.2),
    ('Methanol', ('Na+', 'Cl-')): (8.500, -3.546, 0.2),
    ('Methanol', ('Li+', 'Cl-')): (9.659, -4.661, 0.2),
    ('Methanol', ('H+', 'Cl-')): (9.713, -5.019, 0.2),
}

# Chen (1986) Fluid Phase Equilib. 27, 457, Table 1 (journal p. 461): water - salt with
# temperature dependence, Clarke-Glew form, numbers as printed (dG/R theta, dH/R theta, dCp/R), alpha = 0.2
CHEN_1986_WATER = {
    ('Water', ('Na+', 'Cl-')): (('cg', 8.898, 1.349, 2.954), ('cg', -4.551, -0.180, -3.042), 0.2),
    ('Water', ('Na+', 'SO4-2')): (('cg', 7.934, 5.324, 34.312), ('cg', -3.863, -1.553, -18.214), 0.2),
}


def combine(*parameter_sets):
    """Merge several parameter dicts into one (later sets win for repeated keys)."""
    out = {}
    for s in parameter_sets:
        out.update(s)
    return out
