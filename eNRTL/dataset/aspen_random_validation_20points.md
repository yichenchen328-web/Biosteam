# Aspen versus eNRTL randomized validation dataset

Date: 2026-12-08

## 1. Purpose

This document records the complete test design and calculation method for comparing:

- the local eNRTL model in `F:\Chem Eng\Yoel research\eNRTL\code\enrtl`;
- Aspen Plus V14 ELECNRTL using the Chen & Song (2004) A-round parameters;
- the experimental electrolyte activity coefficients of Malahias & Popovych (1982).

No parameters were fitted or adjusted for this comparison.

The final machine-readable dataset is:

```text
aspen_random_validation_20points_final.csv
```

## 2. Dataset design

The dataset contains 20 points:

- 15 random sample points from the predefined Aspen/eNRTL state grids at 20.6 to 90.2 wt% methanol;
- 3 revisit points at 10.2 wt% methanol with `m = 0.1, 0.2, 2.0`;
- 2 pure-water revisit points with `m = 0.2, 0.5`.

Random seed:

```text
20261208
```

The random samples were selected without replacement. Previously audited or already-used state points were excluded from the random-sample pool.

The final IDs are `point01` through `point20`. Rows are sorted by:

1. decreasing water mass fraction, which is equivalent to increasing methanol concentration;
2. increasing KCl molality within the same solvent composition.

Therefore, `point01` and `point02` are the two pure-water points.

## 3. Feed inputs

All points use:

```text
T = 298.15 K (25 C)
P = 1 bar
Total-flow basis = mass
K+ feed = 0
Cl- feed = 0
```

The salt-free solvent mass flows sum to 1 kg/hr:

```text
H2O mass flow = 1 - w
methanol mass flow = w
KCL apparent mass flow = m * 0.0745513 kg/hr
total mass flow = 1 + m * 0.0745513 kg/hr
```

Here, `w` is the salt-free methanol mass fraction and `m` is mol KCl per kg of mixed solvent.

| Point | Role | MeOH wt% | m (mol/kg mixed solvent) | H2O (kg/hr) | Methanol (kg/hr) | KCL (kg/hr) | Total mass flow (kg/hr) |
|---|---|---:|---:|---:|---:|---:|---:|
| point01 | revisit_pure_water | 0 | 0.2 | 1 | 0 | 0.01491026 | 1.01491026 |
| point02 | revisit_pure_water | 0 | 0.5 | 1 | 0 | 0.03727565 | 1.03727565 |
| point03 | revisit_10.2 | 10.2 | 0.1 | 0.898 | 0.102 | 0.00745513 | 1.00745513 |
| point04 | revisit_10.2 | 10.2 | 0.2 | 0.898 | 0.102 | 0.01491026 | 1.01491026 |
| point05 | revisit_10.2 | 10.2 | 2 | 0.898 | 0.102 | 0.1491026 | 1.1491026 |
| point06 | random_sample | 20.6 | 0.05 | 0.794 | 0.206 | 0.003727565 | 1.003727565 |
| point07 | random_sample | 30 | 0.05 | 0.7 | 0.3 | 0.003727565 | 1.003727565 |
| point08 | random_sample | 30 | 2 | 0.7 | 0.3 | 0.1491026 | 1.1491026 |
| point09 | random_sample | 40.3 | 0.1 | 0.597 | 0.403 | 0.00745513 | 1.00745513 |
| point10 | random_sample | 40.3 | 0.2 | 0.597 | 0.403 | 0.01491026 | 1.01491026 |
| point11 | random_sample | 40.3 | 1.51 | 0.597 | 0.403 | 0.112572463 | 1.112572463 |
| point12 | random_sample | 50.6 | 0.02 | 0.494 | 0.506 | 0.001491026 | 1.001491026 |
| point13 | random_sample | 50.6 | 0.05 | 0.494 | 0.506 | 0.003727565 | 1.003727565 |
| point14 | random_sample | 50.6 | 1 | 0.494 | 0.506 | 0.0745513 | 1.0745513 |
| point15 | random_sample | 60.3 | 0.1 | 0.397 | 0.603 | 0.00745513 | 1.00745513 |
| point16 | random_sample | 70.3 | 0.2 | 0.297 | 0.703 | 0.01491026 | 1.01491026 |
| point17 | random_sample | 70.3 | 0.373 | 0.297 | 0.703 | 0.0278076349 | 1.0278076349 |
| point18 | random_sample | 80.3 | 1e-06 | 0.197 | 0.803 | 7.45513e-08 | 1.00000007455 |
| point19 | random_sample | 80.3 | 0.211 | 0.197 | 0.803 | 0.0157303243 | 1.0157303243 |
| point20 | random_sample | 90.2 | 0.01 | 0.098 | 0.902 | 0.000745513 | 1.000745513 |

## 4. Component and eNRTL model settings

```text
Component IDs:
  H2O
  CH4O (methanol)
  KCL (apparent component)
  K+
  CL-

eNRTL solvent order:
  [Water, Methanol]

eNRTL ion order:
  [K+, Cl-]

eNRTL options:
  born = True
  volume_rule = 'chen_song_2004'
  molality_rule = 'chen_song_2004'
```

Chen & Song (2004) A-round parameters:

```text
Water-methanol:
  tau_12 = 4.824 - 1329.544/T
  tau_21 = -2.626 + 828.387/T
  alpha  = 0.3

Water-KCL:
  tau = 8.067 and -4.108
  alpha = 0.2

Methanol-KCL:
  tau = 7.675 and -2.531
  alpha = 0.2
```

At `T = 298.15 K`, the water-methanol parameters are:

```text
tau_12 = 4.824 - 1329.544/298.15 = 0.364723...
tau_21 = -2.626 + 828.387/298.15 = 0.152391...
```

## 5. Composition conversion

For each point, the true species mole fractions are computed by eNRTL from `w` and `m`:

```text
x = model.x_from_molality({'KCl': m}, w_solvents=[1-w, w])
```

Thus:

```text
x_H2O + x_methanol + x_K+ + x_Cl- = 1
x_K+ = x_Cl-
```

The eNRTL species activity coefficients are then evaluated directly at that composition:

```text
gamma_i = model.gamma(x, T)
```

## 6. Aspen species data

Aspen results are the FEED liquid-phase species activity coefficients transcribed from the supplied screenshots.

For KCl, the raw Aspen gamma_pm is formed from the two ion activity coefficients:

```text
gamma_pm,raw = sqrt(gamma_K+ * gamma_Cl-) * (x_H2O + x_methanol)
```

Aspen does not directly supply the normalized experimental-reference gamma_pm, so the same reference-state correction described below is applied.

## 7. Experimental gamma_pm

Source:

- Malahias & Popovych (1982), *J. Chem. Eng. Data* 27, 105-109.
- Table II: journal p. 107 = PDF p. 3.
- Table IV: journal p. 108 = PDF p. 4.

Equation 7:

```text
-log10(gamma_pm,exp) = A1*sqrt(m) + A2*m + A3*m^1.5
```

For KCl, the ionic strength is `I = m`.

The coefficients used are taken from Table II for each methanol concentration. The 84-point main statistics include the predefined concentration grid from 0 to 90.2 wt% methanol and exclude the 100 wt% solvent.

The points at `m = 1e-6` and `m = 4e-6` are extrapolations below the paper's measured range. They are used only for reference-state normalization and are not part of the 84-point main statistics.

## 8. Reference states and gamma_pm normalization

The ions in eNRTL and Aspen use infinite dilution in water as their reference state. The experimental gamma_pm uses infinite dilution in the same mixed solvent as its reference state.

For eNRTL, define:

```text
L0(w) = 2*ln(gamma_pm,raw at m=1e-12)
        - ln(gamma_pm,raw at m=4e-12)
```

For Aspen at pure water and 10.2 wt% methanol, the exact Aspen trace points are available, so:

```text
L0_Aspen = 2*ln(gamma_pm,raw at m=1e-6)
           - ln(gamma_pm,raw at m=4e-6)
```

For the other random-sample solvent compositions, the corresponding Aspen 1e-6/4e-6 pair was not available at the time this dataset was generated. Their Aspen normalization therefore provisionally uses the eNRTL `L0(w)`. This is recorded in the `Aspen_normalization_status` column.

For either eNRTL or Aspen:

```text
gamma_pm,normalized
= exp(ln(gamma_pm,raw) - L0)
= gamma_pm,raw / exp(L0)
```

This converts the ion reference state from infinite dilution in water to infinite dilution in the same mixed solvent.

## 9. How gamma_pm is derived from species gamma

For a 1:1 salt such as KCl:

```text
gamma_pm,raw = sqrt(gamma_K+ * gamma_Cl-) * x_solvent
```

Then the reference-state correction is applied:

```text
gamma_pm,normalized = gamma_pm,raw / exp(L0)
```

A single scalar gamma_pm determines only the geometric mean of the two ion activity coefficients. Separating `gamma_K+` and `gamma_Cl-` requires an additional ion ratio, for example from the eNRTL or Aspen species-level model:

```text
r = gamma_Cl- / gamma_K+

gamma_K+  = sqrt(gamma_K+ * gamma_Cl-) / sqrt(r)
gamma_Cl- = sqrt(gamma_K+ * gamma_Cl-) * sqrt(r)
```

The ion ratio mainly reflects different Born contributions and Born radii.

## 10. Error definitions

For eNRTL:

```text
eNRTL relative error vs experiment (%)
= 100 * (gamma_pm,eNRTL / gamma_pm,exp - 1)
```

For Aspen:

```text
Aspen relative error vs experiment (%)
= 100 * (gamma_pm,Aspen / gamma_pm,exp - 1)
```

The difference requested in the dataset is:

```text
absolute_difference_between_relative_errors_pct_points
= abs(eNRTL relative error - Aspen relative error)
```

A negative error means the model is below the experimental correlation. A positive error means the model is above it.

## 11. Worked example: point20

Input:

```text
methanol = 90.2 wt%
x_H2O = 0.16184945634
x_methanol = 0.83755548927
x_K+ = 0.00029752719498
x_Cl- = 0.00029752719498
m = 0.01
```

eNRTL species results:

```text
gamma_H2O = 1.40495704033
gamma_methanol = 1.01278422867
gamma_K+ = 195.986562287
gamma_Cl- = 244.799320851
```

eNRTL normalization:

```text
gamma_pm,raw = 218.907048845
L0 = 5.67846375404
gamma_pm,normalized = 0.748400850007
```

Aspen results:

```text
gamma_K+ = 196.305
gamma_Cl- = 245.184
gamma_pm,raw = 219.256884091
L0_Aspen = 5.67846375404
gamma_pm,normalized = 0.749596869032
```

Experimental correlation:

```text
gamma_pm,exp = 0.718144766683
```

The large raw ion activity coefficients are therefore not directly comparable to the experimental gamma_pm. They differ by the mixed-solvent reference-state factor.

## 12. Final comparison results

| Point | MeOH wt% | m | Experimental gamma_pm | eNRTL gamma_pm | Aspen gamma_pm | eNRTL error vs exp (%) | Aspen error vs exp (%) | Absolute error difference (percentage points) | Aspen normalization |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| point01 | 0 | 0.2 | 0.746896971 | 0.717106896 | 0.717035807 | -3.98851 | -3.99803 | 0.00951803 | exact_from_Aspen_m1e-6_and_m4e-6 |
| point02 | 0 | 0.5 | 0.667092404 | 0.648044055 | 0.647728665 | -2.85543 | -2.90271 | 0.0472783 | exact_from_Aspen_m1e-6_and_m4e-6 |
| point03 | 10.2 | 0.1 | 0.783308536 | 0.750543518 | 0.751538567 | -4.1829 | -4.05587 | 0.127031 | exact_from_Aspen_m1e-6_and_m4e-6 |
| point04 | 10.2 | 0.2 | 0.727762498 | 0.694252298 | 0.695425522 | -4.60455 | -4.44334 | 0.16121 | exact_from_Aspen_m1e-6_and_m4e-6 |
| point05 | 10.2 | 2 | 0.589860754 | 0.525564751 | 0.527248935 | -10.9002 | -10.6147 | 0.285522 | exact_from_Aspen_m1e-6_and_m4e-6 |
| point06 | 20.6 | 0.05 | 0.827688658 | 0.784594009 | 0.786359944 | -5.20663 | -4.99327 | 0.213357 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point07 | 30 | 0.05 | 0.767543821 | 0.766619987 | 0.769162179 | -0.120362 | 0.210849 | 0.331211 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point08 | 30 | 2 | 0.485245379 | 0.413265167 | 0.417524306 | -14.8338 | -13.956 | 0.877729 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point09 | 40.3 | 0.1 | 0.666931597 | 0.678210417 | 0.682070094 | 1.69115 | 2.26987 | 0.578721 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point10 | 40.3 | 0.2 | 0.601717613 | 0.605232722 | 0.609612841 | 0.584179 | 1.31212 | 0.727936 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point11 | 40.3 | 1.51 | 0.45401337 | 0.376277673 | 0.381068095 | -17.1219 | -16.0668 | 1.05513 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point12 | 50.6 | 0.02 | 0.789049056 | 0.797164141 | 0.800059827 | 1.02846 | 1.39545 | 0.366984 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point13 | 50.6 | 0.05 | 0.707508227 | 0.717025729 | 0.720809329 | 1.34521 | 1.87999 | 0.534778 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point14 | 50.6 | 1 | 0.440656317 | 0.361455976 | 0.366453186 | -17.9733 | -16.8392 | 1.13404 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point15 | 60.3 | 0.1 | 0.584808281 | 0.608831614 | 0.61345071 | 4.1079 | 4.89775 | 0.789848 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point16 | 70.3 | 0.2 | 0.530568327 | 0.469960737 | 0.474597424 | -11.4231 | -10.5492 | 0.873909 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point17 | 70.3 | 0.373 | 0.464593573 | 0.379129224 | 0.383670649 | -18.3955 | -17.418 | 0.977505 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point18 | 80.3 | 1e-06 | 0.997125387 | 0.997225132 | 0.996969762 | 0.0100032 | -0.0156074 | 0.0256106 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point19 | 80.3 | 0.211 | 0.472091035 | 0.402871336 | 0.406527868 | -14.6624 | -13.8878 | 0.77454 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |
| point20 | 90.2 | 0.01 | 0.718144767 | 0.74840085 | 0.749596869 | 4.21309 | 4.37963 | 0.166543 | provisional_using_eNRTL_L0_pending_exact_Aspen_trace_points |

## 13. Interpretation constraints

- This is an implementation and experimental-data comparison, not a parameter-regression exercise.
- The experimental gamma_pm values at `m = 1e-6` and `4e-6` are extrapolations and are excluded from the main statistics.
- For random-sample points without exact Aspen trace pairs, the Aspen normalized gamma_pm is provisional.
- For a single salt, the mean ionic activity coefficient is the thermodynamically relevant scalar. The individual ion activity coefficients are an additional species-level decomposition.
- A large raw ion gamma and a normalized gamma_pm below 1 are not contradictory; they use different reference states.
