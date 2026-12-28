# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules (water
and benzene) made with ORCA 6.1.1:

| Files | Origin |
|---|---|
| `*.wfn` | written by `orca_2aim` from the converged orbitals |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify real-space integral sum rules ($\int f^+ = 1$, $\int f^- = 1$,
$\int f^0 = 1$, $\int \Delta f = 0$) and Becke condensed atomic Fukui sum rules on
constructed $N / N+1 / N-1$ wavefunctions from `h2o_631gd.wfn`, as well as geometry
validation and dual-sign isosurfaces. None of them needs or contains output of Multiwfn.

## Verification summary

For `h2o_631gd.wfn` with unit-electron $N+1$ and $N-1$ states (`spacing = 0.25 bohr`,
`margin = 5.0 bohr`, version 0.0.1):

| Quantity | Real-space integral | Sum of Becke condensed $f_A$ | Exact |
|---|---|---|---|
| $f^+$ | 0.999624 | 0.999624 | 1.0 |
| $f^-$ | 1.000145 | 1.000145 | 1.0 |
| $f^0$ | 0.999884 | 0.999884 | 1.0 |
| $\Delta f$ | −0.000520 | −0.000520 | 0.0 |
