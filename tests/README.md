# Test data and validation

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules:

| Files | Molecule and level | Origin |
|---|---|---|
| `h2o_631gd.wfn`, `benzene.wfn` | water, benzene, HF | ORCA 6.1.1, written by `orca_2aim` |
| `h2o_mp2.wfn` | water, relaxed MP2 density, 6-311++G(d,p) | Gaussian 16 |
| `gamess_bih3_sbkjc.wfn` | bismuthine, HF, SBKJC core potential | GAMESS |
| `h2co_n.wfn`, `h2co_plus.wfn`, `h2co_minus.wfn` | formaldehyde, its anion and its cation at one geometry, B3LYP/6-31+G(d) | PySCF |
| `h2co_mp2_n.wfn.gz`, `h2co_mp2_plus.wfn.gz`, `h2co_mp2_minus.wfn.gz` | the same three states, relaxed densities, MP2/6-31+G(d); compressed | Gaussian 16 |

`test_fixture_privacy.py` checks that they name no user, machine or path.

Most tests use N / N+1 / N−1 states made from `h2o_631gd.wfn` by changing occupations, for
which the sums are known (∫ f⁺ = ∫ f⁻ = ∫ f⁰ = 1, ∫ Δf = 0).
`test_formaldehyde_agrees_with_multiwfn` and `test_mp2_densities_agree_with_multiwfn` compare separately converged states with single
numbers printed by Multiwfn.

## Comparison with Multiwfn

Reference: Multiwfn 3.8(dev), update of 8 December 2024. N, N+1 and N−1 are separate
unrestricted (closed shells in ORCA: restricted) calculations at the geometry of N, singlet and
doublets if nothing else is said.

| Name | Level | Program |
|---|---|---|
| formaldehyde | B3LYP/6-31+G(d) | PySCF |
| bromomethane | B3LYP/def2-SVP | PySCF |
| pyridine, phenol, iodobenzene (28-electron core potential on I) | B3LYP/def2-SVP | ORCA 6.1.1 |
| pyridine, diffuse | B3LYP/ma-def2-SVP | ORCA 6.1.1 |
| phenoxyl radical: N doublet, N+1 singlet, N−1 singlet or triplet | B3LYP/def2-SVP | ORCA 6.1.1 |
| ferrocene | BP86/def2-SVP | ORCA 6.1.1 |
| tetraphenylporphyrin (78 atoms) | BP86/def2-SVP | ORCA 6.1.1 |
| formaldehyde and pyridine, relaxed densities | MP2 and QCISD/6-31+G(d) | Gaussian 16 |
| iodobenzene with all electrons | PBE-DKH/DKH-def2-SVP, SARC-DKH-TZVP on I | ORCA 6.1.1 |
| CeF₄, LuCl₃, UF₆ with all electrons | PBE-DKH/DKH-def2-SVP, SARC-DKH-TZVP on the metal | ORCA 6.1.1 |
| CeF₄, LuCl₃, UF₆ with core potentials | PBE/def2-TZVP | ORCA 6.1.1 |

### Fields on the grid

Multiwfn's conceptual DFT module read the grid of the plugin's exported cube (0.4 bohr spacing,
4 bohr margin) and wrote its own cubes. Largest deviation of any grid point, in a.u.:

| Molecule | f⁺ | f⁻ | f⁰ | Δf | Largest \|Δf\| |
|---|---|---|---|---|---|
| formaldehyde | 9.3e-8 | 5.9e-7 | 2.9e-7 | 6.1e-7 | 0.25 |
| bromomethane | 3.4e-7 | 3.3e-7 | 1.7e-7 | 5.0e-7 | 0.05 |
| pyridine | 4.8e-7 | 3.0e-7 | 3.9e-7 | 2.8e-7 | 0.08 |
| pyridine, quartet cation | 4.8e-7 | 1.6e-6 | 5.1e-7 | 2.0e-6 | 0.28 |
| pyridine, diffuse | 5.5e-7 | 3.1e-7 | 4.3e-7 | 2.4e-7 | 0.07 |
| phenol | 9.5e-8 | 1.4e-7 | 7.5e-8 | 1.5e-7 | 0.06 |
| iodobenzene | 7.0e-8 | 8.6e-8 | 6.7e-8 | 6.7e-8 | 0.03 |
| phenoxyl, singlet cation | 1.4e-7 | 1.8e-7 | 1.6e-7 | 5.6e-8 | 0.02 |
| phenoxyl, triplet cation | 1.4e-7 | 8.2e-7 | 2.8e-7 | 8.2e-7 | 0.30 |
| ferrocene | 3.6e-8 | 8.3e-7 | 3.6e-7 | 8.5e-7 | 0.43 |
| formaldehyde, MP2 | 2.0e-7 | 8.5e-7 | 3.1e-7 | 9.8e-7 | 0.26 |
| formaldehyde, QCISD | 1.5e-7 | 7.9e-7 | 3.0e-7 | 9.4e-7 | 0.25 |
| pyridine, MP2 | 2.2e-7 | 1.2e-6 | 4.7e-7 | 9.8e-7 | 0.20 |
| pyridine, QCISD | 3.2e-7 | 1.2e-6 | 3.9e-7 | 1.6e-6 | 0.19 |
| iodobenzene, all electrons | 9.7e-8 | 8.8e-8 | 4.4e-8 | 9.1e-8 | 0.04 |
| CeF₄, all electrons | 7.7e-7 | 1.1e-6 | 6.8e-7 | 1.0e-6 | 0.48 |
| CeF₄, core potential | 9.6e-7 | 9.1e-7 | 6.1e-7 | 1.2e-6 | 0.60 |
| LuCl₃, all electrons | 2.2e-6 | 1.4e-6 | 8.7e-7 | 1.1e-6 | 0.40 |
| LuCl₃, core potential | 1.9e-6 | 1.6e-6 | 1.7e-6 | 1.6e-6 | 0.37 |
| UF₆, all electrons | 4.1e-6 | 2.3e-7 | 2.1e-6 | 5.0e-6 | 0.44 |
| UF₆, core potential | 5.7e-7 | 2.4e-7 | 5.6e-7 | 7.1e-7 | 0.22 |

This is the rounding of the cube files (six digits; coordinates to 1e-6 bohr).

### Condensed indices

Multiwfn's integration over fuzzy (Becke) atomic spaces, three iterations as in the plugin,
once with the plugin's Bragg-Slater radii read from a file and once with its default
("modified CSD") radii. Its radial cut-off was switched off (`radcut = 0`), because the default
of 10 bohr loses 0.0006 of the f⁺ of formaldehyde. Grid: 75 × 434 points per atom, 100 × 1454 for
ferrocene. Largest deviation of any atom:

| Molecule | f⁺, same radii | f⁻, same radii | f⁺, same radii and pair rule | f⁻, same radii and pair rule | effect of the other radii |
|---|---|---|---|---|---|
| formaldehyde | 5.2e-6 | 1.6e-6 | 5.2e-6 | 1.6e-6 | 0.031 |
| bromomethane | 5.7e-6 | 2.5e-6 | 5.7e-6 | 2.5e-6 | 0.029 |
| pyridine | 3.3e-6 | 3.1e-6 | 3.3e-6 | 3.1e-6 | 0.008 |
| pyridine, quartet cation | 3.3e-6 | 2.8e-6 | 3.3e-6 | 2.8e-6 | 0.010 |
| pyridine, diffuse | 8.5e-6 | 2.7e-6 | 8.5e-6 | 2.7e-6 | 0.011 |
| phenol | 1.2e-4 | 1.0e-4 | 3.0e-6 | 3.2e-6 | 0.012 |
| phenoxyl, singlet cation | 1.2e-4 | 1.0e-4 | 5.0e-6 | 5.0e-6 | 0.012 |
| phenoxyl, triplet cation | 1.2e-4 | 1.6e-4 | 5.0e-6 | 4.3e-6 | 0.017 |
| iodobenzene | 8.0e-3 | 3.3e-3 | 4.4e-6 | 3.6e-6 | 0.006 |
| ferrocene | 2.4e-3 | 1.5e-4 | 6.5e-5 | 2.5e-6 | 0.043 |
| tetraphenylporphyrin | 2.6e-4 | 1.9e-4 | 5.7e-6 | 5.5e-6 | not compared |
| formaldehyde, MP2 | 4.6e-6 | 1.8e-6 | 4.6e-6 | 1.8e-6 | 0.029 |
| formaldehyde, QCISD | 4.9e-6 | 1.7e-6 | 4.9e-6 | 1.7e-6 | 0.030 |
| pyridine, MP2 | 1.4e-5 | 2.7e-6 | 1.4e-5 | 2.7e-6 | 0.014 |
| pyridine, QCISD | 9.9e-6 | 1.9e-6 | 9.9e-6 | 1.9e-6 | 0.011 |
| iodobenzene, all electrons | 1.5e-2 | 4.1e-3 | 1.0e-5 | 3.4e-6 | 0.005 |
| CeF₄, all electrons | 1.1e-5 | 8.5e-6 | 1.1e-5 | 8.5e-6 | – |
| CeF₄, core potential | 9.1e-6 | 3.2e-6 | 9.1e-6 | 3.2e-6 | – |
| LuCl₃, all electrons | 8.2e-6 | 3.7e-6 | 8.2e-6 | 3.7e-6 | 0.009 |
| LuCl₃, core potential | 8.6e-6 | 9.3e-7 | 8.6e-6 | 9.3e-7 | 0.009 |
| UF₆, all electrons | 6.0e-5 | 4.2e-5 | 6.0e-5 | 4.2e-5 | – |
| UF₆, core potential | 6.0e-5 | 4.4e-5 | 6.0e-5 | 4.4e-5 | – |

- **Pair rule.** Becke's size adjustment a_AB applies to every pair of atoms in the plugin, as in
  the paper (J. Chem. Phys. 88, 2547). The atomic weights that Multiwfn prints for phenol and
  iodobenzene are reproduced to 7e-9 when a_AB is zero for pairs more than about 8 bohr apart
  (between 7.3 and 8.2 bohr; found from its output). The columns "pair rule" repeat the
  integration of the plugin that way. Molecules without such unlike pairs agree without it.
- **Ferrocene.** The cell of the metal between the rings is narrow, and the default angular grid
  gives a sum of 0.9969 for f⁺. The plugin then repeats the integration with finer grids
  (0.99993). Version 0.1.7 and earlier did not: f⁺ of Fe was 0.1182 instead of 0.1208.
- **CeF₄ and UF₆.** All distances between unlike atoms are equal, and both sets of radii reach the limit
  of the size adjustment, so they give the same cells.
- **MP2 of pyridine.** The unrestricted reference of the ions is spin-contaminated, and the relaxed densities have
  natural occupations down to −0.11 and −0.25. The plugin warns and uses them unchanged, as Multiwfn does. Up to
  version 0.1.8 it refused such files.
- **Radii.** The choice of radii changes the indices by up to 0.04, far more than the numerical
  errors. Compare condensed values only within one definition.

Examples (plugin / Multiwfn with the same radii / Multiwfn with its default radii):

| Atom | f⁺ | f⁻ |
|---|---|---|
| O, formaldehyde | 0.27524 / 0.27524 / 0.30308 | 0.46750 / 0.46750 / 0.48687 |
| Br, bromomethane | 0.44096 / 0.44096 / 0.43784 | 0.74879 / 0.74879 / 0.74612 |
| I, iodobenzene | 0.16136 / 0.15341 / 0.15246 | 0.44507 / 0.44177 / 0.44083 |
| Fe, ferrocene | 0.12080 / 0.11844 / 0.07594 | 0.22115 / 0.22100 / 0.19910 |

The condensed indices of formaldehyde and bromomethane were also integrated independently with
PySCF's Becke partitioning (agreement 6e-6).

### Not compared

Hirshfeld, orbital-weighted and other Fukui functions (the plugin has none) and the
isosurface meshes (Multiwfn exports none; the density difference recalculated on the plugin's
unsmoothed 0.005 surfaces of phenol at 0.25 bohr spacing averages 0.0050 to 0.0052).
