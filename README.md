# Fukui Function Analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703824.svg)](https://doi.org/10.5281/zenodo.25703824)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![CI](https://github.com/HiroYokoyama/moleditpy_fukui_analyzer/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_fukui_analyzer/actions/workflows/test.yml)
[![GitHub Release](https://img.shields.io/github/v/release/HiroYokoyama/moleditpy_fukui_analyzer)](https://github.com/HiroYokoyama/moleditpy_fukui_analyzer/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_fukui_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_fukui_analyzer/releases)
[![Python](https://img.shields.io/badge/python->=3.9-blue)](https://www.python.org/)
![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)

A [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor) plugin for real-space
Fukui function (f⁺, f⁻, f⁰) and dual descriptor (Δf) analysis from quantum-chemical
wavefunction files (`.wfn` or `.wfx`).

![Dual descriptor isosurface of formaldehyde: positive (blue) and negative (red) lobes](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_fukui_analyzer/main/img/fukui_3d.png)

*Formaldehyde (H₂CO): dual descriptor Δf(r) positive (blue) and negative (red) isosurface lobes rendered in 3D.*

## Features

- Evaluates finite-difference Fukui functions on a 3D Cartesian grid in atomic units:
  - Nucleophilic attack: f⁺(r) = ρ_{N+1}(r) − ρ_N(r)
  - Electrophilic attack: f⁻(r) = ρ_N(r) − ρ_{N−1}(r)
  - Radical attack: f⁰(r) = ½ [ρ_{N+1}(r) − ρ_{N−1}(r)]
  - Dual descriptor: Δf(r) = f⁺(r) − f⁻(r) = ρ_{N+1}(r) − 2ρ_N(r) + ρ_{N−1}(r)
- Condensed atomic Fukui indices (f_A⁺, f_A⁻, f_A⁰, Δf_A) integrated via Becke
  fuzzy atomic partitioning, with CSV export
- Dual-sign 3D PyVista isosurfaces overlaid directly on the MoleditPy 3D view, with customizable
  isovalue, positive/negative colors, smoothing, and opacity
- Geometry verification between N, N+1, and N−1 wavefunctions (within 0.005 bohr)
- Background multi-threaded calculation with progress and cancellation
- Project save/restore and host 3D redraw tracking

## Usage

1. Run single-point calculations at the **same molecular geometry** for the neutral (N) state and
   the anion (N+1) and/or cation (N−1) states, writing `.wfn` or `.wfx` files.
2. Open **Analysis ▸ Wavefunction ▸ Fukui Function Analyzer...** in MoleditPy.
3. Load the neutral (N) wavefunction and at least one of N+1 (anion) or N−1 (cation).
4. Adjust grid spacing and margin if needed, then click **Calculate**.
5. Switch between f⁺, f⁻, f⁰, and Dual descriptor (Δf), adjust the isovalue,
   colors, and opacity, or export the condensed atomic Fukui table as CSV.

## Requirements

- MoleditPy 5.0 or later
- numpy, pyvista, PySide6, rdkit (all provided by MoleditPy)

## Development

Run the tests with:

```bash
python run_tests.py
```

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING), and [LICENSING.md](LICENSING.md).

## Verification

Compared with Multiwfn 3.8(dev), update of 8 December 2024, on wavefunctions from ORCA 6.1.1
and PySCF: formaldehyde, bromomethane, pyridine, phenol, phenoxyl radical, iodobenzene
(effective core potential and all electrons), ferrocene, tetraphenylporphyrin, MP2 and QCISD densities
of formaldehyde and pyridine, and CeF₄, LuCl₃ and UF₆.
f⁺, f⁻, f⁰ and Δf on the same grid differ by at most 5 × 10⁻⁶ a.u. The condensed indices differ by
up to 0.015 (iodine in iodobenzene) with the same atomic radii, because Multiwfn leaves out the
size adjustment between atoms more than about 8 bohr apart; with that rule they agree to
7 × 10⁻⁵ (ferrocene, UF₆) and 1.4 × 10⁻⁵ (all others). The default radii differ too, which changes the
indices by up to 0.04. See [tests/README.md](tests/README.md) for the table and the test data.
