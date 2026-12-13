# Spin Playground

Exact diagonalization of small quantum-spin systems with Heisenberg exchange
and Dzyaloshinskii–Moriya interaction (DMI). The core supports arbitrary bond
graphs, mixed integer and half-integer local spins, ground-state frustration,
and scans of individual exchange or DMI components.

## Quick start

Run the commands from this directory with Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spin_playground
```

The default calculation is an antiferromagnetic triangle of three spin-1/2
sites with `J=1`. It reports ground-state energy `-0.75`, degeneracy `4`, and
projector and energy frustration `0.5` on each bond. Spin, the CLI's ASCII
cat, appears above the result and in `python -m spin_playground cat`.

### Run a calculation

```bash
# Mixed-spin open chain, with one coupling per bond
python -m spin_playground run --spins 1/2 1 1/2 --open-chain --couplings 1 0.8

# Apply the same DMI vector to every oriented bond and export the result
python -m spin_playground run --dmi 0 0 0.2 --json > triangle.json

python -m spin_playground --help
python -m spin_playground run --help
```

`--spins` accepts decimals and fractions. For a ring, exchange values and DMI
vectors follow the ordered bonds `(0, 1), (1, 2), ..., (N-1, 0)`. An open chain
omits the closing bond. A single exchange value or `--dmi DX DY DZ` vector
applies to every bond. Supply one exchange value per bond or repeat `--dmi`
once per bond to set them individually. Exchange defaults to `1` and DMI to
`(0, 0, 0)`. Use `--eig-tol` to set the absolute eigenvalue tolerance and
`--definition` to choose `projector`, `energy`, or both. The Python API also
supports arbitrary graphs.

For two sites, the ring convention includes both `(0, 1)` and `(1, 0)`;
use `--open-chain` for a dimer with a single bond.

### Scan a bond coupling

```bash
# Sweep exchange on the first bond and export one CSV row per sample
python -m spin_playground scan --bond 0 1 --param J --start -1 --stop 2 --points 31 --csv > exchange.csv

# Sweep Dz on the closing bond and save the model settings with the results
python -m spin_playground scan --bond 2 0 --param Dz --start 0 --stop 0.5 --json > dmi-scan.json

python -m spin_playground scan --help
```

`scan` varies `J`, `Dx`, `Dy`, or `Dz` on one ordered bond, including both
endpoints. It accepts the same model options as `run` and reports energy
frustration by default. CSV and JSON include ground-state energy, degeneracy,
aggregate frustration, and one `frustration_I_J` value per ordered bond at
each point. JSON also includes the baseline model and the eigenvalue tolerance.
Both export formats write only data to stdout. The original `python spin_cli.py`
invocation and its `--json` output are still available.

## Model and conventions

With dimensionless spin operators (`hbar=1`), the Hamiltonian is

```text
H = sum_b [J_b (S_i · S_j) + D_b · (S_i × S_j)]
```

Positive `J` is antiferromagnetic; negative `J` is ferromagnetic. Site indices
are zero-based. Each `Bond(i, j, J, D)` is ordered: reversing `(i, j)` reverses
the DMI term unless `D` is also negated. All `J` and `D` components must use the
same energy units, and eigenvalues are returned in those units.

Ground-state observables use the equal-weight mixture over the entire
numerically degenerate ground-state manifold, rather than a particular
eigenvector selected by diagonalization. Degeneracy is controlled by the absolute
energy tolerance `eig_tol` (default `1e-10` in the Hamiltonian's energy units).
Choose a tolerance appropriate to your coupling scale; tolerances must be
finite and positive.

Two frustration definitions are available:

- **Projector:** `f_b = 1 - Tr(P_b rho_GS)`, where `P_b` projects onto the local
  bond ground space. `total` is the sum over bonds; `average` and `global_metric`
  are the mean over bonds.
- **Energy:** `f_b = (<h_b> - e_min,b) / (e_max,b - e_min,b)`.
  `total` and `average` summarize these local values. `global_metric` is
  `(E_0 - sum(e_min,b)) / sum(e_max,b - e_min,b)`, which weights bonds by their
  spectral widths and can differ from `average`. A bond with zero spectral
  width has zero energy frustration.

The absolute energetic incompatibility is available separately through
`system.energy_lower_bound_gap()`: `E_0 - sum(e_min,b)`.

## Python API

```python
from spin_frustration_updated import Bond, SpinSystem

triangle = SpinSystem.from_ring(
    spins=[0.5, 0.5, 0.5],
    J=[1.0, 1.0, 1.0],
)
result = triangle.frustration_by_definition("projector")
print(result.ground_energy, result.degeneracy)
print(result.per_bond, result.average)

# An arbitrary graph with mixed spins and oriented DMI
mixed = SpinSystem(
    spins=[0.5, 1.0, 0.5],
    bonds=[
        Bond(0, 1, J=1.0, D=(0.0, 0.0, 0.2)),
        Bond(1, 2, J=0.8, D=(0.1, 0.0, 0.0)),
    ],
)
print(mixed.energy_frustration().global_metric)
```

Scan `J`, `Dx`, `Dy`, or `Dz` on one bond without changing the original system:

```python
import numpy as np

scan = triangle.scan_bond_coupling(
    bond=(0, 1),
    scan_values=np.linspace(-1.0, 2.0, 31),
    scan_param="J",
    frustration_definition="energy",
)
print(scan.ground_energies)
print(scan.global_metric)
print(scan.per_bond[(0, 1)])

dmi_scan = triangle.scan_bond_coupling(
    bond=(0, 1),
    scan_values=np.linspace(0.0, 0.5, 11),
    scan_param="Dz",
)
# scan_values also has the historical alias j_values.
print(dmi_scan.scan_param, dmi_scan.scan_values)
```

Plot a computed scan, or save it without an interactive window:

```python
from spin_frustration_main import plot_coupling_scan

fig, ax = plot_coupling_scan(
    scan=scan,
    frustration_definition="energy",
    mode="global_metric",
    savepath="frustration.png",
    show=False,
)
```

On machines without a display, use `MPLBACKEND=Agg` when running plotting
scripts. `spin_frustration_main.py` also provides spectrum/state reports,
bond-population scans, and Kahn spin-population helpers. Import its functions
to use them; running that module alone does not start a demonstration.

Kahn populations are `P_i = g <S_i^z>` within a conserved, fixed magnetization
sector. Positive-temperature averages are restricted to that sector. Use
`k_B_unit` to match the Hamiltonian's energy unit, or pass `k_B` explicitly;
the default uses reduced units (`k_B=1`). Kahn scans automatically choose a
sector at each point when `ms_target` is omitted. Their `ms_targets` array
records those choices across level crossings; the legacy scalar `ms_target`
contains the final choice. Pass an explicit `ms_target` to keep the sector fixed.

## Numerical scope

The Hilbert-space dimension is `d = product(2*s_i + 1)`. Hamiltonians and
eigensolvers are dense. With DMI the matrix is complex128 and needs about
`16*d*d` bytes; pure Heisenberg exchange is stored as a real symmetric
float64 matrix (`8*d*d` bytes). Diagonalization needs additional working
memory. Keep calculations to small systems. Coupling scans reuse the bond
terms that do not change.

When total `S_z` is conserved, the solver automatically uses magnetization
blocks and only computes eigenvectors in sectors that can contain the ground
manifold. Transverse DMI can break this symmetry, so the default automatically
falls back to the full space. Bond projectors are applied through tensor
operations without forming full-space projector matrices.

## Project files and checks

- `spin_frustration_updated.py`: spin operators, model, diagonalization,
  frustration metrics, and coupling scans.
- `spin_frustration_main.py`: plotting, state analysis, and population helpers.
- `spin_playground.py`: Spin Playground module entry point.
- `spin_cli.py`: command parsing, terminal reports, and data exports.
- `spin_test_useful_runs.py`: interactive research examples and plotting runs.
- `tests/`: automated regression tests.

Run the automated checks with the standard-library test runner:

```bash
MPLBACKEND=Agg python -m unittest discover -s tests -v
```
