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
The portrait and reports use color in an interactive terminal. Set `NO_COLOR=1`
for plain text.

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
use `--open-chain` for a dimer with a single bond. For example,
`python -m spin_playground run --spins 1/2 1/2 --open-chain --couplings 1`
gives a singlet–triplet gap of 1. The periodic two-link model with the same
exchange on each link has a gap of 2. Equal DMI vectors on its oppositely
ordered links cancel.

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

The bond population is the overlap with the ground space of the complete
local bond Hamiltonian. For an AF Heisenberg spin-1/2 pair it gives the
singlet population. With DMI the local ground space can mix pair-spin
sectors. To measure a specific pair spin, use its total-spin projector.

In `plot_frustration_vs_d_over_j`, the plotted coordinates and returned
`ratios` are dimensionless. The returned `scan.scan_values` and `d_values`
contain the DMI component in the same energy units as the bond couplings.

The square examples in `spin_test_useful_runs.py` use spin-1/2 sites and
uniform AF exchange around the four-site ring. The second square also has
both AF diagonals. A Toulouse-type threshold requires its own signed bond
list and specification of the swept bond.

## Static electric fields

### Frustration at 4.2 K in the apex-labelled triangle

Run the two strength sweeps and the in-plane rotation with the study defaults.

```bash
MPLBACKEND=Agg python triangle_field_study.py
MPLBACKEND=Agg python triangle_field_study.py --spin 1 --output results/triangle_spin1
```

Site 0 is the apex. The base bond 1→2 defines +x, and the azimuth increases
counterclockwise. The default A1 and A2 cuts use 0° and 90° through
0.544331 V/Å. B rotates from 0° through 360° at 0.5 V/Å. Each sweep has
400 inclusive points. The `--j0` (cm⁻¹), `--U` (eV) and `--length` (Å)
options set the exchange model. The program derives the hopping from
`J0 = 4 t²/U`. Spin 1 uses the same prescribed exchange rescaling as a
phenomenological spin Hamiltonian. See `python triangle_field_study.py --help`
for temperature, field, angle and sampling options. Use a distinct output
directory for each parameter set.

The CSVs contain the three signed field projections, exchanges, charge gaps,
and perturbative ratios. They also give the Kahn site populations, the
selected sector's eigenenergies and Boltzmann weights, and the ground-manifold
energy frustration. The optional fixed-`J` comparison repeats the original
400–600 cm⁻¹ scan with the side bonds at 500 cm⁻¹. Use `--no-comparison` to
skip it. Each figure is exported as PDF and 300 dpi PNG.
[Default results and figures](results/triangle_field_report.md)

### Cyclic spin-1/2 response with optional SOC

Run the spin-1/2 equilateral triangle example from this directory:

```bash
python electric_triangle_scan.py --field 0.4 --length 3 --U 4 --t 0.1 --output results/electric_triangle
```

This evaluates 73 angles from 0 to 360° and nine intensities from 0 to
0.4 V/Å. The PDF contains an angular cut at the largest field, an intensity
cut at the first angle, and component-resolved heatmaps. The NPZ contains
the underlying arrays, axes, ordered bonds, units, and model parameters.
Use `--field-points 1` for one angular scan and `--angle-points` for its
resolution. For axial SOC hopping add `--soc 0 0 0.02` (eV) and choose a
different output prefix. The example uses the same oriented hopping on all
three cyclic links. These parameters illustrate the model.

### Geometry and exchange

Coordinates are Cartesian in Å. On an ordered bond, `bond_vector(b)` is
$r_j-r_i$. The parallel field is $E\cdot\hat d$ in V/Å. The signed
site-energy difference in eV is numerically $E\cdot d$ with these units.
`angular_field(magnitude, azimuth_deg, polar_deg=90)` measures azimuth from
+x toward +y and polar angle from +z. A Cartesian triple can be passed
directly to `at_field`. Each evaluation starts from the reference system.

The field enters only through the two virtual charge-transfer energies
$U-\Delta$ and $U+\Delta$. Geometry, $U$, scalar hopping $t$, and SOC
hopping $\lambda$ are fixed. The resulting factor is
$g=[1-(\Delta/U)^2]^{-1}$. Opposite field directions therefore produce
the same spin Hamiltonian. This approximation excludes orbital relaxation
and field-induced changes to hopping, SOC, or direct exchange.

| Response attached to an ordered bond | Meaning of the reference bond | Field evaluation |
| --- | --- | --- |
| `RescaledExchange(U, J0, D0, hopping_scale)` | Complete zero-field spin exchange | Add $(g-1)J_0$ and $(g-1)D_0$ to its coefficients. Only the explicitly supplied portion responds. Existing symmetric exchange stays fixed. |
| `HubbardExchange(U, t, soc)` | Field-independent background, such as direct exchange | Add the full second-order microscopic exchange, including its zero-field value. Use a zero background for a pure Hubbard bond. |
| No response entry | Complete fixed bond | Keep all spin coefficients fixed. |

For example, the following dimer has a total zero-field coupling of 7 meV.
Its Hubbard-derived contribution is 10 meV and its fixed background is
−3 meV. At $E_x=1$ V/Å the coupling becomes $10(4/3)-3$ meV.

```python
from spin_frustration_updated import Bond, SpinSystem
from spin_electric_field import ElectricExchange, RescaledExchange

base = SpinSystem([0.5, 0.5], [Bond(0, 1, 7.)], coordinates=[(0, 0, 0), (2, 0, 0)])
model = ElectricExchange(base, {(0, 1): RescaledExchange(U=4., J0=.010, hopping_scale=.1)},
                         spin_unit="meV")
system, projections = model.at_field((1., 0., 0.))
print(system.bonds[0].J, projections[0, 1].delta)
```

Microscopic quantities and responsive zero-field coefficients are entered in
eV. `spin_unit` explicitly sets the units of the reference bonds and output
Hamiltonian (`eV`, `meV`, `cm^-1`, `Hartree`, or `J` for joules).
Choose `eig_tol` in that same unit, small enough to resolve the splitting
under study. The square-root hopping norm $\sqrt{t^2+|\lambda|^2}$ is
compared with $U-|\Delta|$. A ratio of 0.1 triggers a warning by default.
This configurable threshold is a diagnostic for second-order perturbation
theory. A closed or inverted charge gap raises an error. For phenomenological
bonds, supply an independently justified hopping scale to enable this check.

### SOC convention and observables

Microscopic bonds assume half filling with one orbital and one spin-1/2 per
endpoint. Phenomenological bonds support the local spins accepted by the spin
solver. With hopping $-c_i^\dagger(tI+i\lambda\cdot\sigma)c_j+
\mathrm{h.c.}$, write $A=2g/U$. The coefficients used are
$J=2A(t^2-|\lambda|^2)$, $D=4At\lambda$, and
$\Gamma=4A\lambda\lambda^T$. The spin term is
$J S_i\cdot S_j+D\cdot(S_i\times S_j)+S_i^T\Gamma S_j$.
The trace is retained in $\Gamma$ with this choice of $J$. Reversing a
microscopic link conjugate-transposes its hopping, reversing $\lambda$ and
$D$ while preserving the symmetric tensor. Spin spectra omit the
spin-independent electronic energy offset, including its field dependence.
They are energies of the effective magnetic Hamiltonian.

`triangle_scan(model, angles, intensities)` uses the full spectrum at each
point. With time-reversal symmetry the splitting is $E_2-E_0$ in zero-based
ascending order, the separation of the two lowest Kramers pairs. The reported
degeneracy counts every state within `eig_tol` of the minimum. All ground
observables use the equal-weight density matrix on that manifold, including
at the zero-field fourfold degeneracy of the AF Heisenberg triangle.

Pair populations measure total pair spin even with SOC:
$p_S=1/4-\langle S_i\cdot S_j\rangle$ and $p_T=1-p_S$.
Vector chirality is $\langle S_i\times S_j\rangle$; cyclic chirality is the
unscaled sum over the three oriented links. The NPZ arrays start with
(intensity, angle); bond observables then use input bond order, and chirality
ends with Cartesian component order (x, y, z).

`system.energy_frustration()` uses the complete bond terms.
`system.energy_frustration(heisenberg_only=True)` evaluates just the $J$
terms **in the same complete ground manifold**. In each case `energy_penalty`
is the measured energy minus the sum of the corresponding bond minima.
The normalized global metric divides by the sum of bond spectral widths.
Local metrics divide each bond penalty by that bond's own width.

For a positive-exchange Heisenberg triangle let $Q=\sum J_b$ and
$R^2=\tfrac12\sum_{\rm cyclic}(J_b-J_{b+1})^2$. The expected energies are
$-Q/4\pm R/2$ (two doublets) and $Q/4$ (quartet). The unnormalized penalty
is $(Q-R)/2$. The implemented global metric is $(Q-R)/(2Q)$, which equals
$1/2$ at zero field for equal bonds. Dividing by the absolute ideal energy
$3Q/4$ instead gives $2(1-R/Q)/3$. Both normalizations are checked against
the analytical result in the electric-field regression tests.

## Numerical scope

The Hilbert-space dimension is `d = product(2*s_i + 1)`. Hamiltonians and
eigensolvers are dense. With DMI, or with a symmetric-exchange entry that
multiplies a single `S^y`, the matrix is complex128 and needs about
`16*d*d` bytes. Heisenberg exchange, including the real gamma components
`xx`, `yy`, `zz`, `xz`, and `zx`, is stored as a real symmetric float64
matrix (`8*d*d` bytes). Diagonalization needs additional working
memory. Keep calculations to small systems. Coupling scans reuse the bond
terms that do not change. Systems with the same local spins share the
two-site operator caches.

When total `S_z` is conserved, the solver automatically uses magnetization
blocks. Large sectors are screened by their lowest energies before computing
ground-state vectors. Any nonzero net transverse DMI or non-axial symmetric exchange on a magnetic pair
selects the full-space solver, independently of the energy units or the
degeneracy tolerance. Forcing blocks at a nonconserving scan point raises a
`ValueError`. Bond projectors are applied through tensor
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
