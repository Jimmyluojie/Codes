# Electric-field-dependent frustration in the AF triangle

For three spin-½ sites, either axial field lowers the normalized global energy frustration from 0.500000. A field along the base concentrates the positive spin population on the apex. A perpendicular field reverses the apex polarization and leaves equal positive populations on the two base sites. At 0.5 V/Å the energy index varies by only 0.00143 over a rotation, while the site carrying the largest polarization changes every 60°. [Run settings and numerical checks](triangle_field_study/run.json)

## Field and bond conventions

Site 0 is the apex, site 1 is bottom left, and site 2 is bottom right. The directed bonds 01, 12 and 20 have azimuths 240°, 0° and 120°. The arrows on the bonds show the direction of the displacement used in each Cartesian dot product. The field azimuth increases counterclockwise from 1→2. The curved arc in B illustrates one orientation of the continuous rotation. [Vector PDF](triangle_field_study/triangle_geometry.pdf)

![Triangle geometry, directed bonds and electric fields for A1, A2 and an illustrative azimuth in B](triangle_field_study/triangle_geometry.png)

In the table, $c=\cos\theta$, $s=\sin\theta$, and $q=\sqrt{3}/2$. The signed projections are $E_\parallel=\mathbf E\cdot\hat{\mathbf r}_{ij}$, in V/Å. Multiplying by $d=3$ Å gives the numerical charge-transfer shifts $\Delta_{ij}$ in eV. Each CSV gives both quantities for every sampled field.

| Run | Amplitude and azimuth | $(E_x,E_y,E_z)$ in V/Å | $(E_{\parallel,01},E_{\parallel,12},E_{\parallel,20})$ in V/Å |
|---|---|---|---|
| A1 | 0–0.544331 V/Å, 0° | $(E_0,0,0)$ | $E_0(-1/2,1,-1/2)$ |
| A2 | 0–0.544331 V/Å, 90° | $(0,E_0,0)$ | $E_0(-q,0,q)$ |
| B | 0.5 V/Å, 0–360° | $0.5(c,s,0)$ | $0.5(-c/2-qs,c,-c/2+qs)$ |

All three runs used 400 equally spaced points including both endpoints. The isosceles cuts use $J=J_{01}=J_{20}$ and $J'=J_{12}$. B evaluates all three bonds independently. For example, an additional evaluation at the schematic's 25° azimuth gives $(552.096,565.297,500.535)$ cm⁻¹.

## Hamiltonian and observables

The field rescales isotropic exchange with $J_{ij}=J_0/[1-(\Delta_{ij}/U)^2]$. Here $J_0=500$ cm⁻¹, $U=4$ eV, and converting $J_0$ to eV before evaluating $t=\sqrt{J_0 U/4}$ gives **0.2489821263 eV**. DMI, anisotropic exchange and the magnetic field are zero. Spin energies are in cm⁻¹. With $k_B=0.695035$ cm⁻¹/K, the thermal energy at 4.2 K is 2.919147 cm⁻¹.

The existing Kahn observable gives three signed site populations $P_i=2\langle S_i^z\rangle$. At each field the routine selects the largest ground-multiplet $M_S$ and forms the canonical average within that sector. For this spin-½ run, $M_S=+1/2$ throughout and the populations sum to one. The reported curves retain their individual site labels.

The existing energy criterion uses $F^{(E)}=(E_{\rm GS}-\sum_b e_{\min,b})/\sum_b(e_{\max,b}-e_{\min,b})$. Each field point uses the new local bond spectra and the complete ground-state manifold. This index has no temperature parameter. The figures give the ground-state value beside the Kahn populations at 4.2 K.

## Field strength

| Field | $(J_{01},J_{12},J_{20})$ in cm⁻¹ | $J'/J$ | $(P_0,P_1,P_2)$ | $F^{(E)}$ | Energy penalty (cm⁻¹) |
|---|---|---:|---|---:|---:|
| Zero field | (500, 500, 500) | 1 | (⅓, ⅓, ⅓) | 0.500000 | 750.000 |
| A1, 0.544331 V/Å | (521.739, 600.000, 521.739) | 1.150000 | (1.000, 0.000, 0.000) | 0.476190 | 782.609 |
| A2, 0.544331 V/Å | (571.429, 500.000, 571.429) | 0.875000 | (−0.333, 0.667, 0.667) | 0.478261 | 785.714 |

The two lowest doublets coincide at zero field. Their splitting on an isosceles cut is $|J'-J|$. It reaches 78.261 cm⁻¹ along the base and 71.429 cm⁻¹ perpendicular to it, both much larger than $k_BT$. Along the base, the lowest doublet has the base spins in a singlet and the apex carries the sector magnetization. In the perpendicular field, the base spins form a triplet coupled antiferromagnetically to the apex. The exported sector weights show how thermal mixing smooths the crossover near zero field. [Strength populations](triangle_field_study/A_kahn.pdf)

The normalized energy index falls in both sweeps even as the absolute energy penalty **increases**. The summed local spectral widths grow faster than the penalty. A measured reduction in this normalized index therefore coexists with an increasing energy cost in cm⁻¹. [Energy index](triangle_field_study/A_energy.pdf) · [Exchanges](triangle_field_study/A_exchange.pdf) · [Exchange ratio](triangle_field_study/A_ratio.pdf)

## Rotation and field reversal

At 0.5 V/Å the global energy index spans **0.480349345 to 0.481781169** on the 400-point grid. Its minima lie along a bond and its maxima halfway between successive bond axes, perpendicular to a bond. An additional evaluation at exactly 30° gives 0.481781377. The inclusive grid has a spacing of 360°/399 and misses 30°. The small variation is visible on the expanded radial scale of the energy polar plot. The Kahn polar plot labels its radial origin so negative spin populations can be read at the applied field angle. [Energy versus angle](triangle_field_study/B_energy.pdf) · [Energy polar plot](triangle_field_study/B_energy_polar.pdf) · [Populations versus angle](triangle_field_study/B_kahn.pdf) · [Population polar plot](triangle_field_study/B_kahn_polar.pdf) · [Three exchanges](triangle_field_study/B_exchange.pdf)

Each of the 400 angles was independently reevaluated at exact shifts of 60° and 180°. After 60°, the energy index repeats, the ordered exchanges become $(J_{12},J_{20},J_{01})$, and the site populations become $(P_1,P_2,P_0)$. Thus the set of populations is 60° periodic. A fixed site's population recovers under 180° field reversal, as do the three individually labelled bonds.

| Maximum absolute residual | 60° with indicated permutation | 180° with fixed labels |
|---|---:|---:|
| Exchange (cm⁻¹) | 1.14 × 10⁻¹³ | 2.27 × 10⁻¹³ |
| Kahn population | 5.94 × 10⁻¹⁵ | 6.43 × 10⁻¹⁵ |
| Energy index | 2.22 × 10⁻¹⁶ | 2.78 × 10⁻¹⁶ |

## Comparison with the fixed-$J$ scan

The original sweep varied $J_{12}$ from 400 to 600 cm⁻¹ with both side bonds at 500 cm⁻¹. DMI is zero in this comparison. For a common ratio $J'/J$, the two Hamiltonians differ by an overall exchange scale. The normalized ground-state energy index agrees. The Kahn populations depend on the doublet splitting in units of $k_BT$ and show a small measurable difference near unity. For example, matching the ratio exactly at 0.99 gives $P_0=-0.132572$ on A2 ($E_0=0.1539601$ V/Å) and $P_0=-0.129604$ at fixed $J$. Both have $F^{(E)}=0.498327759$. These values were calculated at the matched ratio, independently of the plotting grids. [Comparison plot](triangle_field_study/fixed_J_comparison.pdf) · [Fixed-$J$ data](triangle_field_study/fixed_J_comparison.csv)

## Degeneracy and validity

The zero-field Hamiltonian reproduces the existing equilateral result, $E_{\rm GS}=-375$ cm⁻¹ with degeneracy four. The two ground states in the selected $M_S=+1/2$ block each have statistical weight ½ to the reported precision. A regression test rotates the four-dimensional manifold by a complex unitary and separately rotates the two lowest sector eigenvectors. The per-bond energy indices, global index and all three populations reproduce the same results. The population test covers both 0 K and 4.2 K. The test suite also checks the analytic spin-½ spectrum at scalene orientations and the spin-1 equilateral singlet. [Study validation tests](../tests/test_triangle_field_study.py)

An independent spin-½ spectral check reproduced the global energy index across all 1,200 field points within $2.3\times10^{-16}$. Repeating the three 400-point scans with site spin 1 gave a singlet ground state throughout the requested range. All three Kahn populations vanished to numerical precision and the global energy index stayed at ⅓ within $2.8\times10^{-16}$.

The maximum $\eta=|t|/(U-|\Delta|)$ is 0.105189 in A1, 0.096289 in A2 and 0.099593 in B. The overall maximum is on bond 12 at the A1 endpoint. The smallest ionic excitation energy anywhere in the scans is **2.367007 eV**. Both charge-transfer directions stay positive. A1 crosses the model's existing perturbation warning threshold of 0.1 near its upper end. The gap check establishes positivity, while the warning identifies where the expansion is least controlled. [Validation output](triangle_field_study/run.json)

## Numerical files and reproduction

Each study CSV includes the field components, the parallel field, signed charge-transfer shift, minimum ionic gap and $\eta$ for each directed bond, all three exchanges, sector eigenenergies and probabilities in ascending energy order, site populations, global ground energy, degeneracy, energy penalty and normalized frustration. The ratio column appears on the isosceles strength cuts. Each PDF figure has a 300 dpi PNG with the same basename. [A1 data](triangle_field_study/A1_strength.csv) · [A2 data](triangle_field_study/A2_strength.csv) · [B data](triangle_field_study/B_orientation.csv)

Run the following from the repository root with its Python dependencies installed.

```sh
MPLBACKEND=Agg python triangle_field_study.py
MPLBACKEND=Agg python -m pytest -q
```

The study uses `SpinSystem.from_ring` and its ordered `Bond` objects, `angular_field`, `ElectricExchange.at_field`, `RescaledExchange`, the existing exact diagonalization of magnetization blocks, `kahn_spin_populations` and `SpinSystem.energy_frustration`. The comparison uses `scan_kahn_spin_populations` and `SpinSystem.scan_bond_coupling`. The figures reuse `_apply_publication_style`. The Kahn helper can now optionally return the sector energies and weights already used in its population calculation. [Study and CLI](../triangle_field_study.py) · [Figures](../triangle_field_figures.py) · [Kahn helper](../spin_frustration_main.py)
