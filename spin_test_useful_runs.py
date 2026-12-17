from typing import Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

from spin_electric_field import ElectricExchange, HubbardExchange, angular_field

from spin_frustration_main import (
    inspect_scan_point,
    plot_coupling_scan,
    plot_kahn_spin_population_scan,
    print_ground_state_report,
    print_spectrum_summary,
)
from spin_frustration_updated import Bond, SpinSystem

##______________________________________________________________________________###

two_site_system = SpinSystem(
    spins=[1/2, 1/2],
    bonds=[Bond(0, 1, J=100)],
)

triangle_half_spin = SpinSystem(
    spins=[1/2, 1/2, 1/2],
    #spins=[1, 1, 1],
    bonds=[
        Bond(0, 1, J=500),
        Bond(1, 2, J=600),
        Bond(2, 0, J=500),
    ],
)

square_half_spin = SpinSystem(
    spins=[1/2, 1/2, 1/2, 1/2],
    bonds=[
        Bond(0, 1, J=500),
        Bond(1, 2, J=500),
        Bond(2, 3, J=500),
        Bond(3, 0, J=500),
    ],
)

square_with_diag_half_spin = SpinSystem(
    spins=[1/2, 1/2, 1/2, 1/2],
    bonds=[
        Bond(0, 1, J=100.0),
        Bond(1, 2, J=100.0),
        Bond(2, 3, J=100.0),
        Bond(3, 0, J=100.0),
        Bond(0, 2, J=100.0),
        Bond(1, 3, J=100.0),
    ],
)

triangle_with_DM_half_spin = SpinSystem(
    spins=[1/2, 1/2, 1/2],
    bonds=[
        Bond(0, 1, J=500.0, D=(0.0, 0.0, 50)),
        Bond(1, 2, J=600.0, D=(0.0, 0.0, 50)),
        Bond(2, 0, J=500.0, D=(0.0, 0.0, 50)),
    ],
)


##______________________________________________________________________________###


# ----------------------------
# Useful execution shortcuts
# ----------------------------

def plot_triangle_field_frustration(
    *, field: float = .4, length: float = 3., U: float = 4., t: float = .1, show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Global energy frustration for an AF spin-1/2 triangle; theta is measured from 1→2."""
    if not np.isfinite(length) or length <= 0:
        raise ValueError("length must be positive and finite (angstrom).")
    # Site 0 is the apex. The base bond 1→2 defines the +x direction.
    xy = np.array([[.5, np.sqrt(3)/2], [0., 0.], [1., 0.]])
    coordinates = np.column_stack((length * xy, np.zeros(3)))
    triangle = SpinSystem.from_ring([.5]*3, [0.]*3, coordinates=coordinates)
    response = HubbardExchange(U=U, t=t)  # zero SOC, J(theta) = 4 t² g(theta) / U
    model = ElectricExchange(triangle, {(b.i, b.j): response for b in triangle.bonds},
                             spin_unit="eV")

    angles = np.arange(361)
    frustration = np.empty(angles.size)
    for k, theta in enumerate(angles):
        system, _ = model.at_field(angular_field(field, theta))
        frustration[k] = system.energy_frustration().global_metric

    fig, (geometry, ax) = plt.subplots(
        1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1, 3]}, layout="constrained"
    )
    outline = xy[[1, 2, 0, 1]]
    geometry.plot(*outline.T, color="0.35", lw=1.5)
    geometry.scatter(*xy.T, color="0.2", s=32, zorder=3)
    for site, (x, y) in enumerate(xy):
        geometry.text(x, y + (.10 if site == 0 else -.10), str(site), ha="center", va="center")
    # Draw a representative field angle from site 1, using the base as its reference.
    direction = angular_field(.78, 35)[:2]
    geometry.annotate("", xy=direction, xytext=xy[1],
                      arrowprops={"arrowstyle": "->", "color": "#b34c27", "lw": 2})
    geometry.text(*direction, r"$\mathbf{E}$", color="#b34c27", va="bottom")
    geometry.add_patch(Arc(xy[1], .58, .58, theta1=0, theta2=35, color="#b34c27"))
    geometry.text(.33, .07, r"$\theta$", color="#b34c27")
    geometry.set(aspect="equal", xlim=(-.13, 1.13), ylim=(-.2, 1.08))
    geometry.axis("off")

    ax.plot(angles, frustration, color="#146c78", lw=2)
    ax.set(xlim=(0, 360), xticks=np.arange(0, 361, 60),
           xlabel=r"Field angle $\theta$ from bond $1\to2$ (degrees)",
           ylabel=r"Global energy frustration $F^{(E)}$",
           title=f"Spin-½ Heisenberg triangle    |E| = {field:g} V/Å")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.grid(axis="y", alpha=.22)
    if show:
        plt.show()
    return fig, ax


def run_ground_state_diagnostics(system: SpinSystem = triangle_with_DM_half_spin) -> None:
    print_spectrum_summary(system, n_states=min(8, system.total_dim))
    print_ground_state_report(system)


def run_scan_point_example(
    system: SpinSystem = triangle_with_DM_half_spin,
    varied_bond: Union[int, tuple[int, int], Bond] = (0, 1),
    Jprime: float = 12.0,
) -> None:
    inspect_scan_point(system, bond=varied_bond, J=Jprime)


def run_frustration_scan_plot(system: SpinSystem = triangle_with_DM_half_spin) -> None:
    # A wider sweep makes projector vs energy differences visible for this model.
    j_values = np.linspace(400,600, 400)
    plot_coupling_scan(
        system=system,
        bond=(1, 2),
        #j_values=j_values,
        frustration_definition="energy",
       # compare_with="energy",
        mode="global_metric",
        #title="Projector vs energy-based frustration",
        x_mode="ratio",
        reference_bond=(0, 1),
        show_reference_bond_only=False,
        scan_values=j_values,
        scan_param="J",
        xlabel="J'/J",
        ylabel="Frustration",
        
    )

def run_frustration_scan_plot_scanned_only(system: SpinSystem = triangle_half_spin) -> None:
    j_values = np.linspace(1.0, 20.0, 120)
    plot_coupling_scan(
        system=system,
        bond=(0, 1),
        frustration_definition="projector",
        mode="scanned_only",
        title="Scanned bond frustration only",
        x_mode="ratio",
        reference_bond=(1, 2),
        scan_values=j_values,
        scan_param="J",
        xlabel="J'/J",
        ylabel="Frustration",
        
    )

def run_dm_scan_plot(system: SpinSystem = triangle_with_DM_half_spin) -> None:
    d_values = np.linspace(50, 1300, 1000)
    plot_coupling_scan(
        system=system,
        bond=(0, 1),
        scan_values=d_values,
        scan_param="Dz",
        frustration_definition="projector",
        compare_with="energy",
        mode="scanned_and_global",
        title="Projector vs energy frustration while scanning Dz",
    )


def run_dm_scan_plot_dx(system: SpinSystem = triangle_with_DM_half_spin) -> None:
    d_values = np.linspace(-5.0, 5.0, 120)
    plot_coupling_scan(
        system=system,
        bond=(1, 2),
        scan_values=d_values,
        scan_param="Dx",
        frustration_definition="projector",
        mode="global_metric",
        title="Global frustration metric while scanning Dx",
    )


def run_dm_ratio_scan_plot(system: SpinSystem = triangle_with_DM_half_spin) -> None:
    d_values = np.linspace(-12.0, 12.0, 160)
    plot_coupling_scan(
        system=system,
        bond=(0, 1),
        scan_values=d_values,
        scan_param="Dz",
        x_mode="ratio",
        reference_bond=(1, 2),
        frustration_definition="projector",
        mode="scanned_and_global",
        compare_with="energy",
        title="Global frustration vs D'/D",
    )


def run_kahn_population_plot(system: SpinSystem = triangle_with_DM_half_spin) -> None:
    j_values = np.linspace(400, 600, 400)
    plot_kahn_spin_population_scan(
        system=system,
        bond=(1, 2),
        j_values=j_values,
        selected_sites=[0, 1, 2],
        reference_bond=(0, 1), 
        temperature=4.2,
        g_factor=2,
        k_B_unit="cm-1",
        title="Kahn site populations vs J'/J",
        xlabel="J'/J",
        ylabel="Spin populations",
    )


def is_system_frustrated(
    system: SpinSystem,
    *,
    tol: float = 1e-10,
    return_gap: bool = False,
    return_energies: bool = False,
) -> Union[bool, tuple[bool, float], tuple[bool, float, float], tuple[bool, float, float, float]]:
    """
    Lower-bound energetic criterion:
        frustrated <=> E0 > sum_<ij> e_ij^min

    Parameters
    ----------
    system
        Spin system to classify.
    tol
        Numerical tolerance applied to the strict inequality.
    return_gap
        If True, return (is_frustrated, gap) where
        gap = E0 - sum_<ij> e_ij^min.
    return_energies
        If True, also return (ground_state_energy, expected_min_energy), where
        expected_min_energy = sum_<ij> e_ij^min.

    Returns
    -------
    bool
        By default, only the frustration flag.
    tuple
        If return_gap=True and/or return_energies=True, returns a tuple that
        starts with the frustration flag and then includes the requested values.
    """
    gs = system.ground_state_manifold(eig_tol=tol)

    expected_min_energy = 0.0
    for bond in system.bonds:
        evals = np.linalg.eigvalsh(system.local_bond_hamiltonian(bond))
        expected_min_energy += float(np.real_if_close(evals[0]))

    gap = float(gs.energy - expected_min_energy)
    if abs(gap) < tol:
        gap = 0.0

    frustrated = bool(gap > tol)

    if return_gap and return_energies:
        return frustrated, gap, float(gs.energy), float(expected_min_energy)
    if return_gap:
        return frustrated, gap
    if return_energies:
        return frustrated, float(gs.energy), float(expected_min_energy)
    return frustrated


def run_lower_bound_definition_tests() -> None:
    # Two-site dimer can realize the local bond minimum exactly.
    dimer = SpinSystem(
        spins=[1 / 2, 1 / 2],
        bonds=[Bond(0, 1, J=1.0)],
    )
    dimer_gap = dimer.energy_lower_bound_gap()
    assert abs(dimer_gap) < 1e-10, f"Expected near-zero gap, got {dimer_gap}"
    assert not dimer.is_frustrated_lower_bound(), "Dimer should not be frustrated"

    # Two disconnected AFM dimers can each be minimized simultaneously.
    disconnected_dimers = SpinSystem(
        spins=[1 / 2, 1 / 2, 1 / 2, 1 / 2],
        bonds=[
            Bond(0, 1, J=1.0),
            Bond(2, 3, J=1.0),
        ],
    )
    disconnected_gap = disconnected_dimers.energy_lower_bound_gap()
    assert abs(disconnected_gap) < 1e-10, (
        f"Expected near-zero gap for disconnected dimers, got {disconnected_gap}"
    )
    assert not disconnected_dimers.is_frustrated_lower_bound(), (
        "Disconnected dimers should not be frustrated"
    )

    # AFM triangle cannot minimize all pairwise bonds at once.
    afm_triangle = SpinSystem(
        spins=[1 / 2, 1 / 2, 1 / 2],
        bonds=[
            Bond(0, 1, J=1.0),
            Bond(1, 2, J=1.0),
            Bond(2, 0, J=1.0),
        ],
    )
    triangle_gap = afm_triangle.energy_lower_bound_gap()
    assert triangle_gap > 1e-6, f"Expected positive frustration gap, got {triangle_gap}"
    assert afm_triangle.is_frustrated_lower_bound(), "AFM triangle should be frustrated"

    print("Lower-bound frustration tests passed.")


if __name__ == "__main__":

    #run_ground_state_diagnostics()
   # run_scan_point_example()
    plot_triangle_field_frustration()
    #run_dm_scan_plot()
    #run_dm_scan_plot_dx()
    #run_dm_ratio_scan_plot()
   # run_kahn_population_plot()
   #run_lower_bound_definition_tests()
    #print(is_system_frustrated(triangle_half_spin, return_gap=True, return_energies=True)) 
    #pass
    print("testrun complete.")
