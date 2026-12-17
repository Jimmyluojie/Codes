"""Run and plot the cyclic spin-1/2 triangle's fixed-geometry electric response."""
import argparse
from pathlib import Path
from typing import Any, Mapping, Union

import numpy as np

from spin_electric_field import equilateral_triangle, triangle_scan


def write_figures(scan: Mapping[str, Any], path: Union[str, Path]) -> None:
    """One PDF page per observable, with angle/intensity cuts and component heatmaps."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    angles, fields = scan["angles_deg"], scan["fields_v_per_angstrom"]
    axes_xyz = ["x", "y", "z"]
    bonds = [f"{i+1}→{j+1}" for i, j in scan["oriented_bonds"]]
    unit = scan["spin_unit"]
    observables = [
        ("exchange", f"Exchange ({unit})", bonds),
        ("delta", "Site-energy difference (eV)", bonds),
        ("spectrum", f"Energy spectrum ({unit})", [f"Level {i}" for i in range(1, 9)]),
        ("ground_energy", f"Ground-state energy ({unit})", [""]),
        ("degeneracy", "Ground-state degeneracy", [""]),
        ("splitting", f"Lowest doublet splitting ({unit})", [""]),
        ("frustration", "Global energy frustration", [""]),
        ("local_frustration", "Local energy frustration", bonds),
        ("penalty", f"Frustration energy penalty ({unit})", [""]),
        ("heis_frustration", "Heisenberg global energy frustration", [""]),
        ("heis_local_frustration", "Heisenberg local energy frustration", bonds),
        ("heis_penalty", f"Heisenberg energy penalty ({unit})", [""]),
        ("singlet", "Pair singlet population", bonds),
        ("triplet", "Pair triplet population", bonds),
        ("chirality", "Bond vector chirality", [f"{b} {a}" for b in bonds for a in axes_xyz]),
        ("cyclic_chirality", "Cyclic vector chirality", axes_xyz),
    ]
    with PdfPages(path) as pdf:
        for key, label, channels in observables:
            values = scan[key].reshape(len(fields), len(angles), len(channels))
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            for n, channel in enumerate(channels):
                axes[0].plot(angles, values[-1, :, n], label=channel)
                axes[1].plot(fields, values[:, 0, n], marker=".", label=channel)
            axes[0].set(xlabel="Azimuth (degrees)", ylabel=label, title=f"E = {fields[-1]:g} V/Å")
            axes[1].set(xlabel="Field intensity (V/Å)", ylabel=label, title=f"Azimuth = {angles[0]:g}°")
            if len(channels) > 1:
                axes[1].legend(fontsize=8, ncol=2)
            pdf.savefig(fig)
            plt.close(fig)
            if min(len(fields), len(angles)) < 2:
                continue
            cols = min(3, len(channels))
            rows = (len(channels) + cols - 1) // cols
            fig, panels = plt.subplots(rows, cols, squeeze=False, figsize=(4*cols+1, 3*rows+1),
                                       layout="constrained")
            fig.suptitle(label)
            for n, ax in enumerate(panels.flat):
                if n >= len(channels):
                    ax.remove()
                    continue
                mesh = ax.pcolormesh(angles, fields, values[:, :, n], shading="nearest",
                                     vmin=values.min(), vmax=values.max(), rasterized=True)
                ax.set(title=channels[n], xlabel="Azimuth (degrees)", ylabel="Field (V/Å)")
                fig.colorbar(mesh, ax=ax)
            pdf.savefig(fig)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=float, default=.4, help="maximum field, V/angstrom")
    parser.add_argument("--field-points", type=int, default=9, help="1 selects just --field")
    parser.add_argument("--angle-points", type=int, default=73, help="inclusive 0 to 360 degrees")
    parser.add_argument("--length", type=float, default=3., help="bond length, angstrom")
    parser.add_argument("--U", type=float, default=4., help="Hubbard repulsion, eV")
    parser.add_argument("--t", type=float, default=.1, help="scalar hopping, eV")
    parser.add_argument("--soc", nargs=3, type=float, default=(0., 0., 0.),
                        help="same oriented SOC hopping vector on each cyclic link, eV")
    parser.add_argument("--eig-tol", type=float, default=1e-10, help="degeneracy tolerance, eV")
    parser.add_argument("--output", type=Path, default=Path("electric_triangle"), help="output prefix")
    args = parser.parse_args()
    if args.angle_points < 2 or args.field_points < 1:
        parser.error("Use at least two angles and one intensity.")
    fields = np.linspace(0, args.field, args.field_points) if args.field_points > 1 and args.field else [args.field]
    model = equilateral_triangle(args.length, args.U, args.t, args.soc)
    data = triangle_scan(model, np.linspace(0, 360, args.angle_points), fields, eig_tol=args.eig_tol)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(str(args.output)+".npz", **data, length_angstrom=args.length, U_ev=args.U,
                        t_ev=args.t, soc_ev=args.soc, eig_tol=args.eig_tol)
    write_figures(data, str(args.output)+".pdf")


if __name__ == "__main__":
    main()
