"""Electric-field strength and azimuth scans for an apex-labelled AF triangle."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from spin_electric_field import ElectricExchange, RescaledExchange, UNITS_PER_EV, angular_field
from spin_frustration_main import kahn_spin_populations, scan_kahn_spin_populations
from spin_frustration_updated import SpinSystem

BONDS = ("01", "12", "20")
EXCHANGE = tuple(f"J{b}_cm1" for b in BONDS)
POPULATIONS = ("P0", "P1", "P2")
KB = 0.695035  # cm^-1/K
EIG_TOL = 1e-10  # cm^-1, same manifold tolerance as the original scans


@dataclass(frozen=True)
class Settings:
    j0: float = 500.0       # cm^-1
    u: float = 4.0           # eV
    length: float = 3.0      # Å
    temperature: float = 4.2
    spin: float = 0.5
    strength_max: float = 0.544331  # V/Å
    rotation_field: float = 0.5     # V/Å
    angles: tuple[float, float] = (0., 90.)
    points: int = 400

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in (self.j0, self.u, self.length)):
            raise ValueError("J0, U and bond length must be finite and positive.")
        if not all(np.isfinite(v) and v >= 0 for v in
                   (self.temperature, self.strength_max, self.rotation_field)):
            raise ValueError("Temperature and field amplitudes must be finite and nonnegative.")
        if self.spin not in (0.5, 1.) or self.points < 2:
            raise ValueError("Choose spin 0.5 or 1 and at least two samples.")
        if len(self.angles) != 2 or not np.isfinite(self.angles).all():
            raise ValueError("Supply two finite amplitude-sweep angles.")

    @property
    def hopping(self):
        return float(np.sqrt(self.j0 / UNITS_PER_EV["cm^-1"] * self.u / 4))


def make_model(cfg):
    d = cfg.length
    xyz = [(d/2, np.sqrt(3)*d/2, 0), (0, 0, 0), (d, 0, 0)]
    reference = SpinSystem.from_ring([cfg.spin]*3, [cfg.j0]*3, coordinates=xyz)
    response = RescaledExchange(cfg.u, cfg.j0 / UNITS_PER_EV["cm^-1"], hopping_scale=cfg.hopping)
    return ElectricExchange(reference, {(b.i, b.j): response for b in reference.bonds},
                            spin_unit="cm^-1")


def measure(model, cfg, amplitude, theta):
    field = angular_field(amplitude, theta)
    system, geometry = model.at_field(field)
    populations, ms, _, levels, weights = kahn_spin_populations(
        system, temperature=cfg.temperature, k_B=KB, eig_tol=EIG_TOL, return_ensemble=True)
    energy = system.energy_frustration(eig_tol=EIG_TOL)
    row = dict(E_V_A=amplitude, theta_deg=theta, Ex_V_A=field[0], Ey_V_A=field[1],
               Ez_V_A=field[2], Ms=ms, **{f"P{i}": p for i, p in populations.items()},
               F_energy=energy.global_metric, E_gs_cm1=energy.ground_energy,
               gs_degeneracy=energy.degeneracy, penalty_cm1=energy.energy_penalty)
    for bond in system.bonds:
        b = f"{bond.i}{bond.j}"
        record = geometry[bond.i, bond.j]
        gap = cfg.u - abs(record.delta)
        row.update({f"Epar{b}_V_A": record.parallel_field, f"delta{b}_eV": record.delta,
                    f"gap{b}_eV": gap, f"eta{b}": cfg.hopping / gap,
                    f"J{b}_cm1": bond.J})
    for level, (eigenenergy, weight) in enumerate(zip(levels, weights)):
        row[f"Ms_E{level}_cm1"] = eigenenergy
        row[f"Ms_weight{level}"] = weight
    return row


def sample(model, cfg, points):
    rows = [measure(model, cfg, field, theta) for field, theta in points]
    # A change in the selected ground multiplet can change the sector dimension.
    keys = dict.fromkeys(key for row in rows for key in row)
    return {key: np.array([row.get(key, np.nan) for row in rows]) for key in keys}


def equivalent_sides(theta):
    # For equal-length side bonds the squared projections agree on either Cartesian axis.
    return abs(np.sin(2*np.deg2rad(theta))) < 1e-14


def fixed_j_scan(cfg):
    """Repeat the historical J' scan in the isotropic model with J fixed at 500 cm^-1."""
    reference = SpinSystem.from_ring([cfg.spin]*3, [500.]*3)
    jp = np.linspace(400, 600, cfg.points)
    kahn = scan_kahn_spin_populations(system=reference, bond=(1, 2), j_values=jp,
                                      reference_bond=(0, 1), temperature=cfg.temperature, k_B=KB)
    energy = reference.scan_bond_coupling((1, 2), jp, frustration_definition="energy")
    return dict(J01_cm1=np.full_like(jp, 500.), J12_cm1=jp, J20_cm1=np.full_like(jp, 500.),
                Jprime_over_J=kahn.ratio_values, Ms=kahn.ms_targets,
                **{f"P{i}": p for i, p in kahn.site_populations.items()},
                F_energy=energy.global_metric, E_gs_cm1=energy.ground_energies,
                gs_degeneracy=energy.degeneracies)


def check_symmetry(model, cfg, rotation):
    """Re-diagonalize at exact offsets; the inclusive 400-point grid misses both offsets."""
    residuals = {}
    groups = {"J_cm1": EXCHANGE, "P": POPULATIONS, "F_energy": ("F_energy",)}
    for shift in (60, 180):
        shifted = sample(model, cfg, ((cfg.rotation_field, theta + shift)
                                      for theta in rotation["theta_deg"]))
        for name, keys in groups.items():
            source = keys[1:] + keys[:1] if shift == 60 else keys
            actual = np.array([shifted[key] for key in keys])
            expected = np.array([rotation[key] for key in source])
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-10)
            residuals[f"{shift}deg_{name}"] = float(np.max(np.abs(actual - expected)))
    return residuals


def validate(model, cfg, strengths, rotation):
    zero = {key: series[0] for key, series in strengths[0].items()}
    reference = SpinSystem.from_ring([cfg.spin]*3, [cfg.j0]*3)
    ref_energy = reference.energy_frustration()
    ref_p, ref_ms, _ = kahn_spin_populations(reference, temperature=cfg.temperature, k_B=KB)
    np.testing.assert_allclose([zero[k] for k in EXCHANGE], cfg.j0, rtol=0, atol=0)
    np.testing.assert_allclose([zero[k] for k in POPULATIONS], list(ref_p.values()), atol=1e-12)
    np.testing.assert_allclose([zero["F_energy"], zero["Ms"], zero["gs_degeneracy"]],
                               [ref_energy.global_metric, ref_ms, ref_energy.degeneracy], atol=1e-12)
    endpoints = []
    for theta, table in zip(cfg.angles, strengths):
        row = {key: series[-1] for key, series in table.items()}
        projections = np.cos(np.deg2rad(theta - np.array([240., 0., 120.])))
        delta = projections * cfg.length * cfg.strength_max
        np.testing.assert_allclose([row[f"delta{b}_eV"] for b in BONDS], delta, atol=1e-12)
        np.testing.assert_allclose([row[k] for k in EXCHANGE], cfg.j0 / (1 - (delta/cfg.u)**2))
        endpoint = dict(theta_deg=theta, **{k: row[k] for k in EXCHANGE})
        if "Jprime_over_J" in table:
            endpoint["Jprime_over_J"] = row["Jprime_over_J"]
        endpoints.append(endpoint)

    tables = [*strengths, rotation]
    eta = max(table[f"eta{b}"].max() for table in tables for b in BONDS)
    gap = min(table[f"gap{b}_eV"].min() for table in tables for b in BONDS)
    if gap <= 0:
        raise ValueError("Nonpositive ionic excitation energy in a scan.")
    return dict(zero_field={key: float(zero[key]) for key in
                            (*EXCHANGE, *POPULATIONS, "F_energy", "E_gs_cm1", "gs_degeneracy", "Ms")},
                strength_axis_benchmarks=endpoints, max_eta=float(eta),
                min_ionic_gap_eV=float(gap), symmetry_max_abs_errors=check_symmetry(model, cfg, rotation))


def write_csv(path, table):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(table)
        writer.writerows(zip(*table.values()))


def run(cfg, output, comparison=True):
    from triangle_field_figures import write_figures

    model = make_model(cfg)
    fields = np.linspace(0, cfg.strength_max, cfg.points)
    strengths = []
    for theta in cfg.angles:
        table = sample(model, cfg, ((amplitude, theta) for amplitude in fields))
        if equivalent_sides(theta):
            table["Jprime_over_J"] = table["J12_cm1"] / table["J01_cm1"]
        strengths.append(table)
    rotation = sample(model, cfg, ((cfg.rotation_field, theta)
                                   for theta in np.linspace(0, 360, cfg.points)))
    validation = validate(model, cfg, strengths, rotation)
    original = fixed_j_scan(cfg) if comparison else None

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in zip(("A1_strength", "A2_strength", "B_orientation"), [*strengths, rotation]):
        write_csv(output / f"{name}.csv", data)
    if original is not None:
        write_csv(output / "fixed_J_comparison.csv", original)
    metadata = dict(parameters=asdict(cfg), t_eV=cfg.hopping, kB_cm1_per_K=KB,
                    eig_tol_cm1=EIG_TOL, g_factor=2., coordinates_A=model.reference.coordinates,
                    directed_bonds=[(b.i, b.j) for b in model.reference.bonds],
                    fixed_J_comparison=comparison, validation=validation)
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_figures(cfg, model.reference.coordinates, strengths, rotation, original, output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = Settings()
    parser.add_argument("--j0", type=float, default=defaults.j0, help="zero-field exchange (cm^-1)")
    parser.add_argument("--U", dest="u", type=float, default=defaults.u, help="Coulomb repulsion (eV)")
    parser.add_argument("--length", type=float, default=defaults.length, help="bond length (angstrom)")
    parser.add_argument("--spin", type=float, choices=(.5, 1.), default=defaults.spin)
    parser.add_argument("--temperature", type=float, default=defaults.temperature, help="temperature (K)")
    parser.add_argument("--strength-max", type=float, default=defaults.strength_max, help="A endpoint (V/Å)")
    parser.add_argument("--angles", type=float, nargs=2, default=defaults.angles, help="A1 A2 azimuths (deg)")
    parser.add_argument("--rotation-field", type=float, default=defaults.rotation_field, help="B amplitude (V/Å)")
    parser.add_argument("--points", type=int, default=defaults.points, help="inclusive points per sweep")
    parser.add_argument("--no-comparison", dest="comparison", action="store_false")
    parser.add_argument("--output", type=Path, default=Path("results/triangle_field_study"))
    args = vars(parser.parse_args())
    output, comparison = args.pop("output"), args.pop("comparison")
    try:
        metadata = run(Settings(**args), output, comparison)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(metadata["validation"], indent=2))


if __name__ == "__main__":
    main()
