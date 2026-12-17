"""Static electric fields in the fixed-geometry, site-energy-only approximation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import warnings

import numpy as np

from spin_frustration_updated import Bond, GroundStateManifold, SpinSystem, _validate_tolerance

# Number of spin energy units per eV (1 eV = e joules).
UNITS_PER_EV = {"eV": 1., "meV": 1000., "cm^-1": 8065.54393735,
                "Hartree": 1 / 27.211386245981, "J": 1.602176634e-19}


def _vector(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite Cartesian triple.")
    return vector


def angular_field(magnitude: float, azimuth_deg: float, polar_deg: float = 90.) -> np.ndarray:
    """Field in V/angstrom. Azimuth runs from +x toward +y, polar from +z."""
    if not np.isfinite([magnitude, azimuth_deg, polar_deg]).all() or magnitude < 0:
        raise ValueError("Field magnitude must be nonnegative and angles finite.")
    az, polar = np.deg2rad([azimuth_deg, polar_deg])
    z = 0. if polar_deg == 90. else np.cos(polar)
    return magnitude * np.array([np.sin(polar)*np.cos(az), np.sin(polar)*np.sin(az), z])


@dataclass(frozen=True)
class RescaledExchange:
    """Selected zero-field portion of a phenomenological bond, in eV."""
    U: float
    J0: float
    D0: tuple = (0., 0., 0.)
    hopping_scale: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "D0", tuple(_vector(self.D0, "responsive D0")))


@dataclass(frozen=True)
class HubbardExchange:
    """Real hopping t and oriented SOC hopping lambda in eV."""
    U: float
    t: float
    soc: tuple = (0., 0., 0.)

    def __post_init__(self) -> None:
        object.__setattr__(self, "soc", tuple(_vector(self.soc, "SOC hopping")))


@dataclass(frozen=True)
class BondField:
    displacement: tuple       # angstrom
    length: float             # angstrom
    parallel_field: float     # signed E dot d_hat, V/angstrom
    delta: float              # signed e E dot d, eV
    factor: float             # factor for the responsive part; one for fixed bonds


class ElectricExchange:
    """Evaluate every field from one reference SpinSystem.

    RescaledExchange uses the reference bond as the complete zero-field bond.
    HubbardExchange uses it as the field-independent background and adds the
    microscopic contribution even at zero field. Unlisted bonds are fixed.
    """
    def __init__(self, reference: SpinSystem,
                 responses: Mapping[tuple[int, int], RescaledExchange | HubbardExchange],
                 *, spin_unit: str, warning_ratio: float = .1) -> None:
        if reference.coordinates is None:
            raise ValueError("The reference SpinSystem must have coordinates in angstrom.")
        if spin_unit not in UNITS_PER_EV:
            raise ValueError(f"Choose a spin_unit from {tuple(UNITS_PER_EV)}.")
        if not np.isfinite(warning_ratio) or warning_ratio <= 0:
            raise ValueError("warning_ratio must be finite and positive.")
        self.reference = reference
        self.spin_unit = spin_unit
        self.warning_ratio = warning_ratio
        self.responses = MappingProxyType(dict(responses))
        keys = {(b.i, b.j) for b in reference.bonds}
        if self.responses.keys() - keys:
            raise ValueError("Response keys must match oriented reference bonds.")
        for (i, j), response in self.responses.items():
            if not isinstance(response, (RescaledExchange, HubbardExchange)):
                raise TypeError("Expected RescaledExchange or HubbardExchange.")
            if not np.isfinite(response.U) or response.U <= 0:
                raise ValueError("U must be finite and positive (eV).")
            if isinstance(response, HubbardExchange):
                if (reference.spins[i], reference.spins[j]) != (.5, .5):
                    raise ValueError("The single-orbital microscopic model requires spin-1/2 endpoints.")
                if not np.isfinite(response.t):
                    raise ValueError("t must be finite.")
            else:
                if not np.isfinite(response.J0):
                    raise ValueError("Responsive J0 must be finite.")
                if response.hopping_scale is None:
                    warnings.warn(f"Bond {(i,j)}: hopping_scale unspecified; perturbative validity unknown.",
                                  UserWarning, stacklevel=2)
                elif not np.isfinite(response.hopping_scale) or response.hopping_scale < 0:
                    raise ValueError("hopping_scale must be finite and nonnegative.")

    def at_field(self, field: Sequence[float]) -> tuple[SpinSystem, dict[tuple[int, int], BondField]]:
        """Return a fresh SpinSystem and per-bond geometry/projection records."""
        field = _vector(field, "Field (V/angstrom)")
        conversion = UNITS_PER_EV[self.spin_unit]
        records, bonds = {}, []
        for bond in self.reference.bonds:
            key = (bond.i, bond.j)
            d = self.reference.bond_vector(bond)
            length = float(np.linalg.norm(d))
            if length == 0:
                raise ValueError(f"Bond {key} has zero length.")
            delta = float(field @ d)
            factor = 1.
            response = self.responses.get(key)
            if response is not None:
                gap = response.U - abs(delta)
                if gap <= 0:
                    raise ValueError(f"Bond {key}: |Delta| >= U; charge-gap expansion is invalid.")
                relative = abs(delta) / response.U
                # Use the actual positive gap near resonance; avoid subtracting two squares.
                factor = response.U / gap / (1. + relative)
                if isinstance(response, HubbardExchange):
                    t = response.t
                    soc = np.asarray(response.soc, dtype=float)
                    hopping = np.hypot(t, np.linalg.norm(soc))
                    a = 2. * factor / response.U
                    bond = replace(bond, J=bond.J + conversion * 2*a*(t*t - soc @ soc),
                                   D=np.asarray(bond.D) + conversion * 4*a*t*soc,
                                   gamma=np.asarray(bond.gamma) + conversion * 4*a*np.outer(soc, soc))
                else:
                    hopping = response.hopping_scale
                    # g-1 in product form retains the leading weak-field correction.
                    increment = conversion * relative**2 * factor
                    bond = replace(bond, J=bond.J + increment * response.J0,
                                   D=np.asarray(bond.D) + increment * np.asarray(response.D0))
                if hopping is not None and hopping / gap >= self.warning_ratio:
                    warnings.warn(f"Bond {key}: hopping/(U-|Delta|)={hopping/gap:.3g} "
                                  f"reaches the perturbation warning threshold {self.warning_ratio:g}.",
                                  UserWarning, stacklevel=2)
            records[key] = BondField(tuple(d), length, delta/length, delta, factor)
            bonds.append(bond)
        return SpinSystem(self.reference.spins, bonds, coordinates=self.reference.coordinates), records


def equilateral_triangle(
    length: float = 3., U: float = 4., t: float = .1,
    soc: Sequence[float] | np.ndarray = (0., 0., 0.),
) -> ElectricExchange:
    """Cyclic 1->2->3->1 half-filled Hubbard triangle with spin energies in eV."""
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Bond length must be finite and positive.")
    coords = [(0., 0., 0.), (length, 0., 0.), (.5*length, .5*np.sqrt(3)*length, 0.)]
    bonds = [Bond(0, 1, 0.), Bond(1, 2, 0.), Bond(2, 0, 0.)]
    background = SpinSystem([.5]*3, bonds, coordinates=coords)
    return ElectricExchange(background, {(b.i, b.j): HubbardExchange(U, t, soc) for b in bonds},
                            spin_unit="eV")


def triangle_observables(system: SpinSystem, *, eig_tol: float = 1e-10) -> dict[str, Any]:
    """Observe the cyclic spin-1/2 triangle in its equal-weight ground manifold.

    Splitting is E[2]-E[0] in ascending order, the separation of the two
    lowest Kramers pairs. The Heisenberg contribution uses the same states.
    Bond arrays follow the input bond order; chirality components are x,y,z.
    """
    from spin_frustration_main import diagonalize_system

    eig_tol = _validate_tolerance(eig_tol, "eig_tol")
    edges = [(b.i, b.j) for b in system.bonds]
    if system.spins != (.5, .5, .5) or set(edges) not in (
        {(0, 1), (1, 2), (2, 0)}, {(1, 0), (2, 1), (0, 2)}
    ):
        raise ValueError("Triangle observables require three spin-1/2 sites and three cyclic bonds.")
    energies, vectors = diagonalize_system(system)
    ground = vectors[energies - energies[0] < eig_tol]
    gs = GroundStateManifold(energies[0], ground, len(ground))
    full = system._energy_frustration_from_ground_state(gs, eig_tol)
    correlations, chirality = [], []
    for bond in system.bonds:
        means = []
        for op in system._pair_generators(bond.i, bond.j):
            means.append(np.mean([
                np.vdot(v, system.space.apply_two_site_operator(v, op, bond.i, bond.j)).real
                for v in ground
            ]))
        correlations.append(means[0])
        chirality.append(means[1:])
    exchange = np.asarray([b.J for b in system.bonds])
    heis = system._energy_frustration_from_ground_state(gs, eig_tol, heisenberg_only=True)
    singlet = .25 - np.asarray(correlations)
    return dict(exchange=exchange, spectrum=energies, ground_energy=gs.energy,
                degeneracy=gs.degeneracy, splitting=energies[2]-energies[0],
                frustration=full.global_metric, local_frustration=list(full.per_bond.values()),
                penalty=full.energy_penalty, heis_frustration=heis.global_metric,
                heis_local_frustration=list(heis.per_bond.values()), heis_penalty=heis.energy_penalty,
                singlet=singlet, triplet=1.-singlet, chirality=chirality,
                cyclic_chirality=np.sum(chirality, axis=0))


def triangle_scan(
    model: ElectricExchange, angles: Sequence[float] | np.ndarray,
    intensities: Sequence[float] | np.ndarray, *, eig_tol: float = 1e-10,
) -> dict[str, np.ndarray | str]:
    """Rectangular in-plane scan. Leading data axes are intensity, then angle."""
    angles, intensities = (np.array(v, dtype=float, copy=True) for v in (angles, intensities))
    for axis in (angles, intensities):
        if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
            raise ValueError("Scan axes must be nonempty finite one-dimensional arrays.")
    data = {}
    for i, intensity in enumerate(intensities):
        for j, angle in enumerate(angles):
            system, geometry = model.at_field(angular_field(intensity, angle))
            values = triangle_observables(system, eig_tol=eig_tol)
            values["delta"] = [rec.delta for rec in geometry.values()]
            for name, value in values.items():
                if name not in data:
                    data[name] = np.empty((len(intensities), len(angles)) + np.shape(value),
                                          dtype=np.asarray(value).dtype)
                data[name][i, j] = value
    return dict(angles_deg=angles, fields_v_per_angstrom=intensities, spin_unit=model.spin_unit,
                oriented_bonds=np.array([(b.i, b.j) for b in model.reference.bonds]), **data)
