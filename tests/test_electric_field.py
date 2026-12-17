"""Geometry, Hubbard projection and independent spectral checks for static fields."""
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from spin_electric_field import (
    ElectricExchange, HubbardExchange, RescaledExchange, angular_field,
    equilateral_triangle, triangle_observables, triangle_scan,
)
from spin_frustration_updated import Bond, SpinSystem


class FieldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bond = Bond(0, 1, -3., (0., 0., 2.))
        self.base = SpinSystem([.5, 1], [self.bond], coordinates=[[1, 2, 3], [3, 2, 3]])
        self.response = RescaledExchange(4., .01, (0., 0., .001), .1)
        self.model = ElectricExchange(self.base, {(0, 1): self.response}, spin_unit="meV")

    def test_selective_scaling_and_immutable_reference(self) -> None:
        original = self.base.hamiltonian().copy()
        for field in ([0, 0, 0], [0, 1, 0]):
            system, geometry = self.model.at_field(field)
            self.assertEqual(system.bonds, self.base.bonds)
            assert_allclose(system.hamiltonian(), original, atol=0)
            self.assertEqual(geometry[0, 1].parallel_field, 0.)
        system, geometry = self.model.at_field([1, 0, 0])
        self.assertAlmostEqual(system.bonds[0].J, -3 + 10/3)
        assert_allclose(system.bonds[0].D, [0, 0, 2+1/3])
        self.assertEqual(geometry[0, 1].length, 2)
        self.assertEqual(geometry[0, 1].delta, 2)
        self.assertEqual(self.base.bonds, (self.bond,))
        assert_allclose(self.base.hamiltonian(), original, atol=0)

    def test_geometry_and_reversals(self) -> None:
        expected, geom = self.model.at_field([1., 0, 0])
        for shift in (0, 10.):
            reversed_system = SpinSystem(self.base.spins, [Bond(1, 0, -3., (0, 0, -2.))],
                                         coordinates=np.asarray(self.base.coordinates)+shift)
            response = replace(self.response, D0=(0, 0, -.001))
            model = ElectricExchange(reversed_system, {(1, 0): response}, spin_unit="meV")
            for sign in (-1, 1):
                got, projected = model.at_field([sign, 0, 0])
                assert_allclose(got.hamiltonian(), expected.hamiltonian())
                self.assertEqual(projected[1, 0].delta, -sign * geom[0, 1].delta)
                assert_allclose(projected[1, 0].displacement, [-2., 0, 0])
        assert_allclose(angular_field(2., 90.), [0, 2., 0], atol=1e-14)
        assert_allclose(angular_field(2., 12., 0.), [0, 0, 2.], atol=1e-14)

    def test_heterogeneous_inactive_bond(self) -> None:
        system = SpinSystem([.5, 1, 1.5], [self.bond, Bond(2, 1, -7)],
                            coordinates=[(0, 0, 0), (1, 0, 0), (1, 3, 0)])
        field_model = ElectricExchange(system, {(0, 1): self.response}, spin_unit="meV")
        result, record = field_model.at_field([.3, .7, .1])
        self.assertEqual(result.bonds[1], system.bonds[1])
        self.assertEqual(record[2, 1].length, 3.)
        self.assertAlmostEqual(record[2, 1].parallel_field, -.7)
        self.assertEqual(result.bond_length(result.bonds[0]), 1.)

    def test_validity_boundaries(self) -> None:
        for x in (-2., 2., 3.):
            with self.assertRaisesRegex(ValueError, "charge-gap"):
                self.model.at_field([x, 0, 0])
        with self.assertWarnsRegex(UserWarning, "hopping/"):
            self.model.at_field([1.9, 0, 0])
        with self.assertRaisesRegex(ValueError, "spin-1/2"):
            ElectricExchange(self.base, {(0, 1): HubbardExchange(4., .1)}, spin_unit="eV")


def electronic_effective_dimer(t: float, soc: np.ndarray, U: float, delta: float) -> np.ndarray:
    """-P Hhop Q diag(1/E_doublon) Q Hhop P in the ordered spin product basis."""
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1, -1])
    hopping = t*np.eye(2) + 1j*(soc[0]*sx + soc[1]*sy + soc[2]*sz)
    # Fock orbital order is (i up, i down, j up, j down).
    single = [5, 9, 6, 10]
    double = [3, 12]
    amplitudes = np.zeros((2, 4), dtype=complex)
    for col, state in enumerate(single):
        for a in range(2):
            for b in range(2):
                for dest, src, coefficient in ((a, 2+b, -hopping[a,b]),
                                               (2+b, a, -hopping[a,b].conjugate())):
                    if state & (1 << dest) or not state & (1 << src):
                        continue
                    interim = state ^ (1 << src)
                    parity = bin(state & ((1 << src)-1)).count("1")
                    parity += bin(interim & ((1 << dest)-1)).count("1")
                    row = double.index(interim | (1 << dest))
                    amplitudes[row, col] += (-1)**parity * coefficient
    return -amplitudes.conj().T @ np.diag([1/(U-delta), 1/(U+delta)]) @ amplitudes


class HubbardTests(unittest.TestCase):
    def test_microscopic_hopping_convention_and_tensor(self) -> None:
        soc = np.array([.04, -.03, .02])
        coords = [[0, 0, 0], [1, 0, 0]]
        for delta in (0., .6, -.6):
            expected = electronic_effective_dimer(.1, soc, 3., delta)
            expected -= np.trace(expected)*np.eye(4)/4
            for i, j, sign in ((0, 1, 1), (1, 0, -1)):
                base = SpinSystem([.5, .5], [Bond(i, j, 0)], coordinates=coords)
                model = ElectricExchange(base, {(i,j): HubbardExchange(3., .1, sign*soc)}, spin_unit="eV")
                system, _ = model.at_field([delta, 0, 0])
                assert_allclose(system.hamiltonian(), expected, atol=1e-16)
                assert_allclose(system.hamiltonian(), system.hamiltonian().conj().T, atol=1e-16)
                self.assertGreater(np.trace(system.bonds[0].gamma), 0.)
                self.assertFalse(system.commutes_with_total_sz())
                with self.assertRaisesRegex(ValueError, "does not commute"):
                    system.ground_state_manifold(use_ms_blocks=True)

    def test_tensor_symmetry_and_existing_scans(self) -> None:
        for gamma, axial in ((np.diag([.2,.2,.1]), True),
                             (np.diag([.2,.1,.1]), False),
                             ([[0,.1,0],[.1,0,0],[0,0,0]], False)):
            s = SpinSystem([.5,1], [Bond(0,1,.3, gamma=gamma)], coordinates=[[0,0,0],[0,0,1]])
            self.assertEqual(s.commutes_with_total_sz(), axial)
            assert_allclose(s.ground_state_manifold().energy, np.linalg.eigvalsh(s.hamiltonian())[0])
            self.assertEqual(s.with_bond_coupling(0, .7).coordinates, s.coordinates)
            for parameter, vector in (("J", (0,0,0)), ("Dx", (.7,0,0)), ("Dy", (0,.7,0)), ("Dz", (0,0,.7))):
                scan = s.scan_bond_coupling(0, [.7], scan_param=parameter)
                p = SpinSystem(s.spins, [Bond(0,1,.7 if parameter=="J" else .3, vector, gamma)])
                assert_allclose(scan.ground_energies, [np.linalg.eigvalsh(p.hamiltonian())[0]])
                assert_allclose(scan.global_metric, p.frustration().global_metric, atol=1e-14)


class TriangleTests(unittest.TestCase):
    def test_triangle_benchmarks_and_periodicity(self) -> None:
        model = equilateral_triangle()
        reference = SpinSystem.from_ring([.5]*3, [4*.1**2/4]*3)
        zero, _ = model.at_field([0,0,0])
        assert_allclose(zero.hamiltonian(), reference.hamiltonian(), atol=1e-17)
        data = triangle_scan(model, [17,77,197], [0,.5])
        for row, intensity in enumerate([0,.5]):
            for col, theta in enumerate([17,77,197]):
                delta = intensity*3*np.cos(np.deg2rad(theta-np.array([0,120,240])))
                assert_allclose(data["delta"][row,col], delta, atol=1e-14)
                self.assertAlmostEqual(data["delta"][row,col].sum(), 0.)
                j = data["exchange"][row,col]
                total = j.sum()
                R = np.linalg.norm(j-np.roll(j,1))/np.sqrt(2)
                expected = [-total/4-R/2]*2 + [-total/4+R/2]*2 + [total/4]*4
                assert_allclose(data["spectrum"][row,col], expected, atol=1e-14)
                self.assertAlmostEqual(data["splitting"][row,col], R)
                self.assertAlmostEqual(data["penalty"][row,col], (total-R)/2)
                self.assertAlmostEqual(data["frustration"][row,col], (total-R)/(2*total))
                self.assertAlmostEqual(data["penalty"][row,col]/(.75*total), 2/3*(1-R/total))
                self.assertEqual(data["degeneracy"][row,col], 2 if intensity else 4)
            for name in ("ground_energy", "frustration", "splitting", "penalty", "degeneracy"):
                assert_allclose(data[name][row], data[name][row,0], atol=1e-14)
        assert_allclose(data["singlet"]+data["triplet"], 1.)
        assert_allclose(data["singlet"][0], .5, atol=1e-14)
        assert_allclose(data["chirality"], 0., atol=1e-14)

    def test_soc_observables_and_component_frustration(self) -> None:
        model = equilateral_triangle(soc=(0,0,.02))
        system, _ = model.at_field(angular_field(.3, 20))
        obs = triangle_observables(system)
        gs = system.ground_state_manifold(use_ms_blocks=False)
        self.assertEqual(obs["degeneracy"], gs.degeneracy)
        assert_allclose(obs["ground_energy"], gs.energy)
        self.assertEqual(gs.degeneracy, 2)
        self.assertGreater(abs(obs["cyclic_chirality"][2]), .1)
        assert_allclose(obs["cyclic_chirality"], np.sum(obs["chirality"], axis=0))
        assert_allclose(obs["frustration"], system.energy_frustration(use_ms_blocks=False).global_metric)
        assert_allclose(obs["penalty"], system.energy_lower_bound_gap(use_ms_blocks=False))
        j = obs["exchange"]
        assert_allclose(obs["heis_penalty"], j @ (1-obs["singlet"]))
        assert_allclose(obs["heis_frustration"], obs["heis_penalty"]/j.sum())
        assert_allclose(obs["heis_local_frustration"], 1-obs["singlet"])
        self.assertNotAlmostEqual(obs["heis_frustration"], obs["frustration"])


class BackgroundTests(unittest.TestCase):
    def test_soc_scaling_above_anisotropic_background(self) -> None:
        coords = [[0,0,0],[1,0,0]]
        background = Bond(0, 1, -2., (.1,.2,.3), np.diag([.2,.3,.4]))
        base = SpinSystem([.5,.5], [background], coordinates=coords)
        hopping_vector = np.array([.01,.02,.03])
        response = HubbardExchange(4., .1, hopping_vector)
        model = ElectricExchange(base, {(0,1): response}, spin_unit="meV")
        hopping_vector[:] = 0  # Caller-owned input cannot change the reference model.
        zero, _ = model.at_field([0,0,0])
        tilted, geometry = model.at_field([2,0,0])
        for attr in ("J", "D", "gamma"):
            fixed = np.asarray(getattr(background, attr))
            expected = (np.asarray(getattr(zero.bonds[0], attr)) - fixed) * geometry[0,1].factor
            assert_allclose(np.asarray(getattr(tilted.bonds[0], attr)) - fixed, expected)
        self.assertNotEqual(zero.bonds[0].gamma, background.gamma)
        component = tilted.energy_frustration(heisenberg_only=True)
        self.assertAlmostEqual(component.ground_energy, tilted.ground_state_manifold().energy)
        self.assertGreaterEqual(component.energy_penalty, -1e-13)
