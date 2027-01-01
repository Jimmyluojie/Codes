"""Physical identities and regression checks for the exact-diagonalization core."""

import unittest
from itertools import permutations

import numpy as np
from numpy.testing import assert_allclose

from spin_frustration_updated import Bond, SpinHilbertSpace, SpinSystem, spin_matrices


def product_operator(space: SpinHilbertSpace, operators: dict[int, np.ndarray]) -> np.ndarray:
    """Independent reference in the natural product basis."""
    result = np.ones((1, 1), dtype=complex)
    for site, dim in enumerate(space.dims):
        result = np.kron(result, operators.get(site, np.eye(dim)))
    return result


def reference_hamiltonian(system: SpinSystem) -> np.ndarray:
    result = np.zeros((system.total_dim, system.total_dim), dtype=complex)
    for bond in system.bonds:
        left = spin_matrices(system.spins[bond.i])[1:]
        right = spin_matrices(system.spins[bond.j])[1:]
        for a in range(3):
            result += bond.J * product_operator(system.space, {bond.i: left[a], bond.j: right[a]})
        for d, a, b in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            result += bond.D[d] * (
                product_operator(system.space, {bond.i: left[a], bond.j: right[b]})
                - product_operator(system.space, {bond.i: left[b], bond.j: right[a]})
            )
        for a in range(3):
            for b in range(3):
                result += bond.gamma[a][b] * product_operator(
                    system.space, {bond.i: left[a], bond.j: right[b]}
                )
    return result


class SpinOperatorTests(unittest.TestCase):
    def test_su2_algebra_and_casimir(self) -> None:
        for spin in (0, .5, 1, 1.5, 2):
            with self.subTest(spin=spin):
                identity, sx, sy, sz = spin_matrices(spin)
                assert_allclose(sx @ sy - sy @ sx, 1j * sz, atol=1e-14)
                assert_allclose(sx @ sx + sy @ sy + sz @ sz, spin * (spin + 1) * identity, atol=1e-14)
                for matrix in (sx, sy, sz):
                    self.assertEqual(matrix.shape, identity.shape)
                    assert_allclose(matrix, matrix.conj().T)

    def test_spin_validation_and_canonicalization(self) -> None:
        for spin in (-.5, .500001, 1.1, np.nan, np.inf):
            with self.subTest(spin=spin), self.assertRaises(ValueError):
                spin_matrices(spin)
        space = SpinHilbertSpace([.5 + 1e-12])
        self.assertEqual(space.spins, (.5,))
        self.assertEqual(space.dims, (2,))
        for matrix in spin_matrices(.5 + 1e-12):
            self.assertEqual(matrix.shape, (2, 2))

    def test_identity_for_every_ordered_mixed_spin_pair(self) -> None:
        space = SpinHilbertSpace([.5, 1, 1.5])
        psi = np.arange(space.total_dim) + 1j * np.arange(space.total_dim)[::-1]
        for i, j in permutations(range(space.n_sites), 2):
            with self.subTest(pair=(i, j)):
                identity = np.eye(space.dims[i] * space.dims[j])
                assert_allclose(space.apply_two_site_operator(psi, identity, i, j), psi)

    def test_application_and_embedding_match_product_reference(self) -> None:
        space = SpinHilbertSpace([.5, 1, 1.5])
        rng = np.random.default_rng(17)
        psi = rng.normal(size=space.total_dim) + 1j * rng.normal(size=space.total_dim)
        for i, j in permutations(range(space.n_sites), 2):
            with self.subTest(pair=(i, j)):
                left = rng.normal(size=(space.dims[i], space.dims[i]))
                right = 1j * rng.normal(size=(space.dims[j], space.dims[j]))
                local = np.kron(left, right)
                expected = product_operator(space, {i: left, j: right})
                assert_allclose(space.embed_two_site_operator(local, i, j), expected)
                assert_allclose(space.apply_two_site_operator(psi, local, i, j), np.einsum("ij,j->i", expected, psi), atol=1e-13)

    def test_invalid_sites_axes_and_shapes(self) -> None:
        space = SpinHilbertSpace([.5, 1])
        for site in (-1, 2):
            with self.assertRaises(IndexError):
                space.site_operator(site, "x")
        with self.assertRaises(TypeError):
            space.site_operator(.5, "x")
        with self.assertRaises(ValueError):
            space.site_operator(0, "q")
        with self.assertRaises(ValueError):
            space.apply_two_site_operator(np.ones(6), np.eye(4), 0, 1)
        with self.assertRaises(ValueError):
            space.embed_two_site_operator(np.eye(4), 0, 1)
        with self.assertRaises(ValueError):
            space.apply_two_site_operator(np.ones(5), np.eye(6), 0, 1)


class HamiltonianTests(unittest.TestCase):
    def test_mixed_spin_dmi_hamiltonian_matches_reference(self) -> None:
        system = SpinSystem([.5, 1, 1.5], [
            Bond(2, 0, .7, (.2, -.3, .1)),
            Bond(1, 2, -.4, (-.5, .1, .8)),
            Bond(0, 1, 1.2),
        ])
        expected = reference_hamiltonian(system)
        assert_allclose(system.hamiltonian(), expected, atol=1e-14)
        assert_allclose(system.hamiltonian(), system.hamiltonian().conj().T, atol=1e-14)
        rng = np.random.default_rng(23)
        psi = rng.normal(size=system.total_dim) + 1j * rng.normal(size=system.total_dim)
        bond_sum = sum(system.bond_energy_expectation_in_state(psi, b) for b in system.bonds)
        energy = (np.vdot(psi, np.einsum("ij,j->i", expected, psi)) / np.vdot(psi, psi)).real
        self.assertAlmostEqual(bond_sum, energy)

    def test_systems_with_the_same_spins_share_pair_generators(self) -> None:
        first = SpinSystem([.5, 1], [Bond(0, 1, .4)])
        second = SpinSystem([.5, 1], [Bond(0, 1, -.2, (0., 0., .1))])
        self.assertIs(first.space, second.space)
        generators = first._pair_generators(0, 1)
        self.assertIs(generators, second._pair_generators(0, 1))
        assert_allclose(first.hamiltonian(), reference_hamiltonian(first), atol=1e-14)
        assert_allclose(second.hamiltonian(), reference_hamiltonian(second), atol=1e-14)

    def test_reversing_bond_and_dmi_preserves_hamiltonian(self) -> None:
        forward = SpinSystem([.5, 1], [Bond(0, 1, .7, (.2, -.3, .4))])
        reverse = SpinSystem([.5, 1], [Bond(1, 0, .7, (-.2, .3, -.4))])
        assert_allclose(forward.hamiltonian(), reverse.hamiltonian())

    def test_heisenberg_storage_is_real_and_dmi_storage_is_complex(self) -> None:
        heisenberg = SpinSystem.from_ring([.5] * 4, [1.] * 4)
        matrix = heisenberg.hamiltonian()
        self.assertEqual(matrix.dtype, np.float64)
        assert_allclose(matrix, matrix.T, atol=1e-14)
        assert_allclose(matrix, reference_hamiltonian(heisenberg), atol=1e-14)
        dmi = SpinSystem([.5, .5], [Bond(0, 1, 1., (0., 0., .2))])
        self.assertEqual(dmi.hamiltonian().dtype, np.complex128)
        axial = SpinSystem([.5, .5], [Bond(0, 1, .3, gamma=np.diag([.2, .2, .1]))])
        axial_matrix = axial.hamiltonian()
        self.assertEqual(axial_matrix.dtype, np.float64)
        assert_allclose(axial_matrix, axial_matrix.T, atol=1e-14)
        assert_allclose(axial_matrix, reference_hamiltonian(axial), atol=1e-14)
        skewed = SpinSystem([.5, .5], [Bond(0, 1, .3, gamma=[[0, .1, 0], [.1, 0, 0], [0, 0, 0]])])
        self.assertEqual(skewed.hamiltonian().dtype, np.complex128)
        self.assertGreater(np.max(np.abs(skewed.hamiltonian().imag)), 0.)

    def test_known_dimer_spectra_and_frustration(self) -> None:
        for coupling, spectrum, degeneracy in (
            (1, [-.75, .25, .25, .25], 1),
            (-1, [-.25, -.25, -.25, .75], 3),
        ):
            with self.subTest(coupling=coupling):
                system = SpinSystem([.5, .5], [Bond(0, 1, coupling)])
                assert_allclose(np.linalg.eigvalsh(system.hamiltonian()), spectrum)
                self.assertEqual(system.ground_state_manifold().degeneracy, degeneracy)
                for definition in ("projector", "energy"):
                    self.assertAlmostEqual(system.frustration_by_definition(definition).global_metric, 0)

    def test_equilateral_antiferromagnetic_triangle(self) -> None:
        system = SpinSystem.from_ring([.5] * 3, [1.] * 3)
        ground = system.ground_state_manifold()
        self.assertAlmostEqual(ground.energy, -.75)
        self.assertEqual(ground.degeneracy, 4)
        for definition in ("projector", "energy"):
            result = system.frustration_by_definition(definition)
            assert_allclose(list(result.per_bond.values()), [.5] * 3, atol=1e-14)
        self.assertAlmostEqual(system.energy_lower_bound_gap(), 1.5)

    def test_spin_one_triangle_frustration_and_unique_singlet(self) -> None:
        triangle = SpinSystem.from_ring([1] * 3, [1.] * 3)
        gs = triangle.ground_state_manifold()
        self.assertAlmostEqual(gs.energy, -3)
        self.assertEqual(gs.degeneracy, 1)
        self.assertAlmostEqual(triangle.energy_lower_bound_gap(), 3)
        self.assertAlmostEqual(triangle.energy_frustration().global_metric, 1 / 3)
        assert_allclose(list(triangle.frustration().per_bond.values()), 1., atol=1e-14)
        # A singlet is annihilated by every component of total spin.
        for axis in ("x", "y", "z"):
            total_spin = sum(triangle.space.site_operator(i, axis) for i in range(3))
            assert_allclose(np.einsum("ij,j->i", total_spin, gs.vectors[0]), 0, atol=1e-14)

    def test_axial_dmi_splits_triangle_into_kramers_doublets(self) -> None:
        dz = .2
        triangle = SpinSystem.from_ring([.5] * 3, [1.] * 3, [(0, 0, dz)] * 3)
        shift = np.sqrt(3) * dz / 2
        expected = [-.75 - shift] * 2 + [-.75 + shift] * 2 + [.75] * 4
        assert_allclose(np.linalg.eigvalsh(triangle.hamiltonian()), expected, atol=1e-14)
        self.assertEqual(triangle.ground_state_manifold().degeneracy, 2)

    def test_manifold_averages_are_invariant_under_unitary_rotation(self) -> None:
        triangle = SpinSystem.from_ring([.5] * 3, [1.] * 3)
        gs = triangle.ground_state_manifold()
        rng = np.random.default_rng(42)
        shape = (gs.degeneracy, gs.degeneracy)
        unitary, _ = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))
        rotated = unitary @ gs.vectors
        for bond in triangle.bonds:
            overlap = np.mean([triangle.bond_projector_overlap_in_state(v, bond) for v in rotated])
            energy = np.mean([triangle.bond_energy_expectation_in_state(v, bond) for v in rotated])
            self.assertAlmostEqual(overlap, .5)
            self.assertAlmostEqual(energy, -.25)

    def test_two_site_ring_and_molecular_dimer(self) -> None:
        d = (.2, .3, -.4)
        ring = SpinSystem.from_ring([.5, .5], [1., 1.], [d, d])
        dimer = SpinSystem.from_ring([.5, .5], [1.], periodic=False)
        self.assertTrue(ring.commutes_with_total_sz())
        assert_allclose(ring.hamiltonian(), 2 * dimer.hamiltonian())
        self.assertAlmostEqual(ring.ground_state_manifold().energy, -1.5)
        self.assertAlmostEqual(dimer.ground_state_manifold().energy, -.75)

    def test_single_bond_with_mixed_spin_spectator_is_unfrustrated(self) -> None:
        system = SpinSystem([.5, 1, .5], [Bond(0, 2, 1.)])
        for definition in ("projector", "energy"):
            result = system.frustration_by_definition(definition)
            self.assertAlmostEqual(result.ground_energy, -.75)
            self.assertEqual(result.degeneracy, 3)
            self.assertAlmostEqual(result.per_bond[(0, 2)], 0)
            self.assertAlmostEqual(result.global_metric, 0)

    def test_block_and_full_ground_manifolds_agree(self) -> None:
        systems = [
            SpinSystem.from_ring([.5] * 3, [1.] * 3),
            SpinSystem([.5, 1, .5], [Bond(0, 2, -.8), Bond(2, 1, .4, (0, 0, .3))]),
            SpinSystem([0, .5], []),
        ]
        for system in systems:
            with self.subTest(spins=system.spins, bonds=system.bonds):
                blocks = system.ground_state_manifold(use_ms_blocks=True)
                full = system.ground_state_manifold(use_ms_blocks=False)
                self.assertAlmostEqual(blocks.energy, full.energy)
                self.assertEqual(blocks.degeneracy, full.degeneracy)
                assert_allclose(blocks.vectors.T @ blocks.vectors.conj(), full.vectors.T @ full.vectors.conj(), atol=1e-13)

    def test_transverse_dmi_requires_full_diagonalization(self) -> None:
        system = SpinSystem([.5, 1], [Bond(0, 1, 1., (.3, .2, 0))])
        self.assertFalse(system.commutes_with_total_sz())
        self.assertAlmostEqual(system.ground_state_manifold().energy, np.linalg.eigvalsh(system.hamiltonian())[0])
        with self.assertRaisesRegex(ValueError, "does not commute"):
            system.ground_state_manifold(use_ms_blocks=True)
        with self.assertRaisesRegex(ValueError, "does not commute"):
            system.restrict_to_ms(system.hamiltonian(), .5)

    def test_local_projector_cache_respects_tolerance(self) -> None:
        system = SpinSystem([.5, .5], [Bond(0, 1, 1.)])
        bond = system.bonds[0]
        self.assertAlmostEqual(np.trace(system.local_bond_projector(bond, 1e-10)).real, 1)
        self.assertAlmostEqual(np.trace(system.local_bond_projector(bond, 2.)).real, 4)
        self.assertAlmostEqual(np.trace(system.local_bond_projector(bond, 1e-10)).real, 1)


class InputAndScanTests(unittest.TestCase):
    def test_invalid_bond_parameters(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Bond(0, 1, value)
                with self.assertRaises(ValueError):
                    Bond(0, 1, 1, (0, value, 0))
        with self.assertRaises(TypeError):
            Bond(.5, 1, 1)
        with self.assertRaises(ValueError):
            Bond(0, 1, 1, (0, 0))
        d = [0, 0, .5]
        bond = Bond(np.int64(0), 1, 1, d)
        d[2] = 3
        self.assertEqual(bond.D, (0., 0., .5))

    def test_invalid_tolerances_fail_before_diagonalization(self) -> None:
        system = SpinSystem([.5, .5], [Bond(0, 1, 1)])
        for value in (0, -1, np.nan, np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    system.ground_state_manifold(eig_tol=value)
                with self.assertRaises(ValueError):
                    system.ground_state_manifold(ms_tol=value)
                with self.assertRaises(ValueError):
                    system.local_bond_projector(system.bonds[0], eig_tol=value)

    def test_invalid_states_fail_clearly(self) -> None:
        system = SpinSystem([.5, .5], [Bond(0, 1, 1)])
        for psi in (np.zeros(4), np.full(4, np.nan), np.full(4, np.inf)):
            for observable in (system.bond_energy_expectation_in_state, system.bond_projector_overlap_in_state):
                with np.errstate(invalid="ignore"), self.assertRaises(ValueError):
                    observable(psi, system.bonds[0])

    def test_lower_bound_criterion_requires_finite_nonnegative_tolerance(self) -> None:
        system = SpinSystem.from_ring([.5] * 3, [1] * 3)
        for value in (-1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "criterion_tol"):
                system.is_frustrated_lower_bound(criterion_tol=value)
        self.assertTrue(system.is_frustrated_lower_bound(criterion_tol=0))

    def test_ring_and_chain_input_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "D must"):
            SpinSystem.from_ring([.5] * 3, [1] * 3, D=[(0, 0, 0)])
        with self.assertRaises(ValueError):
            SpinSystem.from_ring([.5], [1])
        isolated = SpinSystem.from_ring([1], [], periodic=False)
        self.assertEqual(isolated.ground_state_manifold().degeneracy, 3)
        self.assertEqual(isolated.frustration().global_metric, 0)

    def test_scan_matches_independent_points_and_preserves_inputs(self) -> None:
        system = SpinSystem([.5, 1, .5], [Bond(2, 0, .7), Bond(1, 2, 1.2)])
        values = np.array([-.4, 0, .6])
        for parameter in ("J", "Dx", "Dy", "Dz"):
            with self.subTest(parameter=parameter):
                scan = system.scan_bond_coupling((2, 0), scan_values=values, scan_param=parameter)
                for k, value in enumerate(values):
                    d = [0., 0., 0.]
                    if parameter != "J":
                        d[{"Dx": 0, "Dy": 1, "Dz": 2}[parameter]] = value
                    point = SpinSystem(system.spins, [Bond(2, 0, value if parameter == "J" else .7, d), system.bonds[1]])
                    expected = point.frustration(use_ms_blocks=False)
                    self.assertAlmostEqual(scan.ground_energies[k], expected.ground_energy)
                    self.assertAlmostEqual(scan.global_metric[k], expected.global_metric)
                assert_allclose(scan.scan_values, values)
                self.assertFalse(np.shares_memory(scan.scan_values, values))
        self.assertEqual(system.bonds[0], Bond(2, 0, .7))

    def test_transverse_scans_check_the_actual_point(self) -> None:
        dimer = SpinSystem([.5, .5], [Bond(0, 1, 1.)])
        for parameter in ("Dx", "Dy"):
            with self.subTest(parameter=parameter):
                for use_blocks in (None, False):
                    scan = dimer.scan_bond_coupling(0, [0, 1], scan_param=parameter,
                                                     use_ms_blocks=use_blocks)
                    assert_allclose(scan.ground_energies, [-.75, -.25 - np.sqrt(2) / 2])
                with self.assertRaisesRegex(ValueError, "does not commute"):
                    dimer.scan_bond_coupling(0, [0, 1], scan_param=parameter, use_ms_blocks=True)
        tilted = SpinSystem([.5, .5], [Bond(0, 1, 1., (1., 0, 0))])
        restored = tilted.scan_bond_coupling(0, [0], scan_param="Dx", use_ms_blocks=True)
        assert_allclose(restored.ground_energies, [-.75])

    def test_small_resolvable_transverse_splitting(self) -> None:
        dimer = SpinSystem([.5, .5], [Bond(0, 1, 0, (1e-13, 0, 0))])
        gs = dimer.ground_state_manifold(eig_tol=1e-16)
        self.assertEqual(gs.degeneracy, 1)
        assert_allclose(gs.energy, -5e-14, atol=1e-28)
        with self.assertRaisesRegex(ValueError, "does not commute"):
            dimer.ground_state_manifold(use_ms_blocks=True, eig_tol=1e-16)
        with self.assertRaisesRegex(ValueError, "does not commute"):
            dimer.restrict_to_ms(dimer.hamiltonian(), 0)
        for energy_scale in (1e-200, 1e200):
            with self.assertRaisesRegex(ValueError, "does not commute"):
                dimer.restrict_to_ms(dimer.hamiltonian() * energy_scale, 0)
        scan = dimer.scan_bond_coupling(0, [0.], scan_param="J", eig_tol=1e-16)
        assert_allclose(scan.ground_energies, [gs.energy], atol=1e-28)
        with self.assertRaisesRegex(ValueError, "does not commute"):
            dimer.scan_bond_coupling(0, [0.], scan_param="J", use_ms_blocks=True)

    def test_invalid_scans_and_fractional_bond_references(self) -> None:
        system = SpinSystem([.5, .5], [Bond(0, 1, 1)])
        for values in ([], [[1, 2]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                system.scan_bond_coupling(0, values)
        with self.assertRaises(TypeError):
            system.with_bond_coupling((.1, 1), 2)


if __name__ == "__main__":
    unittest.main()
