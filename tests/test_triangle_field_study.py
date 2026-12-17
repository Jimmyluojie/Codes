"""Numerical checks for the zero-based, finite-temperature AF triangle study."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from spin_frustration_main import kahn_spin_populations
from spin_frustration_updated import GroundStateManifold
from triangle_field_study import (
    BONDS, EXCHANGE, KB, POPULATIONS, Settings, check_symmetry, equivalent_sides,
    fixed_j_scan, make_model, measure, sample,
)


class TriangleFieldStudyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings()
        self.model = make_model(self.cfg)

    def test_signed_directions_units_and_published_benchmarks(self):
        self.assertAlmostEqual(self.cfg.hopping, .2489821263)
        f = self.cfg.strength_max
        for theta, unit_field, projections, js, ratio, populations in [
                (0, (1, 0, 0), (-.5, 1, -.5), (521.739, 600, 521.739), 1.15, (1, 0, 0)),
                (90, (0, 1, 0), (-np.sqrt(3)/2, 0, np.sqrt(3)/2),
                 (571.429, 500, 571.429), .875, (-1/3, 2/3, 2/3))]:
            row = measure(self.model, self.cfg, f, theta)
            assert_allclose([row[f"E{a}_V_A"] for a in "xyz"], np.multiply(f, unit_field), atol=1e-14)
            parallel = np.multiply(f, projections)
            assert_allclose([row[f"Epar{b}_V_A"] for b in BONDS], parallel, atol=1e-14)
            assert_allclose([row[f"delta{b}_eV"] for b in BONDS], 3*parallel, atol=1e-14)
            assert_allclose([row[k] for k in EXCHANGE], js, rtol=0, atol=.0005)
            self.assertAlmostEqual(row["J12_cm1"]/row["J01_cm1"], ratio, places=6)
            assert_allclose([row[k] for k in POPULATIONS], populations, atol=1e-9)
            assert_allclose([row[f"eta{b}"] for b in BONDS], self.cfg.hopping/(4-abs(3*parallel)))

    def test_scalene_spectrum_and_exact_angle_symmetries(self):
        cfg = self.cfg
        table = sample(self.model, cfg, [(cfg.rotation_field, a) for a in (11, 42, 127)])
        j = np.stack([table[k] for k in EXCHANGE])
        self.assertEqual(len(set(j[:, 0])), 3)
        self.assertFalse(equivalent_sides(11))
        total = j.sum(axis=0)
        splitting = np.linalg.norm(j - np.roll(j, 1, axis=0), axis=0)/np.sqrt(2)
        assert_allclose(table["E_gs_cm1"], -total/4 - splitting/2)
        assert_allclose(table["F_energy"], .5*(1-splitting/total))
        assert_allclose(table["Ms_E1_cm1"]-table["Ms_E0_cm1"], splitting)
        assert_allclose(table["Ms_weight1"]/table["Ms_weight0"], np.exp(-splitting/(KB*cfg.temperature)))
        assert_allclose(sum(table[k] for k in table if k.startswith("Ms_weight")), 1.)
        assert_allclose(sum(table[k] for k in POPULATIONS), 2*table["Ms"])
        check_symmetry(self.model, cfg, table)

    def test_zero_field_invariance_under_complex_basis_rotations(self):
        system = self.model.reference
        rng = np.random.default_rng(42)

        def unitary(n):
            return np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))[0]

        ground = system.ground_state_manifold()
        self.assertEqual(ground.degeneracy, 4)
        mixed = GroundStateManifold(ground.energy, unitary(4) @ ground.vectors, 4)
        with patch.object(system, "ground_state_manifold", return_value=mixed):
            energy = system.energy_frustration()
        assert_allclose(energy.global_metric, .5)
        assert_allclose(list(energy.per_bond.values()), [.5]*3)
        # Diagonalization inside the selected Ms=+1/2 block has two lowest states.
        diagonalize = np.linalg.eigh

        def rotated_eigh(block):
            energies, vectors = diagonalize(block)
            vectors = vectors.astype(complex)
            self.assertAlmostEqual(energies[0], energies[1])
            vectors[:, :2] = vectors[:, :2] @ unitary(2)
            return energies, vectors

        for temp in (0., 4.2):
            with patch("numpy.linalg.eigh", side_effect=rotated_eigh):
                pops, ms, e0, _, weights = kahn_spin_populations(
                    system, temperature=temp, k_B=KB, return_ensemble=True)
            self.assertEqual(ms, .5)
            self.assertAlmostEqual(e0, -375.)
            assert_allclose(weights, (.5, .5, 0.), atol=1e-13)
            assert_allclose(list(pops.values()), [1/3]*3)

    def test_spin_one_and_historical_scale(self):
        cfg = Settings(spin=1, j0=350., u=5, length=2, temperature=6., points=5)
        model = make_model(cfg)
        zero = measure(model, cfg, 0., 37)
        self.assertEqual(zero["gs_degeneracy"], 1)
        self.assertEqual(zero["Ms"], 0)
        self.assertAlmostEqual(zero["F_energy"], 1/3)
        assert_allclose([zero[k] for k in POPULATIONS], 0., atol=1e-13)
        original = fixed_j_scan(cfg)
        assert_allclose(original["J01_cm1"], 500)
        assert_allclose(original["J12_cm1"], np.linspace(400, 600, 5))
        with self.assertRaisesRegex(ValueError, "charge-gap"):
            measure(model, cfg, cfg.u/cfg.length, 0)
