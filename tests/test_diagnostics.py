"""Physics and plotting regressions for the public analysis helpers."""

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spin-frustration-test-mpl")
)

import matplotlib.pyplot as plt
import numpy as np

from spin_frustration_main import (
    diagonalize_system,
    infer_kahn_ms_target,
    kahn_spin_populations,
    plot_coupling_scan,
    plot_frustration_vs_d_over_j,
    plot_kahn_spin_population_scan,
    resolve_k_b,
    scan_kahn_spin_populations,
    state_label_S_Ms,
    state_quantum_numbers,
)
from spin_frustration_updated import Bond, SpinSystem


class QuantumNumberTests(unittest.TestCase):
    def test_magnetization_expectation_is_not_an_eigenvalue(self) -> None:
        system = SpinSystem([0.5, 0.5], [Bond(0, 1, 1)])
        psi = np.array([1, 0, 0, 1]) / np.sqrt(2)
        info = state_quantum_numbers(system, psi)
        self.assertEqual(info["S"], 1)
        self.assertAlmostEqual(info["Sz_expectation"], 0)
        self.assertAlmostEqual(info["Sz_variance"], 1)
        self.assertIsNone(info["Ms"])
        self.assertFalse(info["is_Ms_eigenstate"])
        self.assertNotEqual(state_label_S_Ms(info), "|1, 0>")

    def test_spin_expectation_is_not_an_eigenvalue(self) -> None:
        system = SpinSystem([1, 1], [Bond(0, 1, 1)])
        singlet = np.zeros(9)
        singlet[[2, 4, 6]] = np.array([1, -1, 1]) / np.sqrt(3)
        quintet = np.zeros(9)
        quintet[[2, 4, 6]] = np.array([1, 2, 1]) / np.sqrt(6)
        psi = np.sqrt(2 / 3) * singlet + np.sqrt(1 / 3) * quintet
        info = state_quantum_numbers(system, psi)
        self.assertAlmostEqual(info["S2_expectation"], 2)
        self.assertGreater(info["S2_variance"], 1)
        self.assertIsNone(info["S"])
        self.assertEqual(info["Ms"], 0)
        self.assertFalse(info["is_S_eigenstate"])

    def test_tiny_transverse_dmi_in_spectrum_and_kahn_helpers(self) -> None:
        system = SpinSystem([.5, .5], [Bond(0, 1, 0, (0, 1e-13, 0))])
        energies, _ = diagonalize_system(system)
        np.testing.assert_allclose(energies, [-5e-14, 0, 0, 5e-14], atol=1e-28)
        with self.assertRaisesRegex(ValueError, "does not commute"):
            diagonalize_system(system, use_ms_blocks=True)
        for helper in (infer_kahn_ms_target, kahn_spin_populations):
            with self.assertRaises(ValueError):
                helper(system)
        with self.assertRaisesRegex(ValueError, "conserved"):
            scan_kahn_spin_populations(system=system, bond=0, j_values=[0], reference_J=1.)

    def test_sharp_quantum_numbers_keep_their_label(self) -> None:
        system = SpinSystem([0.5, 0.5], [Bond(0, 1, 1)])
        info = state_quantum_numbers(system, [1, 0, 0, 0])
        self.assertTrue(info["is_S_eigenstate"])
        self.assertTrue(info["is_Ms_eigenstate"])
        self.assertEqual(state_label_S_Ms(info), "|1, 1>")


class KahnPopulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = SpinSystem([0.5, 0.5], [Bond(0, 1, 1)])

    def test_invalid_thermal_inputs_raise_value_error(self) -> None:
        for value in [-1, np.nan, np.inf, -np.inf]:
            with self.subTest(temperature=value):
                with self.assertRaisesRegex(ValueError, "temperature"):
                    kahn_spin_populations(self.system, temperature=value)
        for value in [0, -1, np.nan, np.inf, -np.inf]:
            with self.subTest(k_B=value):
                with self.assertRaisesRegex(ValueError, "k_B"):
                    resolve_k_b(value)
                with self.assertRaisesRegex(ValueError, "k_B"):
                    kahn_spin_populations(self.system, k_B=value)
        with self.assertRaisesRegex(ValueError, "g_factor"):
            kahn_spin_populations(self.system, g_factor=np.nan)

    def test_fractional_selected_site_is_not_silently_truncated(self) -> None:
        with self.assertRaisesRegex(TypeError, "integers"):
            kahn_spin_populations(self.system, selected_sites=[0.5])
        with self.assertRaisesRegex(TypeError, "integers"):
            scan_kahn_spin_populations(
                system=self.system, bond=0, j_values=[1], reference_J=1,
                selected_sites=[0.5],
            )

    def test_invalid_tolerances_and_missing_sectors_are_explained(self) -> None:
        for name in ["eig_tol", "ms_tol"]:
            for value in [0, -1, np.nan, np.inf]:
                for helper in [infer_kahn_ms_target, kahn_spin_populations]:
                    with self.subTest(helper=helper.__name__, name=name, value=value):
                        with self.assertRaisesRegex(ValueError, name):
                            helper(self.system, **{name: value})
        for value in [0.5, 3, np.nan, np.inf]:
            with self.subTest(ms_target=value):
                with self.assertRaisesRegex(ValueError, "Ms sector|ms_target"):
                    kahn_spin_populations(self.system, ms_target=value)

    def test_populations_match_full_state_thermal_expectations(self) -> None:
        system = SpinSystem(
            [0.5, 1, 0.5],
            [Bond(0, 1, 1, D=(0, 0, 0.2)), Bond(1, 2, 0.3), Bond(2, 0, -0.2)],
        )
        h_block, indices = system.restrict_to_ms(system.hamiltonian(), 1)
        energies, vectors = np.linalg.eigh(h_block)
        for temperature in [0, 0.2, 100]:
            with self.subTest(temperature=temperature):
                if temperature == 0:
                    weights = np.isclose(energies, energies[0], atol=1e-10, rtol=0).astype(float)
                else:
                    weights = np.exp(-(energies - energies[0]) / temperature)
                weights /= weights.sum()
                expected = np.zeros(system.n_sites)
                for weight, vector in zip(weights, vectors.T):
                    full_vector = np.zeros(system.total_dim, dtype=complex)
                    full_vector[indices] = vector
                    for site in range(system.n_sites):
                        sz = system.space.site_operator(site, "z")
                        expected[site] += 1.7 * weight * np.vdot(full_vector, sz @ full_vector).real
                populations, ms_target, ground_energy = kahn_spin_populations(
                    system, ms_target=1, temperature=temperature, g_factor=1.7
                )
                np.testing.assert_allclose(list(populations.values()), expected, atol=1e-12)
                self.assertAlmostEqual(sum(populations.values()), 1.7 * ms_target)
                self.assertAlmostEqual(ground_energy, energies[0])

    def test_very_low_positive_temperature_remains_finite(self) -> None:
        populations, _, _ = kahn_spin_populations(
            self.system, ms_target=0, temperature=1e-300, k_B=1e-100
        )
        np.testing.assert_allclose(list(populations.values()), [0, 0], atol=1e-12)

    def test_scan_retains_sectors_across_ground_state_crossing(self) -> None:
        j_values = np.array([-1, 1], dtype=float)
        scan = scan_kahn_spin_populations(
            system=self.system, bond=0, j_values=j_values, reference_J=1
        )
        j_values[:] = 0
        np.testing.assert_array_equal(scan.j_values, [-1, 1])
        np.testing.assert_array_equal(scan.ms_targets, [1, 0])
        self.assertEqual(scan.ms_target, scan.ms_targets[-1])
        np.testing.assert_allclose(
            np.sum(list(scan.site_populations.values()), axis=0),
            scan.g_factor * scan.ms_targets,
            atol=1e-12,
        )

    def test_scan_rejects_nonfinite_values(self) -> None:
        for keyword, value in [("j_values", [1, np.nan]), ("reference_J", np.inf)]:
            kwargs = {"system": self.system, "bond": 0, "j_values": [1], "reference_J": 1}
            kwargs[keyword] = value
            with self.subTest(keyword=keyword):
                with self.assertRaisesRegex(ValueError, keyword):
                    scan_kahn_spin_populations(**kwargs)


class PrecomputedPlotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = SpinSystem([0.5, 0.5], [Bond(0, 1, 1)])

    def tearDown(self) -> None:
        plt.close("all")

    def test_d_over_j_plot_retains_raw_scan_units(self) -> None:
        raw = np.array([-.5, 0., 1.])
        _, ax, data = plot_frustration_vs_d_over_j(
            system=self.system, anchor_bond=0, d_values=raw, reference_J=2.,
            mode="global_metric", show=False,
        )
        self.assertEqual(data["scan"].scan_param, "Dz")
        np.testing.assert_array_equal(data["scan"].scan_values, raw)
        np.testing.assert_array_equal(data["ratios"], raw / 2.)
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), raw / 2.)
        self.assertFalse(np.shares_memory(data["scan"].scan_values, raw))

    def test_energy_scan_supplies_its_own_definition(self) -> None:
        scan = self.system.scan_bond_coupling(
            bond=0, j_values=[-1, 1], frustration_definition="energy"
        )
        _, ax = plot_coupling_scan(scan, show=False)
        self.assertEqual(ax.get_title(), "Energy frustration scan")

    def test_internally_built_scan_defaults_to_projector(self) -> None:
        _, ax = plot_coupling_scan(
            system=self.system, bond=0, j_values=[-1, 1], show=False
        )
        self.assertEqual(ax.get_title(), "Projector frustration scan")

    def test_kahn_plot_uses_recorded_temperature_and_g_factor(self) -> None:
        scan = scan_kahn_spin_populations(
            system=self.system, bond=0, j_values=[-1, 1], reference_J=1,
            temperature=3, g_factor=1.7,
        )
        _, ax = plot_kahn_spin_population_scan(scan, show=False)
        self.assertIn("T=3", ax.get_title())
        self.assertIn("1.7", ax.get_ylabel())


if __name__ == "__main__":
    unittest.main()
