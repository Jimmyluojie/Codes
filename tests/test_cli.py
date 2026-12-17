"""Exercise command-line output and invalid model configurations."""

import contextlib
import csv
import io
import json
import re
import unittest
from typing import Any, Sequence
from unittest.mock import patch

from spin_cli import main


class CommandLineTests(unittest.TestCase):
    def run_output(self, arguments: Sequence[str], *, tty: bool = False) -> str:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), patch.object(stdout, "isatty", return_value=tty):
            self.assertEqual(main(arguments), 0)
        return stdout.getvalue()

    def run_json(self, arguments: Sequence[str]) -> dict[str, Any]:
        return json.loads(self.run_output([*arguments, "--json"]))

    def test_default_triangle_json(self) -> None:
        result = self.run_json([])
        self.assertEqual(result["hilbert_dimension"], 8)
        self.assertAlmostEqual(result["ground_energy"], -.75)
        self.assertEqual(result["ground_degeneracy"], 4)
        self.assertEqual(set(result["frustration"]), {"projector", "energy"})
        for metric in result["frustration"].values():
            self.assertAlmostEqual(metric["global_metric"], .5)

    def test_mixed_spin_open_chain(self) -> None:
        result = self.run_json(["--spins", ".5", "1", "--open-chain", "--couplings", "1", "--definition", "energy"])
        self.assertEqual(result["topology"], "open_chain")
        self.assertEqual(result["hilbert_dimension"], 6)
        self.assertEqual(len(result["bonds"]), 1)
        self.assertAlmostEqual(result["ground_energy"], -1)
        self.assertEqual(result["ground_degeneracy"], 2)
        self.assertAlmostEqual(result["frustration"]["energy"]["global_metric"], 0)

    def test_coupling_broadcast(self) -> None:
        result = self.run_json(["--couplings", "-1"])
        self.assertEqual([b["J"] for b in result["bonds"]], [-1] * 3)
        self.assertAlmostEqual(result["frustration"]["projector"]["global_metric"], 0)

    def test_isolated_spin(self) -> None:
        result = self.run_json(["--spins", "1", "--open-chain"])
        self.assertEqual(result["bonds"], [])
        self.assertEqual(result["ground_degeneracy"], 3)
        self.assertEqual(result["ground_energy"], 0)

    def test_run_accepts_fractional_spins_and_ordered_dmi(self) -> None:
        result = self.run_json([
            "run", "--spins", "1/2", "1", "1/2", "--open-chain",
            "--couplings", "-1e-2", "2e-2", "--dmi", "0", "0", "-3e-4",
            "--dmi", "0.2", "0", "0",
        ])
        self.assertEqual(result["spins"], [.5, 1, .5])
        self.assertEqual(result["bonds"], [
            {"i": 0, "j": 1, "J": -.01, "D": [0, 0, -.0003]},
            {"i": 1, "j": 2, "J": .02, "D": [.2, 0, 0]},
        ])

    def test_run_applies_eigenvalue_tolerance(self) -> None:
        arguments = ["run", "--spins", "1/2", "1/2", "--open-chain", "--couplings", "1e-12"]
        self.assertEqual(self.run_json(arguments)["ground_degeneracy"], 4)
        self.assertEqual(self.run_json([*arguments, "--eig-tol", "1e-14"])["ground_degeneracy"], 1)

    def test_scan_csv_reports_the_triangle_crossing(self) -> None:
        output = self.run_output(["scan", "--start", "0", "--stop", "2", "--points", "3", "--csv"])
        rows = list(csv.DictReader(io.StringIO(output)))
        self.assertEqual([float(row["J"]) for row in rows], [0, 1, 2])
        triangle = rows[1]
        self.assertAlmostEqual(float(triangle["ground_energy"]), -.75)
        self.assertEqual(int(triangle["ground_degeneracy"]), 4)
        for column in ("frustration_0_1", "frustration_1_2", "frustration_2_0"):
            self.assertAlmostEqual(float(triangle[column]), .5)

    def test_scan_json_preserves_bond_orientation_and_model(self) -> None:
        result = self.run_json([
            "scan", "--bond", "2", "0", "--param", "Dz", "--start", "-1e-3",
            "--stop", "0.2", "--points", "2", "--eig-tol", "1e-9", "--dmi", "0", "0", "0.1",
        ])
        self.assertEqual(result["scanned_bond"], [2, 0])
        self.assertEqual(result["scan_parameter"], "Dz")
        self.assertEqual(result["eig_tol"], 1e-9)
        self.assertEqual([bond["D"] for bond in result["bonds"]], [[0, 0, .1]] * 3)
        self.assertEqual([point["Dz"] for point in result["points"]], [-.001, .2])
        expected = self.run_json([
            "run", "--dmi", "0", "0", "0.1", "--dmi", "0", "0", "0.1", "--dmi", "0", "0", "0.2",
            "--definition", "energy", "--eig-tol", "1e-9",
        ])
        self.assertAlmostEqual(result["points"][-1]["ground_energy"], expected["ground_energy"])
        self.assertAlmostEqual(
            result["points"][-1]["global_metric"], expected["frustration"]["energy"]["global_metric"],
        )

    def test_cat_prints_an_ascii_portrait(self) -> None:
        portrait = self.run_output(["cat"])
        self.assertTrue(portrait.isascii())
        self.assertNotIn("\x1b", portrait)
        self.assertIn("Spin Playground", portrait)
        self.assertIn("( @ ) ( @ )", portrait)

    def test_cat_colors_preserve_layout_and_respect_no_color(self) -> None:
        portrait = self.run_output(["cat"])
        with patch.dict("os.environ", {"TERM": "xterm-256color", "NO_COLOR": ""}):
            colored = self.run_output(["cat"], tty=True)
        self.assertIn("\x1b[", colored)
        self.assertEqual(re.sub(r"\x1b\[[0-9;]+m", "", colored), portrait)
        with patch.dict("os.environ", {"TERM": "xterm-256color", "NO_COLOR": "1"}):
            self.assertEqual(self.run_output(["cat"], tty=True), portrait)

    def test_exports_remain_plain_in_a_color_terminal(self) -> None:
        scan = ["scan", "--start", "0", "--stop", "1", "--points", "2"]
        with patch.dict("os.environ", {"TERM": "xterm-256color", "NO_COLOR": ""}):
            for arguments in (["run", "--json"], [*scan, "--json"], [*scan, "--csv"]):
                with self.subTest(arguments=arguments):
                    self.assertEqual(self.run_output(arguments, tty=True), self.run_output(arguments))

    def test_invalid_configuration_uses_parser_errors(self) -> None:
        for arguments in (
            ["--spins", ".500001", ".5"],
            ["--couplings", "nan"],
            ["--couplings", "1", "2"],
            ["--spins", "1", "--open-chain", "--couplings", "1"],
            ["run", "--dmi", "0", "0", "0", "--dmi", "0", "0", ".1"],
            ["run", "--spins", "1/0"],
            ["scan", "--bond", "1", "0", "--start", "0", "--stop", "1"],
            ["scan", "--start", "0", "--stop", "1", "--points", "1"],
        ):
            with self.subTest(arguments=arguments):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    main(arguments)
                self.assertEqual(error.exception.code, 2)
                self.assertIn("error:", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
