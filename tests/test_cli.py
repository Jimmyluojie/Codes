"""Exercise command-line output and invalid model configurations."""

import contextlib
import io
import json
import unittest

from spin_cli import main


class CommandLineTests(unittest.TestCase):
    def run_json(self, arguments):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main([*arguments, "--json"]), 0)
        return json.loads(stdout.getvalue())

    def test_default_triangle_json(self):
        result = self.run_json([])
        self.assertEqual(result["hilbert_dimension"], 8)
        self.assertAlmostEqual(result["ground_energy"], -.75)
        self.assertEqual(result["ground_degeneracy"], 4)
        self.assertEqual(set(result["frustration"]), {"projector", "energy"})
        for metric in result["frustration"].values():
            self.assertAlmostEqual(metric["global_metric"], .5)

    def test_mixed_spin_open_chain(self):
        result = self.run_json(["--spins", ".5", "1", "--open-chain", "--couplings", "1", "--definition", "energy"])
        self.assertEqual(result["topology"], "open_chain")
        self.assertEqual(result["hilbert_dimension"], 6)
        self.assertEqual(len(result["bonds"]), 1)
        self.assertAlmostEqual(result["ground_energy"], -1)
        self.assertEqual(result["ground_degeneracy"], 2)
        self.assertAlmostEqual(result["frustration"]["energy"]["global_metric"], 0)

    def test_coupling_broadcast(self):
        result = self.run_json(["--couplings", "-1"])
        self.assertEqual([b["J"] for b in result["bonds"]], [-1] * 3)
        self.assertAlmostEqual(result["frustration"]["projector"]["global_metric"], 0)

    def test_isolated_spin(self):
        result = self.run_json(["--spins", "1", "--open-chain"])
        self.assertEqual(result["bonds"], [])
        self.assertEqual(result["ground_degeneracy"], 3)
        self.assertEqual(result["ground_energy"], 0)

    def test_invalid_configuration_uses_parser_errors(self):
        for arguments in (
            ["--spins", ".500001", ".5"],
            ["--couplings", "nan"],
            ["--couplings", "1", "2"],
            ["--spins", "1", "--open-chain", "--couplings", "1"],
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
