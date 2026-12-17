"""Spin Playground's headless exact-diagonalization CLI."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from fractions import Fraction
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, Optional, Sequence

if TYPE_CHECKING:
    from spin_frustration_updated import CouplingScanResult, SpinSystem


SPIN_PORTRAIT = r"""
        /\           /\
       /# \........./ #\
      /##::.       .::##\
     |::   .-.   .-.   ::|
     |::  ( @ ) ( @ )  ::|
   --\::.      v      .::/--
    --\..     'w'     ../--
       /`--.._____..--' \__
      /    .:::::::.      `\
     (___(____)____(____)___)
      \____________________/
""".strip("\n")

TEAL = "1;38;5;31"
GOLD = "1;38;5;130"
PURPLE = "38;5;97"
GRAY = "38;5;245"
GREEN = "1;38;5;29"
ROSE = "38;5;131"

DEFINITIONS = ("projector", "energy")
DEFAULT_EIG_TOL = 1e-10
SCAN_METRICS = ("ground_energy", "ground_degeneracy", "average", "total", "global_metric")


def _colorize(text: str, style: str) -> str:
    if text and sys.stdout.isatty() and os.getenv("TERM") != "dumb" and not os.getenv("NO_COLOR"):
        return f"\x1b[{style}m{text}\x1b[0m"
    return text


def _banner() -> str:
    portrait = SPIN_PORTRAIT.splitlines()
    labels = (
        "", "", "",
        _colorize("Spin Playground", TEAL),
        "Exact diagonalization for quantum spins",
        _colorize("Created by Jie LUO", PURPLE),
        _colorize("Spin", GOLD),
    )
    label_column = max(map(len, portrait)) + 3
    lines = []
    for line, label in zip_longest(portrait, labels, fillvalue=""):
        before, eyes, after = line.partition("( @ ) ( @ )")
        fur = ROSE if line == portrait[-1] else GRAY
        art = _colorize(before, fur) + _colorize(eyes, GREEN) + _colorize(after, fur)
        if label:
            art += " " * (label_column - len(line)) + label
        lines.append(art)
    return "\n".join(lines)


class SpinArgumentParser(argparse.ArgumentParser):
    def _parse_optional(self, arg_string: str) -> tuple | list[tuple] | None:
        # argparse can mistake negative scientific notation for a flag.
        if arg_string.startswith("-"):
            try:
                float(arg_string)
            except ValueError:
                pass
            else:
                return None
        return super()._parse_optional(arg_string)


def _finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a number, got {value!r}.") from exc
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("Values must be finite.")
    return number


def _spin_number(value: str) -> float:
    if "/" not in value:
        return _finite_float(value)
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(f"Invalid spin fraction {value!r}.") from exc


def _positive_float(value: str) -> float:
    number = _finite_float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return number


def _point_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Point count must be an integer.") from exc
    if count < 2:
        raise argparse.ArgumentTypeError("A scan requires at least two points.")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = SpinArgumentParser(
        prog="python -m spin_playground",
        description=_banner() + "\n\nThe default run is a spin-1/2 antiferromagnetic triangle with J=1.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            _colorize("Examples", TEAL) + "\n"
            "  python -m spin_playground run --spins 1/2 1 1/2 --open-chain\n"
            "  python -m spin_playground scan --start -1 --stop 2 --csv\n"
            "  python -m spin_playground cat"
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    run = commands.add_parser(
        "run", description="Compute ground-state observables for one spin system.",
        help="report ground-state energy, degeneracy and frustration",
        allow_abbrev=False,
    )
    scan = commands.add_parser(
        "scan", description="Sweep one exchange or DMI component on an ordered bond.",
        help="sweep a bond coupling and export the results",
        allow_abbrev=False,
    )
    commands.add_parser("cat", help="show Spin's ASCII portrait", allow_abbrev=False)

    for command in (run, scan):
        _add_model_arguments(command)
        command.set_defaults(command_parser=command)

    run.add_argument(
        "--definition", choices=(*DEFINITIONS, "both"), default="both",
        help="frustration definition to report (default: both)",
    )
    run.add_argument("--json", action="store_true", help="write the result as JSON")

    sweep = scan.add_argument_group("scan settings")
    sweep.add_argument(
        "--bond", type=int, nargs=2, metavar=("I", "J"), default=(0, 1),
        help="ordered site indices of the scanned bond (default: 0 1)",
    )
    sweep.add_argument(
        "--param", choices=("J", "Dx", "Dy", "Dz"), default="J",
        help="coupling component to vary (default: J)",
    )
    sweep.add_argument("--start", type=_finite_float, required=True, help="first scan value")
    sweep.add_argument("--stop", type=_finite_float, required=True, help="last scan value")
    sweep.add_argument(
        "--points", type=_point_count, default=21,
        help="number of equally spaced samples, including both endpoints (default: 21)",
    )
    sweep.add_argument(
        "--definition", choices=DEFINITIONS, default="energy",
        help="frustration definition to report (default: energy)",
    )
    output = scan.add_mutually_exclusive_group()
    output.add_argument("--csv", action="store_true", help="write one CSV row per sample")
    output.add_argument("--json", action="store_true", help="write scan settings and results as JSON")
    return parser


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    model = parser.add_argument_group("spin system")
    model.add_argument(
        "--spins", type=_spin_number, nargs="+", default=(0.5, 0.5, 0.5),
        metavar="S", help="local spins in site order, such as 1/2 1 1/2 (default: three spin-1/2 sites)",
    )
    model.add_argument(
        "--couplings", type=_finite_float, nargs="+", metavar="J",
        help="exchange J for all bonds or one per bond in site order (default: 1; J>0 is antiferromagnetic)",
    )
    model.add_argument(
        "--dmi", type=_finite_float, nargs=3, action="append", metavar=("DX", "DY", "DZ"),
        help="one DMI vector for all bonds, or repeat once per bond in site order (default: 0 0 0)",
    )
    model.add_argument(
        "--open-chain", action="store_true", help="omit the closing bond (use for a single-bond two-site dimer)",
    )
    model.add_argument(
        "--eig-tol", type=_positive_float, default=DEFAULT_EIG_TOL,
        help="absolute eigenvalue tolerance in the coupling's energy units (default: 1e-10)",
    )


def _bond_values(values: Optional[list], default: Any, count: int, option: str) -> list:
    if values is None:
        return [default] * count
    if count == 0:
        raise ValueError(f"A one-site open chain has no bonds. Omit {option}.")
    if len(values) == 1:
        return values * count
    if len(values) != count:
        raise ValueError(f"{option} expects one value or {count} values for this topology. Got {len(values)}.")
    return values


def _build_system(args: argparse.Namespace) -> SpinSystem:
    from spin_frustration_updated import SpinSystem

    count = len(args.spins) - 1 if args.open_chain else len(args.spins)
    return SpinSystem.from_ring(
        spins=args.spins,
        J=_bond_values(args.couplings, 1.0, count, "--couplings"),
        D=_bond_values(args.dmi, (0.0, 0.0, 0.0), count, "--dmi"),
        periodic=not args.open_chain,
    )


def _model_details(system: SpinSystem, *, open_chain: bool) -> dict[str, Any]:
    return {
        "spins": list(system.spins),
        "topology": "open_chain" if open_chain else "ring",
        "hilbert_dimension": system.total_dim,
        "bonds": [
            {"i": bond.i, "j": bond.j, "J": bond.J, "D": list(bond.D)}
            for bond in system.bonds
        ],
    }


def _summary(system: SpinSystem, args: argparse.Namespace) -> dict[str, Any]:
    definitions = DEFINITIONS if args.definition == "both" else (args.definition,)
    results = {
        name: system.frustration_by_definition(name, eig_tol=args.eig_tol)
        for name in definitions
    }
    first = next(iter(results.values()))
    return {
        **_model_details(system, open_chain=args.open_chain),
        "ground_energy": first.ground_energy,
        "ground_degeneracy": first.degeneracy,
        "frustration": {
            name: {
                "per_bond": [
                    {"i": i, "j": j, "value": value}
                    for (i, j), value in result.per_bond.items()
                ],
                "average": result.average,
                "total": result.total,
                "global_metric": result.global_metric,
            }
            for name, result in results.items()
        },
    }


def _print_model_line(details: dict[str, Any], eig_tol: float) -> None:
    topology = "Open chain" if details["topology"] == "open_chain" else "Ring"
    spins = ", ".join(f"{spin:g}" for spin in details["spins"])
    print(_colorize(f"{topology} | spins [{spins}] | Hilbert dimension {details['hilbert_dimension']}", TEAL))
    print(f"Eigenvalue tolerance      {eig_tol:g}")


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    heading = "  ".join(header.rjust(width) for header, width in zip(headers, widths))
    print(_colorize(heading, PURPLE))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.rjust(width) for value, width in zip(row, widths)))


def _print_summary(summary: dict[str, Any], eig_tol: float) -> None:
    print(_banner(), end="\n\n")
    _print_model_line(summary, eig_tol)
    energy = _colorize(f"{summary['ground_energy']:.12g}", GOLD)
    degeneracy = _colorize(str(summary["ground_degeneracy"]), GOLD)
    print(f"Ground-state energy       {energy}")
    print(f"Ground-state degeneracy   {degeneracy}")

    results = summary["frustration"]
    definitions = [name.capitalize() for name in results]
    per_bond = [
        {(bond["i"], bond["j"]): bond["value"] for bond in result["per_bond"]}
        for result in results.values()
    ]
    if summary["bonds"]:
        rows = []
        for bond in summary["bonds"]:
            i, j = bond["i"], bond["j"]
            dmi = ", ".join(f"{component:.8g}" for component in bond["D"])
            rows.append((
                f"{i} -> {j}", f"{bond['J']:.8g}", f"({dmi})",
                *(f"{values[i, j]:.8g}" for values in per_bond),
            ))
        print("\n" + _colorize("Bond frustration", TEAL))
        _print_table(("Bond", "J", "D (x, y, z)", *definitions), rows)

    print("\n" + _colorize("System frustration", TEAL))
    _print_table(
        ("Metric", *definitions),
        [
            (label, *(f"{result[key]:.8g}" for result in results.values()))
            for label, key in (("Average", "average"), ("Total", "total"), ("Global", "global_metric"))
        ],
    )


def _scan_rows(scan: CouplingScanResult) -> list[dict[str, Any]]:
    return [
        {
            scan.scan_param: float(value),
            "ground_energy": float(scan.ground_energies[k]),
            "ground_degeneracy": int(scan.degeneracies[k]),
            "average": float(scan.global_average[k]),
            "total": float(scan.global_total[k]),
            "global_metric": float(scan.global_metric[k]),
            **{f"frustration_{i}_{j}": float(series[k]) for (i, j), series in scan.per_bond.items()},
        }
        for k, value in enumerate(scan.scan_values)
    ]


def _run_scan(system: SpinSystem, args: argparse.Namespace) -> None:
    import numpy as np

    scan = system.scan_bond_coupling(
        bond=tuple(args.bond),
        scan_values=np.linspace(args.start, args.stop, args.points),
        scan_param=args.param,
        frustration_definition=args.definition,
        eig_tol=args.eig_tol,
    )
    rows = _scan_rows(scan)
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    elif args.json:
        print(json.dumps({
            **_model_details(system, open_chain=args.open_chain),
            "eig_tol": args.eig_tol,
            "scan_parameter": scan.scan_param,
            "scanned_bond": list(scan.scanned_bond),
            "definition": scan.definition,
            "points": rows,
        }, indent=2, allow_nan=False))
    else:
        i, j = scan.scanned_bond
        print(_colorize("Spin Playground | Coupling scan", TEAL), end="\n\n")
        _print_model_line(_model_details(system, open_chain=args.open_chain), args.eig_tol)
        print(f"{scan.scan_param} on bond {i} -> {j} | {len(rows)} points | {scan.definition} frustration\n")
        _print_table(
            (scan.scan_param, "Ground energy", "Degeneracy", "Average", "Total", "Global"),
            [tuple(f"{row[key]:.8g}" for key in (scan.scan_param, *SCAN_METRICS)) for row in rows],
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Keep the original no-command invocation, including --json, working.
    if not arguments or (arguments[0].startswith("-") and arguments[0] not in {"-h", "--help"}):
        arguments.insert(0, "run")
    args = parser.parse_args(arguments)
    if args.command == "cat":
        print(_banner())
        return 0

    try:
        system = _build_system(args)
        if args.command == "scan":
            _run_scan(system, args)
        else:
            summary = _summary(system, args)
            if args.json:
                print(json.dumps(summary, indent=2, allow_nan=False))
            else:
                _print_summary(summary, args.eig_tol)
    except (ValueError, IndexError, TypeError, OverflowError) as exc:
        args.command_parser.error(str(exc))
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        args.command_parser.error("Install the project requirements to run calculations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
