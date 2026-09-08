"""Compute a small spin ring or open chain without opening a plot window."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Optional, Sequence

from spin_frustration_updated import SpinSystem


def _finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a number, got {value!r}.") from exc
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("Values must be finite.")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Exact ground-state and frustration calculations for small spin rings "
            "and open chains. Defaults to a spin-1/2 antiferromagnetic triangle "
            "with J=1."
        ),
    )
    parser.add_argument(
        "--spins", type=_finite_float, nargs="+", default=[0.5, 0.5, 0.5],
        metavar="S",
        help="local spins in site order (non-negative integers or half-integers)",
    )
    parser.add_argument(
        "--couplings", type=_finite_float, nargs="+", metavar="J",
        help=(
            "one exchange coupling for every bond, or one value per bond "
            "in site order (default: 1); J>0 is antiferromagnetic"
        ),
    )
    parser.add_argument(
        "--open-chain", action="store_true",
        help="omit the closing bond from the last site to site 0",
    )
    parser.add_argument(
        "--definition", choices=("projector", "energy", "both"), default="both",
        help="frustration definition to report (default: both)",
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="write a JSON summary to stdout, suitable for redirection to a file",
    )
    return parser


def _build_system(args: argparse.Namespace) -> SpinSystem:
    n_bonds = len(args.spins) - 1 if args.open_chain else len(args.spins)
    if args.couplings is None:
        couplings = [1.0] * n_bonds
    elif n_bonds == 0:
        raise ValueError("A one-site open chain has no bonds; omit --couplings.")
    elif len(args.couplings) == 1:
        couplings = args.couplings * n_bonds
    elif len(args.couplings) == n_bonds:
        couplings = args.couplings
    else:
        raise ValueError(
            f"Expected one coupling or {n_bonds} couplings for this topology, "
            f"got {len(args.couplings)}."
        )
    return SpinSystem.from_ring(
        spins=args.spins, J=couplings, periodic=not args.open_chain,
    )


def _summary(system: SpinSystem, definition: str, *, open_chain: bool) -> dict[str, Any]:
    definitions = ("projector", "energy") if definition == "both" else (definition,)
    results = {
        name: system.frustration_by_definition(name)
        for name in definitions
    }
    first = next(iter(results.values()))
    return {
        "spins": list(system.spins),
        "topology": "open_chain" if open_chain else "ring",
        "hilbert_dimension": system.total_dim,
        "bonds": [
            {"i": bond.i, "j": bond.j, "J": bond.J, "D": list(bond.D)}
            for bond in system.bonds
        ],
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


def _print_summary(summary: dict[str, Any]) -> None:
    topology = "Open chain" if summary["topology"] == "open_chain" else "Ring"
    spins = ", ".join(f"{spin:g}" for spin in summary["spins"])
    print(f"{topology}: spins [{spins}]")
    print(f"Hilbert-space dimension: {summary['hilbert_dimension']}")
    print(f"Ground-state energy: {summary['ground_energy']:.12g}")
    print(f"Ground-state degeneracy: {summary['ground_degeneracy']}")
    for name, result in summary["frustration"].items():
        print(f"\n{name.capitalize()} frustration:")
        for bond in result["per_bond"]:
            print(f"  ({bond['i']}, {bond['j']}): {bond['value']:.12g}")
        print(f"  Average: {result['average']:.12g}")
        print(f"  Total: {result['total']:.12g}")
        print(f"  Global metric: {result['global_metric']:.12g}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        system = _build_system(args)
        summary = _summary(system, args.definition, open_chain=args.open_chain)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    if args.as_json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
