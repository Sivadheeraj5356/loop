"""Minimal, dependency-free CLI entrypoint for `loop` (v0.1.0)."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from loop import __version__

REQUIRED_CONTRACT_FIELDS = ("id", "version", "seats", "horizon")


def validate_contract_file(path: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate a `contract.toml` manifest against the Loop v0.1 contract schema."""
    errors: list[str] = []
    if not path.exists():
        return False, [f"Contract file not found: {path}"], {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid TOML syntax: {exc}"], {}

    contract = data.get("contract", data)
    if not isinstance(contract, dict):
        return False, ["Top-level [contract] section must be a table."], {}

    for field in REQUIRED_CONTRACT_FIELDS:
        if field not in contract:
            errors.append(f"Missing required field: contract.{field}")

    seats = contract.get("seats")
    if seats is not None and (not isinstance(seats, int) or seats < 2):
        errors.append("contract.seats must be an integer >= 2 for multi-agent contracts.")

    horizon = contract.get("horizon")
    if horizon is not None and (not isinstance(horizon, int) or horizon < 1):
        errors.append("contract.horizon must be an integer >= 1.")

    return len(errors) == 0, errors, contract


def cmd_info(_args: argparse.Namespace) -> int:
    payload = {
        "tool": "loop",
        "package": "loops-cli",
        "version": __version__,
        "org": "outerloop-ai",
        "framework_org": "loopframework",
        "unit": "contract",
        "status": "alpha",
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_contract_validate(args: argparse.Namespace) -> int:
    ok, errors, contract = validate_contract_file(Path(args.path))
    if not ok:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
    print(
        f"valid contract: {contract['id']}@{contract['version']} "
        f"(seats={contract['seats']}, horizon={contract['horizon']})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loop",
        description="Execute and validate multi-agent economic contracts.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"loop {__version__} (package: loops-cli)",
    )
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="Show Loop runtime metadata.")
    p_info.set_defaults(func=cmd_info)

    p_contract = sub.add_parser("contract", help="Inspect and validate contract manifests.")
    c_sub = p_contract.add_subparsers(dest="contract_command")

    p_val = c_sub.add_parser("validate", help="Validate a contract.toml manifest.")
    p_val.add_argument("path", help="Path to contract.toml")
    p_val.set_defaults(func=cmd_contract_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
