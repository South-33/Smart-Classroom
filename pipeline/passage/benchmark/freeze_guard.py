"""Fail fast on Passage helper wiring errors and frozen binding drift.

Before freezing, use this guard without a receipt to require that the helper is
tracked and clean against ``HEAD`` and to resolve imported-module attribute
chains without opening scientific scores. After freezing, pass the receipt too;
the guard also verifies the exact helper bytes recorded in
``bindings.helper_sha256``. ``--allow-uncommitted`` is drafting-only.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
from pathlib import Path
import subprocess
from types import ModuleType
from typing import Any, Mapping

from pipeline.passage.training.source_binding import sha256_file


def _git_helper_state(helper_path: Path) -> dict[str, Any]:
    """Report whether a helper is durably represented by the current HEAD."""

    helper = helper_path.expanduser().resolve()
    probe = subprocess.run(
        ["git", "-C", str(helper.parent), "rev-parse", "--show-toplevel"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if probe.returncode != 0:
        return {
            "repository_root": None,
            "tracked": False,
            "clean_against_head": False,
            "valid": False,
            "error": probe.stderr.strip() or "helper is not inside a Git worktree",
        }
    root = Path(probe.stdout.strip()).resolve()
    try:
        relative = helper.relative_to(root)
    except ValueError:
        return {
            "repository_root": str(root),
            "tracked": False,
            "clean_against_head": False,
            "valid": False,
            "error": "helper is outside the discovered Git worktree",
        }

    tracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", str(relative)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0
    clean = False
    if tracked:
        clean = subprocess.run(
            ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", str(relative)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return {
        "repository_root": str(root),
        "relative_path": relative.as_posix(),
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "tracked": tracked,
        "clean_against_head": clean,
        "valid": bool(tracked and clean),
    }


def _attribute_chain(node: ast.Attribute) -> tuple[str, list[str]] | None:
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.reverse()
    return current.id, parts


def _imported_module_aliases(tree: ast.Module) -> dict[str, ModuleType]:
    aliases: dict[str, ModuleType] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                local_name = alias.asname
                if local_name is None:
                    continue
                module = importlib.import_module(alias.name)
                aliases[local_name] = module
        elif isinstance(node, ast.ImportFrom) and node.module:
            parent = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                try:
                    value = getattr(parent, alias.name)
                except AttributeError:
                    try:
                        value = importlib.import_module(f"{node.module}.{alias.name}")
                    except ModuleNotFoundError:
                        continue
                if isinstance(value, ModuleType):
                    aliases[local_name] = value
    return aliases


def verify_imported_module_attributes(helper_path: Path) -> dict[str, Any]:
    """Resolve attribute chains rooted in explicit imported module aliases.

    This is deliberately conservative. It catches typos such as
    ``base.broad._missing_helper()`` without importing or executing the helper
    itself, and ignores imported functions/classes and unaliased package roots.
    """

    helper = helper_path.expanduser().resolve()
    if not helper.is_file():
        return {"checked": 0, "valid": False, "errors": [f"missing helper: {helper}"]}

    tree = ast.parse(helper.read_text(encoding="utf-8"), filename=str(helper))
    aliases = _imported_module_aliases(tree)
    checked: set[tuple[str, tuple[str, ...]]] = set()
    errors: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        chain = _attribute_chain(node)
        if chain is None:
            continue
        root, parts = chain
        if root not in aliases:
            continue
        key = (root, tuple(parts))
        if key in checked:
            continue
        checked.add(key)
        value: Any = aliases[root]
        resolved: list[str] = [root]
        for part in parts:
            try:
                value = getattr(value, part)
            except AttributeError:
                errors.append(
                    {
                        "line": int(getattr(node, "lineno", 0)),
                        "chain": ".".join([root, *parts]),
                        "missing_after": ".".join(resolved),
                        "missing_attribute": part,
                    }
                )
                break
            resolved.append(part)

    return {
        "checked": len(checked),
        "valid": not errors,
        "errors": sorted(errors, key=lambda row: (row["line"], row["chain"])),
    }


def verify_freeze_helper(
    receipt_path: Path,
    helper_path: Path,
    *,
    binding_key: str = "helper_sha256",
    require_committed: bool = False,
) -> dict[str, Any]:
    """Verify one frozen helper binding and return a machine-readable result."""

    receipt = receipt_path.expanduser().resolve()
    helper = helper_path.expanduser().resolve()
    if not receipt.is_file():
        raise FileNotFoundError(receipt)

    payload = json.loads(receipt.read_text(encoding="utf-8"))
    bindings = payload.get("bindings")
    if not isinstance(bindings, Mapping):
        raise ValueError(f"freeze receipt has no bindings object: {receipt}")
    expected = bindings.get(binding_key)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(
            f"freeze receipt has no valid bindings.{binding_key}: {receipt}"
        )

    helper_exists = helper.is_file()
    actual = sha256_file(helper) if helper_exists else None
    matched = bool(helper_exists and actual == expected)
    attribute_guard = (
        verify_imported_module_attributes(helper)
        if helper_exists
        else {"checked": 0, "valid": False, "errors": [f"missing helper: {helper}"]}
    )
    committed = _git_helper_state(helper) if require_committed and helper_exists else None
    return {
        "receipt": str(receipt),
        "helper": str(helper),
        "binding_key": binding_key,
        "expected_sha256": expected,
        "actual_sha256": actual,
        "helper_exists": helper_exists,
        "matched": matched,
        "imported_module_attributes": attribute_guard,
        "committed_helper": committed,
        "valid": bool(
            matched
            and attribute_guard["valid"]
            and (not require_committed or (committed is not None and committed["valid"]))
        ),
    }


def verify_helper_preflight(
    helper_path: Path,
    *,
    require_committed: bool = False,
) -> dict[str, Any]:
    """Verify static/import wiring before a scientific freeze exists."""

    helper = helper_path.expanduser().resolve()
    helper_exists = helper.is_file()
    attribute_guard = (
        verify_imported_module_attributes(helper)
        if helper_exists
        else {"checked": 0, "valid": False, "errors": [f"missing helper: {helper}"]}
    )
    committed = _git_helper_state(helper) if require_committed and helper_exists else None
    return {
        "receipt": None,
        "helper": str(helper),
        "helper_exists": helper_exists,
        "imported_module_attributes": attribute_guard,
        "committed_helper": committed,
        "valid": bool(
            helper_exists
            and attribute_guard["valid"]
            and (not require_committed or (committed is not None and committed["valid"]))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--binding-key", default="helper_sha256")
    parser.add_argument(
        "--allow-uncommitted",
        action="store_true",
        help="drafting-only escape hatch; scientific freeze/score checks require committed helper bytes by default",
    )
    args = parser.parse_args()
    require_committed = not bool(args.allow_uncommitted)

    if args.receipt is None:
        result = verify_helper_preflight(args.helper, require_committed=require_committed)
    else:
        result = verify_freeze_helper(
            args.receipt,
            args.helper,
            binding_key=str(args.binding_key),
            require_committed=require_committed,
        )
    print(json.dumps(result, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
