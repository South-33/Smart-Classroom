"""Locate the exact historical bytes named by a research receipt, without restoring code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

from pipeline.passage.training.source_binding import ROOT, sha256_file


def _git(root: Path, *args: str, missing_ok: bool = False) -> bytes | None:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if result.returncode:
        if missing_ok:
            return None
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def locate(root: Path, path: str, digest: str) -> dict:
    """Return a verified worktree or Git locator; never execute or restore it."""
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected a lowercase SHA-256 digest")
    name = PurePosixPath(path)
    if name.is_absolute() or ".." in name.parts or "\\" in path or ":" in path or not name.parts:
        raise ValueError("expected a repository-relative POSIX path")
    path = name.as_posix()
    target = root / path
    if target.is_file() and sha256_file(target) == digest:
        return {"path": path, "sha256": digest, "status": "worktree"}
    history = _git(root, "log", "--all", "--full-history", "--format=%H", "--", path)
    inspected = 0
    for revision in dict.fromkeys(history.decode().splitlines()):
        data = _git(root, "show", f"{revision}:{path}", missing_ok=True)
        if data is None:
            continue
        inspected += 1
        if hashlib.sha256(data).hexdigest() == digest:
            return {"path": path, "sha256": digest, "status": "git", "revision": revision,
                    "line_endings": "blob", "versions_inspected": inspected}
        # Windows checkout can have CRLF while Git stores LF. Only an exact
        # receipt digest permits this reconstruction; never accept normalization alone.
        if b"\r\n" not in data and hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() == digest:
            return {"path": path, "sha256": digest, "status": "git", "revision": revision,
                    "line_endings": "crlf", "versions_inspected": inspected}
    return {"path": path, "sha256": digest, "status": "not_found", "versions_inspected": inspected}


def audit_bindings(root: Path, receipts: list[Path]) -> dict:
    """Audit declared flat path/hash maps, including retired Git artifacts.

    This is not a replay preflight or a scientific-result verifier. Cache an
    exact path/digest lookup only within this invocation; never refresh hashes.
    """
    if not receipts:
        raise ValueError("expected at least one receipt")
    root = root.resolve()
    seen = set()
    located = {}
    reports = []
    for receipt in receipts:
        receipt = receipt.resolve()
        name = receipt.relative_to(root).as_posix()
        if name in seen:
            raise ValueError(f"duplicate receipt: {name}")
        seen.add(name)
        raw = receipt.read_bytes()
        payload = json.loads(raw)
        bindings = payload["bindings"]
        if not isinstance(bindings, dict) or not bindings:
            raise ValueError("expected a nonempty flat path/hash binding map")
        if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h)
               for h in bindings.values()):
            raise ValueError("expected a flat path/hash binding map; use the live verifier for sealed freezes")
        # Cross-check explicit duplicated provenance where present. Other
        # receipt-specific scientific fields are outside this audit's scope.
        for prefix in ("freeze", "result"):
            path, digest = payload.get(prefix + "_path"), payload.get(prefix + "_sha256")
            if path is not None and bindings.get(path) != digest:
                raise ValueError(f"{prefix} path/hash absent or inconsistent in declared map")
        rows = []
        for path, digest in bindings.items():
            if PurePosixPath(path).as_posix() != path or (root / path).resolve().relative_to(root).as_posix() != path:
                raise ValueError(f"noncanonical binding path: {path}")
            key = path, digest
            if key not in located:
                located[key] = locate(root, path, digest)
            rows.append(located[key])
        if sha256_file(receipt) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"receipt changed during audit: {name}")
        counts = {status: sum(r["status"] == status for r in rows)
                  for status in ("worktree", "git", "not_found")}
        reports.append(dict(receipt=name, receipt_sha256=hashlib.sha256(raw).hexdigest(),
                            bindings=len(rows), counts=counts,
                            non_worktree=[r for r in rows if r["status"] != "worktree"]))
    return dict(kind="passage_historical_binding_audit", valid=all(not r["counts"]["not_found"] for r in reports),
                binding_references=sum(r["bindings"] for r in reports), unique_lookups=len(located),
                receipts=reports)


def audit_render_sources(root: Path, receipts: list[Path]) -> dict:
    """Audit flat receipt bindings and explicitly declared frozen render bundles.

    Only accepts freezes with cases[].folder/source_sha256. This is a read-only
    historical audit, not a replay or truth certificate. Deduplicate complete
    source checks within this invocation, never cache across invocations.
    """
    from pipeline.passage.benchmark.mask_observations import source_rows

    root = root.resolve()
    report = audit_bindings(root, receipts)
    if not report["valid"]:
        return dict(**report, render_sources_verified=False)
    references = []
    verified = {}
    for receipt, entry in zip(receipts, report["receipts"], strict=True):
        raw = receipt.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["receipt_sha256"]:
            raise ValueError("receipt changed after binding audit")
        payload = json.loads(raw)
        freeze_name = payload["freeze_path"]
        freeze = root / freeze_name
        freeze_raw = freeze.read_bytes()
        if hashlib.sha256(freeze_raw).hexdigest() != payload["freeze_sha256"]:
            raise ValueError("current freeze differs from receipt")
        cases = json.loads(freeze_raw).get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("expected explicit frozen render cases")
        for case in cases:
            name, digest = case.get("folder"), case.get("source_sha256")
            if (not isinstance(name, str) or not name or "\\" in name
                    or (root / name).resolve().relative_to(root).as_posix() != name):
                raise ValueError("expected canonical render folder")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("expected exact render source digest")
            manifest_name = (PurePosixPath(name) / "render-manifest.json").as_posix()
            expected_manifest = payload["bindings"].get(manifest_name)
            if expected_manifest is None or sha256_file(root / manifest_name) != expected_manifest:
                raise ValueError("current render manifest differs from receipt")
            key = name, digest
            if key not in verified:
                rows, actual = source_rows(root / name, digest)
                if actual != digest:
                    raise ValueError("render source digest differs")
                verified[key] = dict(folder=name, source_sha256=actual, rgb_frames=len(rows))
            references.append(dict(receipt=entry["receipt"], **verified[key]))
        if sha256_file(freeze) != payload["freeze_sha256"] or sha256_file(receipt) != entry["receipt_sha256"]:
            raise ValueError("freeze or receipt changed during render audit")
    return dict(**report, render_sources_verified=True, render_source_references=len(references),
                unique_render_source_checks=len(verified), render_sources=references)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--artifact", nargs=2, action="append", metavar=("PATH", "BINDING"))
    mode.add_argument("--all-bindings", action="store_true", help="Audit flat path/hash maps without restoring retired files")
    mode.add_argument("--render-sources", action="store_true", help="Audit flat bindings and explicit frozen render bundles")
    args = parser.parse_args()
    if args.all_bindings or args.render_sources:
        audit = audit_render_sources if args.render_sources else audit_bindings
        report = audit(ROOT, args.receipt)
        print(json.dumps(report, indent=2))
        if not report["valid"]:
            raise SystemExit(1)
        return
    if len(args.receipt) != 1:
        parser.error("--artifact requires exactly one receipt")
    bindings = json.loads(args.receipt[0].read_text(encoding="utf-8-sig"))["bindings"]
    results = [locate(ROOT, path, bindings[key]) for path, key in args.artifact]
    print(json.dumps(results, indent=2))
    if any(row["status"] == "not_found" for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
