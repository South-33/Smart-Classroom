"""Legacy emergency reset for an explicitly authorized identity cutover.

Normal checkpoint changes use ``migrate_adaface_webface12m.py``.  This tool is
kept only for an intentional global reset and now performs a read-only
retirement preflight for every backend before making any mutation.  The Convex
guards refuse the active backend or identities without verified source media.
Source photos are never touched here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.face.hosted_enrollment import ConvexHttpClient, _hosted_enrollment_env  # noqa: E402
from smartcampus.face.identity import EnrollmentRegistry  # noqa: E402
from smartcampus.pipeline_contract import CANONICAL_ADAFACE_MODEL_SOURCE  # noqa: E402


DEFAULT_CONFIG = ROOT_DIR / "config.json"
DEFAULT_REGISTRY = ROOT_DIR / "data" / "runtime" / "enrollment_registry.json"
DEFAULT_MODEL = ROOT_DIR / CANONICAL_ADAFACE_MODEL_SOURCE
CONFIRMATION = "DELETE_ALL_IDENTITIES"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _engine_is_running() -> bool:
    result = subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", "smartcampus-engine.service"],
        check=False,
    )
    return result.returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=ROOT_DIR / "output" / "migration" / "identity_reset.json")
    parser.add_argument("--apply", action="store_true", help="Perform the reset after the confirmation check.")
    parser.add_argument("--confirm", help=f"Required literal confirmation: {CONFIRMATION}")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        raise RuntimeError(f"Target checkpoint is missing: {args.model}")
    registry = EnrollmentRegistry.load(args.registry)
    local_labels = {
        backend: store.labels()
        for backend, store in sorted(registry.stores.items())
    }
    env = _hosted_enrollment_env([ROOT_DIR / ".codex" / "jetson.env", ROOT_DIR / ".env.local", ROOT_DIR / "backend" / ".env.local", ROOT_DIR / "ui" / "enrollment" / ".env.local"])
    url = env.get("CONVEX_URL") or env.get("VITE_CONVEX_URL")
    token = env.get("MODEL_WORKER_TOKEN")
    if not url or not token:
        raise RuntimeError("Convex URL and MODEL_WORKER_TOKEN are required for an identity reset")
    client = ConvexHttpClient(url)
    cloud_backends = client.query("identitySync:listBackendsForWorker", {"workerToken": token})
    backends = sorted(set(local_labels) | set(cloud_backends))
    report: dict[str, Any] = {
        "target_model": str(args.model.resolve()),
        "local_backends": local_labels,
        "cloud_backends": sorted(cloud_backends),
        "backends_to_clear": backends,
        "applied": False,
    }
    cloud_labels: dict[str, list[str]] = {}
    for backend in sorted(cloud_backends):
        identities = client.query(
            "identitySync:listForWorker",
            {"embeddingBackend": backend, "workerToken": token},
        )
        cloud_labels[backend] = sorted({
            str(identity.get("label") or "").strip()
            for identity in identities
            if str(identity.get("label") or "").strip()
        })
    report["cloud_labels"] = cloud_labels
    local_only = {
        backend: labels
        for backend, labels in local_labels.items()
        if labels and backend not in cloud_labels
    }
    report["local_only_backends"] = local_only
    if not args.apply:
        _write_json(args.report, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.confirm != CONFIRMATION:
        raise RuntimeError(f"Refusing reset: pass --confirm {CONFIRMATION}")
    if _engine_is_running():
        raise RuntimeError("Refusing reset while smartcampus-engine.service is active; stop the engine first")

    if local_only:
        _write_json(args.report, report)
        raise RuntimeError("Refusing reset: local-only stores have no cloud retirement inventory")

    preflight: dict[str, Any] = {}
    for backend in backends:
        labels = cloud_labels.get(backend, [])
        if not labels:
            continue
        inventory = client.query(
            "identitySync:previewBackendRetirementForWorker",
            {
                "embeddingBackend": backend,
                "labels": labels,
                "now": int(time.time() * 1000),
                "workerToken": token,
            },
        )
        preflight[backend] = inventory
        if not inventory.get("eligible"):
            report["retirement_preflight"] = preflight
            _write_json(args.report, report)
            raise RuntimeError(f"Refusing reset: backend {backend} is not eligible for retirement")
    report["retirement_preflight"] = preflight

    for backend in backends:
        labels = cloud_labels.get(backend, [])
        if not labels:
            continue
        client.mutation(
            "identitySync:clearBackendForWorker",
            {
                "embeddingBackend": backend,
                "labels": labels,
                "workerToken": token,
            },
        )
    registry.stores.clear()
    registry.save(args.registry)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["model"]["adaface_model_path"] = str(args.model.resolve())
    _write_json(args.config, config)
    report["applied"] = True
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
