from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.config import GuestMemoryConfig, load_config_payload  # noqa: E402
from smartcampus.guest_memory import GuestMemoryStore  # noqa: E402
from smartcampus.identity import EnrollmentRegistry, EnrollmentStore  # noqa: E402
from smartcampus.profile_quality import (  # noqa: E402
    embedding_profiles_from_enrollment_records,
    embedding_profiles_from_guest_profiles,
    rate_enrollment_record,
    rate_guest_profile,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Rate curated face-ID templates for guest or enrollment profiles.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json", help="SmartCampus config JSON.")
    parser.add_argument(
        "--guest-memory",
        type=Path,
        default=ROOT_DIR / "data" / "runtime" / "guest_memory.json",
        help="Guest memory JSON to rate.",
    )
    parser.add_argument("--enrollment", type=Path, help="Single enrollment-store JSON to rate or compare against.")
    parser.add_argument(
        "--enrollment-registry",
        type=Path,
        default=ROOT_DIR / "data" / "runtime" / "enrollment_registry.json",
        help="Enrollment registry JSON to rate or compare against.",
    )
    parser.add_argument("--backend", help="Only rate enrollment records for one embedding backend.")
    parser.add_argument("--label", help="Only rate one label.")
    parser.add_argument("--include-enrollment", action="store_true", help="Also rate enrollment identities.")
    parser.add_argument("--curate-dry-run", action="store_true", help="Show curation recommendations without writing files.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    config = _load_guest_config(args.config)
    guest_store = GuestMemoryStore.load(args.guest_memory, config=config) if args.guest_memory.exists() else GuestMemoryStore(config=config)
    enrollment_stores = _load_enrollment_stores(args.enrollment, args.enrollment_registry, args.backend)

    guest_comparisons = embedding_profiles_from_guest_profiles(guest_store.profiles)
    enrollment_comparisons = []
    for enrollment_store in enrollment_stores:
        enrollment_comparisons.extend(embedding_profiles_from_enrollment_records(enrollment_store.records))
    comparisons = guest_comparisons + enrollment_comparisons

    reports = []
    for profile in guest_store.profiles:
        if args.label and args.label not in {profile.label, profile.guest_id}:
            continue
        reports.append(rate_guest_profile(profile, config=config, comparison_profiles=comparisons))

    if args.include_enrollment:
        for enrollment_store in enrollment_stores:
            for record in enrollment_store.records:
                if args.label and args.label != record.label:
                    continue
                reports.append(rate_enrollment_record(record, config=config, comparison_profiles=comparisons))

    if args.json:
        print(json.dumps([report.to_payload() for report in reports], indent=2))
    else:
        _print_reports([report.to_payload() for report in reports], curate_dry_run=args.curate_dry_run)
    return 0


def _load_guest_config(path: Path) -> GuestMemoryConfig:
    if not path.exists():
        return GuestMemoryConfig()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return load_config_payload(payload).guest_memory


def _load_enrollment_stores(
    enrollment_path: Path | None,
    registry_path: Path,
    backend: str | None,
) -> list[EnrollmentStore]:
    if enrollment_path is not None:
        store = EnrollmentStore.load(enrollment_path)
        if backend is not None and store.embedding_backend != backend:
            return []
        return [store]
    if not registry_path.exists():
        return []
    registry = EnrollmentRegistry.load(registry_path)
    return [
        store for store_backend, store in sorted(registry.stores.items())
        if backend is None or store_backend == backend
    ]


def _print_reports(reports: list[dict[str, Any]], *, curate_dry_run: bool = False) -> None:
    if not reports:
        print("No profiles found.")
        return
    for report in reports:
        print(f"{report['label']}: {report['score_10']}/10 {report['status']} ({report['sample_count']} samples)")
        print(f"  cohesion={report['cohesion']} coverage={report['coverage']} separation={report['separation_score']}")
        if report["nearest_other_label"] is not None:
            print(f"  nearest={report['nearest_other_label']} sim={report['nearest_other_similarity']}")
        if report["needs"]:
            print(f"  needs: {', '.join(report['needs'])}")
        if report["duplicate_groups"]:
            print(f"  duplicates: {report['duplicate_groups']}")
        if report["outlier_indices"]:
            print(f"  outliers: {report['outlier_indices']}")
        print(f"  best: {report['best_indices']}")
        print(f"  curated: {report['curated_indices']}")
        if curate_dry_run:
            removed = [index for index in range(report["sample_count"]) if index not in set(report["curated_indices"])]
            print(f"  would_keep_count: {len(report['curated_indices'])}")
            print(f"  would_remove_count: {len(removed)}")
            if removed:
                print(f"  would_remove: {removed}")


if __name__ == "__main__":
    raise SystemExit(main())
