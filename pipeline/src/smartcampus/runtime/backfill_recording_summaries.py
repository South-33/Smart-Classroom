from __future__ import annotations

import argparse
from pathlib import Path

from .automatic_recording import default_automatic_recordings_dir
from .recording_sessions import build_recording_review_summary, load_manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build compact searchable metadata for existing SmartCampus recordings."
    )
    parser.add_argument("--root", type=Path, default=default_automatic_recordings_dir())
    parser.add_argument("--day", default="", help="Optional YYYYMMDD day prefix")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    prefix = str(args.day or "").replace("-", "").strip()
    pattern = f"{prefix}_*/manifest.json" if prefix else "*/manifest.json"
    updated = 0
    skipped = 0
    active_skipped = 0
    failed = 0
    for manifest_path in sorted(root.glob(pattern)):
        session_dir = manifest_path.parent
        try:
            manifest = load_manifest(session_dir)
            if str(manifest.get("state") or "").casefold() == "recording" and not manifest.get("finished_at"):
                active_skipped += 1
                continue
            summary = manifest.get("review_summary")
            if (
                not args.force
                and isinstance(summary, dict)
                and int(summary.get("version") or 0) >= 1
            ):
                skipped += 1
                continue
            build_recording_review_summary(session_dir)
            updated += 1
        except (OSError, ValueError, TypeError) as exc:
            failed += 1
            print(f"failed {session_dir.name}: {type(exc).__name__}: {exc}", flush=True)

    print(
        "recording summary backfill "
        f"root={root} updated={updated} skipped={skipped} active_skipped={active_skipped} failed={failed}",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
