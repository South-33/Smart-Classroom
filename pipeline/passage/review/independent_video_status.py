"""Read-only partial verification of a bound native-video review batch.

Missing receipts do not imply that a reviewer is still running. This command
never launches reviews and does not decide whether a verified verdict passes
the experiment's scientific gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.passage.review.independent_video import _inputs, verify_case
from pipeline.passage.training.source_binding import sha256_file


def status(manifest_path: Path, output: Path) -> dict:
    manifest, digest, _ = _inputs(manifest_path)
    rows = []
    for case in manifest['cases']:
        folder = output.resolve() / case['id']
        path = folder / 'receipt.json'
        row = {'id': case['id']}
        if not path.exists():
            row['state'] = 'incomplete' if folder.exists() else 'not_started'
        else:
            try:
                receipt = verify_case(folder, case, digest, manifest['schema']['sha256'])
                row.update(state='verified', receipt_sha256=sha256_file(path),
                           native_video_calls=receipt['trajectory']['video_view_calls'],
                           review=receipt['review'])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(state='unverified', error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    if _inputs(manifest_path)[1] != digest:
        raise ValueError('manifest changed during review status')
    return dict(manifest_sha256=digest, cases=rows,
                all_verified=all(row['state'] == 'verified' for row in rows),
                verified_count=sum(row['state'] == 'verified' for row in rows),
                new_reviews=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(status(args.manifest, args.output), indent=2))


if __name__ == '__main__':
    main()
