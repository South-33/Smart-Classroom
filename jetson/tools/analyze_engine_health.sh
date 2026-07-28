#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import re
import statistics
import subprocess

text = subprocess.run(
    [
        "sudo",
        "-n",
        "journalctl",
        "-u",
        "user@1000.service",
        "--since",
        "2026-07-25 16:24:27",
        "--no-pager",
        "-o",
        "short-iso",
    ],
    check=True,
    capture_output=True,
    text=True,
).stdout
pattern = re.compile(
    r"^(?P<timestamp>.*?) .*source=camera:(?P<camera>\d+)"
    r".*process_fps=(?P<fps>[\d.]+)"
    r".*detect_ms=(?P<detect>[\d.]+)"
    r".*available_mb=(?P<available>\d+)"
    r".*rss_mb=(?P<rss>\d+)",
    re.MULTILINE,
)
rows = [
    {
        "timestamp": match.group("timestamp"),
        "camera": int(match.group("camera")),
        "fps": float(match.group("fps")),
        "detect": float(match.group("detect")),
        "available": int(match.group("available")),
        "rss": int(match.group("rss")),
    }
    for match in pattern.finditer(text)
]
if not rows:
    print("\n".join(line for line in text.splitlines() if "Pipeline health" in line)[:3000])
print(f"health rows={len(rows)}")
for camera in sorted({row["camera"] for row in rows}):
    values = [row for row in rows if row["camera"] == camera]
    print(f"camera {camera} first:")
    for row in values[:3]:
        print(row)
    print(f"camera {camera} latest:")
    for row in values[-3:]:
        print(row)
    for key in ("fps", "detect", "available", "rss"):
        series = [row[key] for row in values]
        print(
            f"  {key}: min={min(series):.2f} median={statistics.median(series):.2f} "
            f"max={max(series):.2f} first={series[0]:.2f} last={series[-1]:.2f}"
        )
PY
