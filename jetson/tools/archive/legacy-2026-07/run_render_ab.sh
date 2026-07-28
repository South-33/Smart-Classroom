#!/usr/bin/env bash
set -euo pipefail
restore_engine() { systemctl --user start smartcampus-engine.service || true; }
trap restore_engine EXIT
systemctl --user stop smartcampus-engine.service
python tools/benchmark_headless_dual_camera.py \
  --warmup 8 --duration 20 --render-overlays \
  --output output/jetson_dual_rendered.json
python tools/benchmark_headless_dual_camera.py \
  --warmup 8 --duration 20 \
  --output output/jetson_dual_detached.json
