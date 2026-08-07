"""Run the SmartCampus production engine."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import signal
import sys

os.environ.setdefault("MALLOC_ARENA_MAX", "2")
# ByteTrack's Kalman filter works on tiny matrices. Letting BLAS fan those
# operations across every Orin CPU core is much slower than one thread and
# leaves TensorRT's launch/postprocess work starved after the first person.
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "garbage_collection_threshold:0.80,max_split_size_mb:128",
)

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.edge.engine import ProductionEngine  # noqa: E402
from smartcampus.logging_config import configure_application_logging  # noqa: E402
from smartcampus.preview_ipc import default_ipc_dir  # noqa: E402


logger = logging.getLogger("smartcampus.production_engine")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SmartCampus production engine")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / ".codex" / "jetson_production_config.json",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT_DIR / "data" / "runtime" / "enrollment_registry.json",
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--camera-a", type=int)
    parser.add_argument("--camera-b", type=int)
    parser.add_argument("--preview-fps", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_application_logging()
    engine = ProductionEngine(
        config_path=args.config.expanduser().resolve(),
        registry_path=args.registry.expanduser().resolve(),
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        camera_a=args.camera_a,
        camera_b=args.camera_b,
        preview_fps=args.preview_fps,
    )
    signal.signal(signal.SIGINT, engine.request_stop)
    signal.signal(signal.SIGTERM, engine.request_stop)
    try:
        engine.run()
    except Exception as exc:
        logger.critical("Production engine failed: %s", exc, exc_info=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
