"""Run the SmartCampus production engine from the tracked production config."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import signal

ROOT_DIR = Path(__file__).resolve().parents[4]

from smartcampus.runtime_env import configure_inference_process_environment

configure_inference_process_environment()

from smartcampus.logging_config import configure_application_logging  # noqa: E402
from smartcampus.runtime.preview_ipc import default_ipc_dir  # noqa: E402


logger = logging.getLogger("smartcampus.production_engine")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SmartCampus production engine")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT_DIR / "data" / "runtime" / "enrollment_registry.json",
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    return parser.parse_args()


def main() -> None:
    # Camera readers reimport this entry point under multiprocessing spawn.
    # Keep model dependencies in the engine process, out of capture children.
    from smartcampus.runtime.engine import ProductionEngine

    args = parse_args()
    configure_application_logging()
    engine = ProductionEngine(
        config_path=args.config.expanduser().resolve(),
        registry_path=args.registry.expanduser().resolve(),
        ipc_dir=args.ipc_dir.expanduser().resolve(),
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
