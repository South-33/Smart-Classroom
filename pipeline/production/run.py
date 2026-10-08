"""Run the SmartCampus production engine from the tracked production config."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import signal

ROOT_DIR = Path(__file__).resolve().parents[2]

from pipeline.production.runtime_env import configure_inference_process_environment

configure_inference_process_environment()

from pipeline.production.logging_config import configure_application_logging  # noqa: E402
from pipeline.production.config import check_production_config, PRODUCTION_CONFIG_PATH  # noqa: E402
from pipeline.production.preview.ipc import default_ipc_dir  # noqa: E402


DEFAULT_REGISTRY_PATH = ROOT_DIR / "data" / "runtime" / "enrollment_registry.json"

logger = logging.getLogger("smartcampus.production_engine")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SmartCampus production engine")
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_application_logging()
    try:
        config_path = args.config.expanduser().resolve()
        check_production_config(config_path)
        # Camera readers reimport this entry point under multiprocessing spawn.
        # Keep model dependencies in the engine process, out of capture children.
        from pipeline.production.engine import ProductionEngine

        engine = ProductionEngine(
            config_path=config_path,
            registry_path=args.registry.expanduser().resolve(),
            ipc_dir=args.ipc_dir.expanduser().resolve(),
        )
        signal.signal(signal.SIGINT, engine.request_stop)
        signal.signal(signal.SIGTERM, engine.request_stop)
        engine.run()
    except Exception as exc:
        logger.critical("Production engine failed: %s", exc, exc_info=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
