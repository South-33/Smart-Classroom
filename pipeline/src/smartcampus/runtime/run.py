"""Run the SmartCampus production engine from the tracked production config."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import signal

ROOT_DIR = Path(__file__).resolve().parents[4]

from smartcampus.runtime_env import configure_inference_process_environment

configure_inference_process_environment()

from smartcampus.logging_config import configure_application_logging  # noqa: E402
from smartcampus.pipeline_contract import check_config_payload  # noqa: E402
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


def assert_canonical_production_config(config_path: Path) -> None:
    """Fail closed before importing models when the live stack is off-contract."""

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Production config must be a JSON object")
    result = check_config_payload(payload)
    if result["canonical"]:
        return
    passage = payload.get("passage")
    if isinstance(passage, dict) and passage.get("qualification_only") is True:
        if (
            passage.get("enabled") is True
            and str(passage.get("mode", "")).strip().lower() == "active_residual"
            and str(passage.get("model_path") or "").strip()
            and str(passage.get("proposer_model_path") or "").strip()
            and str(passage.get("scorer_path") or "").strip()
        ):
            # Hardware qualification must exercise the real engine without making
            # the research candidate canonical production. Re-check the complete
            # production contract after normalizing only the Passage-specific
            # fields back to the currently canonical pilot shape. Deployment and
            # ordinary runtime configs still see the unmodified payload and remain
            # fail-closed on active_residual.
            qualification_payload = dict(payload)
            normalized_passage = dict(passage)
            normalized_passage["mode"] = "pilot"
            normalized_passage.pop("proposer_model_path", None)
            normalized_passage.pop("scorer_path", None)
            normalized_passage.pop("qualification_only", None)
            qualification_payload["passage"] = normalized_passage
            qualification_result = check_config_payload(qualification_payload)
            if qualification_result["canonical"]:
                return
    issues = "; ".join(str(issue) for issue in result["issues"])
    raise RuntimeError(f"production pipeline contract is not canonical: {issues}")


def main() -> None:
    args = parse_args()
    configure_application_logging()
    try:
        config_path = args.config.expanduser().resolve()
        assert_canonical_production_config(config_path)
        # Camera readers reimport this entry point under multiprocessing spawn.
        # Keep model dependencies in the engine process, out of capture children.
        from smartcampus.runtime.engine import ProductionEngine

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
