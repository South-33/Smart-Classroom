"""Build the artifacts selected by the production config on this Jetson."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from pipeline.runtime.config import PRODUCTION_CONFIG_PATH, load_production_config
from pipeline.runtime.jetson_performance import JetsonPerformanceLease


OC3_COUNTER_ROOT = Path("/sys/class/hwmon")
OC3_POLL_SECONDS = 0.1


def discover_oc3_counter_paths(root: Path = OC3_COUNTER_ROOT) -> tuple[Path, ...]:
    paths = tuple(sorted(root.glob("hwmon*/oc3_event_cnt")))
    if not paths:
        raise RuntimeError("OC3 hardware overcurrent counter unavailable during model build")
    return paths


def read_oc3_counters(paths: tuple[Path, ...]) -> int:
    try:
        return sum(int(path.read_text(encoding="utf-8").strip()) for path in paths)
    except (OSError, ValueError) as exc:
        raise RuntimeError("OC3 hardware overcurrent counter unreadable during model build") from exc


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    pid = getattr(process, "pid", None)
    if os.name == "posix" and pid is not None:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    else:
        process.terminate()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        if os.name == "posix" and pid is not None:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait(timeout=5.0)


def run_monitored_build(
    command: list[str],
    *,
    oc3_paths: tuple[Path, ...],
    oc3_baseline: int,
    poll_seconds: float = OC3_POLL_SECONDS,
) -> None:
    """Run one model builder and abort immediately if the OC3 counter changes."""

    current = read_oc3_counters(oc3_paths)
    if current != oc3_baseline:
        raise RuntimeError(
            f"OC3 hardware overcurrent changed before model build: "
            f"{oc3_baseline} -> {current}"
        )
    # A separate process group lets the OC3 guard stop any converter/helper
    # subprocesses a builder may launch, not just its Python parent.
    process = subprocess.Popen(command, start_new_session=True)
    try:
        while True:
            returncode = process.poll()
            current = read_oc3_counters(oc3_paths)
            if current != oc3_baseline:
                _stop_process(process)
                raise RuntimeError(
                    f"OC3 hardware overcurrent changed during model build: "
                    f"{oc3_baseline} -> {current}"
                )
            if returncode is not None:
                if returncode != 0:
                    raise subprocess.CalledProcessError(returncode, command)
                return
            time.sleep(max(0.01, float(poll_seconds)))
    except BaseException:
        _stop_process(process)
        raise


def _manifest_path(engine_path: Path) -> Path:
    return engine_path.with_suffix(engine_path.suffix + ".json")


def _candidate_path(output: Path, index: int) -> Path:
    return output.with_name(
        f".{output.stem}.candidate-{os.getpid()}-{index}{output.suffix}"
    )


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    if stat.st_size <= 0:
        return None
    return (stat.st_size, stat.st_mtime_ns)


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(directory: Path) -> None:
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_directory is None:
        return
    fd = os.open(str(directory), os.O_RDONLY | o_directory)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seed_candidate(output: Path, candidate: Path) -> None:
    """Copy the selected plan aside so builders can check it without touching it."""

    output_manifest = _manifest_path(output)
    candidate_manifest = _manifest_path(candidate)
    if output.is_file() and output.stat().st_size > 0:
        shutil.copy2(output, candidate)
    if output_manifest.is_file() and output_manifest.stat().st_size > 0:
        shutil.copy2(output_manifest, candidate_manifest)


def promote_candidate(candidate: Path, output: Path) -> None:
    """Replace a stopped service's engine and manifest, rolling back on failure."""

    candidate_manifest = _manifest_path(candidate)
    output_manifest = _manifest_path(output)
    if not candidate.is_file() or not candidate_manifest.is_file():
        raise RuntimeError(f"Model builder did not produce candidate engine and manifest: {candidate}")
    if candidate.stat().st_size <= 0 or candidate_manifest.stat().st_size <= 0:
        raise RuntimeError(f"Model builder produced an empty engine or manifest: {candidate}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _fsync_file(candidate)
    _fsync_file(candidate_manifest)
    backup = output.with_name(output.name + ".previous")
    backup_manifest = output_manifest.with_name(output_manifest.name + ".previous")
    if backup.exists() or backup_manifest.exists():
        raise RuntimeError(f"Recover the previous model backup before rebuilding: {backup}")
    had_output = output.is_file()
    had_manifest = output_manifest.is_file()
    try:
        if had_output:
            os.replace(output, backup)
        if had_manifest:
            os.replace(output_manifest, backup_manifest)
        os.replace(candidate, output)
        os.replace(candidate_manifest, output_manifest)
        _fsync_dir(output.parent)
    except BaseException:
        # A failed backup rename leaves the original in place. Restore only
        # files actually moved; never delete an untouched selected artifact.
        if backup.is_file():
            os.replace(backup, output)
        elif not had_output:
            output.unlink(missing_ok=True)
        if backup_manifest.is_file():
            os.replace(backup_manifest, output_manifest)
        elif not had_manifest:
            output_manifest.unlink(missing_ok=True)
        raise
    else:
        # If rollback itself fails, retain its backups for recovery.
        backup.unlink(missing_ok=True)
        backup_manifest.unlink(missing_ok=True)
        _fsync_dir(output.parent)


MODEL_COMPONENTS = ("detector", "pose", "adaface", "pad")


def prepare(
    config_path: Path,
    *,
    force: bool = False,
    components: tuple[str, ...] | None = None,
) -> None:
    config_path = config_path.expanduser().resolve()
    selected = load_production_config(config_path)
    model = selected.app.model
    builds = [
        ("detector", "pipeline.detection.build", model.yolo_model, model.yolo_engine_path,
         ["--task", "detect", "--imgsz", str(model.detector_max_side)]),
        ("pose", "pipeline.detection.build", model.topdown_pose_model,
         model.topdown_pose_engine_path, ["--task", "pose", "--imgsz", str(max(model.topdown_pose_input))]),
        ("adaface", "pipeline.recognition.build_adaface", model.adaface_model_path,
         model.adaface_engine_path, []),
    ]
    pad = selected.anti_spoof
    if pad.enabled and pad.runtime == "tensorrt":
        builds.append(("pad", "pipeline.recognition.build_pad", pad.model_path, pad.engine_path, []))
    selected_components = set(MODEL_COMPONENTS if components is None else components)
    unknown = selected_components - set(MODEL_COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown model build component(s): {', '.join(sorted(unknown))}")
    builds = [build for build in builds if build[0] in selected_components]
    if not builds:
        raise ValueError("No selected model components are enabled by production config")
    for _, _, source, output, _ in builds:
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"Selected model is missing: {source}. Sync its weights with -WithModels.")
        if not output:
            raise ValueError(f"Selected model has no engine destination: {source}")
    oc3_paths = discover_oc3_counter_paths()
    oc3_baseline = read_oc3_counters(oc3_paths)
    performance = JetsonPerformanceLease(
        enabled=True,
        initial_gpu_profile="balanced",
        monitor_interval_seconds=0.1,
        overcurrent_paths=oc3_paths,
    )
    if not performance.acquire():
        raise RuntimeError("Could not activate the balanced Jetson model-build profile")
    failed = False
    try:
        for index, (_component, module, source, output, options) in enumerate(builds):
            output_path = Path(output).expanduser().resolve()
            candidate = _candidate_path(output_path, index)
            candidate_manifest = _manifest_path(candidate)
            candidate.unlink(missing_ok=True)
            candidate_manifest.unlink(missing_ok=True)
            seed_candidate(output_path, candidate)
            seeded_signatures = (
                _file_signature(candidate),
                _file_signature(candidate_manifest),
            )
            command = [
                sys.executable, "-m", module,
                "--model", source,
                "--output", str(candidate),
                *options,
            ]
            if force:
                command.append("--force")
            try:
                # Separate processes release CUDA memory between model exports.
                run_monitored_build(
                    command,
                    oc3_paths=oc3_paths,
                    oc3_baseline=oc3_baseline,
                )
                # Recheck after process exit before making its bytes selectable.
                current = read_oc3_counters(oc3_paths)
                if current != oc3_baseline:
                    raise RuntimeError(
                        f"OC3 hardware overcurrent changed after model build: "
                        f"{oc3_baseline} -> {current}"
                    )
                built_signatures = (
                    _file_signature(candidate),
                    _file_signature(candidate_manifest),
                )
                unchanged = (
                    seeded_signatures[0] is not None
                    and seeded_signatures[1] is not None
                    and built_signatures == seeded_signatures
                    and _file_signature(output_path) == seeded_signatures[0]
                    and _file_signature(_manifest_path(output_path)) == seeded_signatures[1]
                )
                if not unchanged:
                    promote_candidate(candidate, output_path)
            finally:
                candidate.unlink(missing_ok=True)
                candidate_manifest.unlink(missing_ok=True)
    except BaseException:
        failed = True
        raise
    finally:
        restored = performance.release()
        if not restored:
            if failed:
                print(
                    "warning: model build failed and the performance profile could not be restored",
                    file=sys.stderr,
                )
            else:
                raise RuntimeError("Model build completed but the performance profile could not be restored")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--component",
        action="append",
        choices=MODEL_COMPONENTS,
        help="Build only this component; repeat to select more than one.",
    )
    args = parser.parse_args()
    prepare(
        args.config,
        force=args.force,
        components=None if args.component is None else tuple(args.component),
    )


if __name__ == "__main__":
    main()
