"""Recording settings shared by the recorder and appliance benchmark."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
import json
import math
import os
from pathlib import Path
from typing import Mapping

GIB = 1024**3


def default_automatic_recordings_dir() -> Path:
    # Keep the existing archive until all media readers have moved together.
    return Path(__file__).resolve().parents[3] / "output" / "automatic_recordings"


def _validation_audit_clock_seconds(value: str, *, allow_24: bool = False) -> int:
    parts = str(value).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid validation-audit local clock {value!r}; expected HH:MM")
    try:
        hour, minute = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"invalid validation-audit local clock {value!r}; expected HH:MM") from exc
    if allow_24 and hour == 24 and minute == 0:
        return 24 * 60 * 60
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError(f"invalid validation-audit local clock {value!r}; expected HH:MM")
    return hour * 60 * 60 + minute * 60

def _validation_audit_window_bounds(value: str) -> tuple[int, int]:
    parts = str(value).strip().split("-")
    if len(parts) != 2:
        raise ValueError(
            f"invalid validation-audit local window {value!r}; expected HH:MM-HH:MM"
        )
    start = _validation_audit_clock_seconds(parts[0])
    end = _validation_audit_clock_seconds(parts[1], allow_24=True)
    if end <= start:
        raise ValueError(
            f"validation-audit local window must end after it starts on the same day: {value!r}"
        )
    return start, end


@dataclass(frozen=True, slots=True)
class AutomaticRecordingPolicy:
    root: Path
    background_fps: float = 2.0
    event_fps: float = 15.0
    degraded_event_fps: float = 5.0
    background_chunk_seconds: float = 30.0
    pre_roll_chunks: int = 2
    event_chunk_seconds: float = 60.0
    event_post_roll_seconds: float = 10.0
    validation_audit_interval_seconds: float = 900.0
    validation_audit_duration_seconds: float = 60.0
    validation_audit_jitter_seconds: float = 300.0
    validation_audit_min_retention_seconds: float = 7 * 24 * 60 * 60
    validation_audit_require_passage_input_usable: bool = False
    validation_audit_output_width: int = 0
    validation_audit_output_height: int = 0
    # Optional predeclared local-time sampling scope. ISO weekdays are 1=Mon
    # through 7=Sun. Empty weekdays means every day; empty windows means all
    # day. A fixed UTC offset is intentional for this installed-camera site so
    # the acquisition claim does not depend on host timezone configuration.
    validation_audit_local_utc_offset_minutes: int = 0
    validation_audit_weekdays: tuple[int, ...] = ()
    validation_audit_local_windows: tuple[str, ...] = ()
    status_poll_seconds: float = 0.25
    retention_check_seconds: float = 1800.0
    health_suspend_seconds: float = 30.0
    temperature_degrade_c: float = 65.0
    temperature_suspend_c: float = 70.0
    recording_reserve_bytes: int = 24 * GIB
    enabled: bool = True
    origins: dict[str, str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        width = int(self.validation_audit_output_width)
        height = int(self.validation_audit_output_height)
        if (width == 0) != (height == 0):
            raise ValueError(
                "validation audit output width and height must both be zero or both be set"
            )
        if width < 0 or height < 0:
            raise ValueError("validation audit output dimensions cannot be negative")
        offset = int(self.validation_audit_local_utc_offset_minutes)
        if offset < -12 * 60 or offset > 14 * 60:
            raise ValueError("validation audit local UTC offset must be between -720 and +840 minutes")
        weekdays = tuple(int(value) for value in self.validation_audit_weekdays)
        if len(set(weekdays)) != len(weekdays) or any(value < 1 or value > 7 for value in weekdays):
            raise ValueError("validation audit weekdays must be unique ISO weekdays 1..7")
        for window in self.validation_audit_local_windows:
            _validation_audit_window_bounds(window)
        if int(self.pre_roll_chunks) < 1:
            raise ValueError("pre-roll chunks must be at least one")


    @classmethod
    def from_config(cls, path: str | Path | None = None, *, environment: Mapping[str, str] | None = None) -> "AutomaticRecordingPolicy":
        from pipeline.production.config import PRODUCTION_CONFIG_PATH

        config_path = Path(path or PRODUCTION_CONFIG_PATH).resolve()
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        section = payload.get("recording", {})
        if not isinstance(section, dict):
            raise ValueError("recording must be an object")
        defaults = cls(root=default_automatic_recordings_dir())
        known = {item.name for item in fields(cls)} - {"origins"}
        unknown = set(section) - known
        if unknown:
            raise ValueError(f"Unknown recording settings: {', '.join(sorted(unknown))}")
        values = {name: getattr(defaults, name) for name in known}
        values.update(section)
        origins = {name: "config" if name in section else "default" for name in known}
        # Transitional reader for existing device settings. The installer never
        # rewrites these numbers. New selections belong in the production config.
        overrides = os.environ if environment is None else environment
        for name in known:
            suffix = {"event_post_roll_seconds": "POST_ROLL_SECONDS", "recording_reserve_bytes": "RESERVE_GIB"}.get(name, name.upper())
            key = "SMARTCAMPUS_RECORDING_" + suffix
            if key in overrides and overrides[key].strip():
                values[name] = overrides[key].strip()
                if name == "recording_reserve_bytes":
                    values[name] = int(values[name]) * GIB
                origins[name] = "environment:" + key
        for name,value in list(values.items()):
            default = getattr(defaults, name)
            if isinstance(default, bool):
                value = str(value).lower() not in {"0", "false", "no", "off"}
            elif isinstance(default, tuple):
                value = value.split(",") if isinstance(value, str) else value
                value = tuple(sorted({int(item) for item in value})) if name.endswith("weekdays") else tuple(str(item).strip() for item in value)
            elif isinstance(default, Path):
                value = Path(value).expanduser()
                if not value.is_absolute():
                    value = (config_path.parent / value).resolve()
            else:
                value = type(default)(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"recording.{name} must be finite and non-negative")
            values[name] = value
        values["validation_audit_jitter_seconds"] = min(values["validation_audit_jitter_seconds"], max(0.0, values["validation_audit_interval_seconds"] - values["validation_audit_duration_seconds"] - 1.0))
        return cls(**values, origins=origins)

    @classmethod
    def from_environment(cls) -> "AutomaticRecordingPolicy":
        return cls.from_config()

    def payload(self) -> dict:
        result = asdict(self)
        result["root"] = str(self.root)
        return result
