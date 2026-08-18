from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Mapping

from ..config import AppConfig, load_config_payload
from ..pipeline_contract import CANONICAL_FACE_PATH_MODE


PRODUCTION_CONFIG_VERSION = 1
PRODUCTION_SECTIONS = frozenset(
    {
        "version",
        "model",
        "face",
        "face_quality",
        "camera",
        "recognition",
        "engine",
        "preview",
        "enrollment",
        "passage",
        "resources",
    }
)


@dataclass(frozen=True, slots=True)
class EnginePolicy:
    # Leave a small delivery-jitter margin while using the measured idle
    # headroom. 1.0 remains a diagnostic ceiling, not the production default.
    pair_rate_fraction: float = 0.98
    camera_stale_seconds: float = 0.25


@dataclass(frozen=True, slots=True)
class RecognitionPolicy:
    """Production face-candidate policy.

    Live recognition reuses the existing YOLO keypoints without another face
    detector. SCRFD remains owned by guided enrollment; experimental face-path
    comparisons belong in the replay harness, not the appliance config.
    """

    face_path_mode: str = CANONICAL_FACE_PATH_MODE
    pose_calibration_path: str | None = None
    pose_min_keypoint_confidence: float = 0.45
    pose_min_eye_span_ratio: float = 0.025
    pose_max_nose_offset_ratio: float | None = 0.58
    pose_max_calibration_disagreement_ratio: float | None = None
    max_face_attempts_per_batch: int = 1

    def __post_init__(self) -> None:
        if self.face_path_mode != CANONICAL_FACE_PATH_MODE:
            raise ValueError(
                f"recognition.face_path_mode must be {CANONICAL_FACE_PATH_MODE!r}"
            )
        if not 0.0 < self.pose_min_keypoint_confidence <= 1.0:
            raise ValueError("recognition pose keypoint confidence must be in (0, 1]")
        if self.pose_min_eye_span_ratio < 0.0:
            raise ValueError("recognition pose eye span ratio must be non-negative")
        if self.max_face_attempts_per_batch < 1:
            raise ValueError("recognition max face attempts per batch must be positive")
        for name, value in (
            ("pose_max_nose_offset_ratio", self.pose_max_nose_offset_ratio),
            (
                "pose_max_calibration_disagreement_ratio",
                self.pose_max_calibration_disagreement_ratio,
            ),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"recognition {name} must be non-negative")


@dataclass(frozen=True, slots=True)
class PreviewPolicy:
    fps: float = 10.0
    max_width: int = 960
    max_height: int = 540


@dataclass(frozen=True, slots=True)
class EnrollmentPolicy:
    poll_seconds: float = 2.0
    max_pending_sessions: int = 1


@dataclass(frozen=True, slots=True)
class PassagePolicy:
    """Production policy for the optional two-camera passage subsystem."""

    enabled: bool = False
    shadow_only: bool = True
    minimum_transition_ms: float = 100.0
    maximum_transition_ms: float = 8_000.0
    maximum_lateral_delta: float = 0.35
    minimum_confidence: float = 0.70
    pending_ttl_ms: float = 12_000.0
    model_path: str | None = None
    sequence_seconds: float = 4.0
    sample_hz: float = 15.0
    # Camera-plane endpoint zones used by the production, model-free handoff
    # detector.  Each tuple is (min_x, max_x, min_foot_y, max_foot_y,
    # min_box_height), all normalized to the camera image.
    handoff_zones: dict[str, tuple[float, float, float, float, float]] = field(
        default_factory=lambda: {
            "inside": (0.0, 0.45, 0.80, 1.05, 0.55),
            "outside": (0.62, 1.0, 0.80, 1.05, 0.50),
        }
    )
    doorway_lines: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if self.maximum_transition_ms <= self.minimum_transition_ms:
            raise ValueError("passage maximum_transition_ms must exceed minimum_transition_ms")
        if self.pending_ttl_ms < self.maximum_transition_ms:
            raise ValueError("passage pending_ttl_ms must cover maximum_transition_ms")
        if self.enabled and set(self.handoff_zones) != {"inside", "outside"}:
            raise ValueError(
                "enabled passage requires handoff_zones for inside and outside"
            )


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    memory_warning_mib: int = 1024
    memory_critical_mib: int = 512


@dataclass(frozen=True, slots=True)
class ProductionConfig:
    app: AppConfig
    raw: dict[str, Any]
    recognition: RecognitionPolicy
    engine: EnginePolicy
    preview: PreviewPolicy
    enrollment: EnrollmentPolicy
    passage: PassagePolicy
    resources: ResourcePolicy


def _section(payload: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = payload.get(name) or {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _bounded_float(
    section: Mapping[str, Any],
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
) -> float:
    value = float(section.get(name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _bounded_int(
    section: Mapping[str, Any],
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    value = int(section.get(name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def production_payload_from_legacy(payload: Mapping[str, Any]) -> dict[str, Any]:
    """One-time projection from the experiment-era config into the live schema."""
    source = dict(payload)
    camera = _section(source, "camera")
    recognition = _section(source, "recognition")
    profiles = _section(camera, "profiles")
    for value in profiles.values():
        if not isinstance(value, dict):
            continue
        legacy_role = value.pop("doorway_role", None)
        if legacy_role and "role" not in value:
            value["role"] = legacy_role
    camera["profiles"] = profiles
    source["camera"] = camera
    app = load_config_payload(source)
    return {
        "version": PRODUCTION_CONFIG_VERSION,
        "model": asdict(app.model),
        "face": asdict(app.face),
        "face_quality": asdict(app.face_quality),
        "camera": asdict(app.camera),
        "recognition": {
            "face_path_mode": str(
                recognition.get("face_path_mode", CANONICAL_FACE_PATH_MODE)
            ).strip().lower(),
            "pose_calibration_path": recognition.get("pose_calibration_path"),
            "pose_min_keypoint_confidence": float(
                recognition.get("pose_min_keypoint_confidence", 0.45)
            ),
            "pose_min_eye_span_ratio": float(
                recognition.get("pose_min_eye_span_ratio", 0.025)
            ),
            "pose_max_nose_offset_ratio": recognition.get(
                "pose_max_nose_offset_ratio", 0.58
            ),
            "pose_max_calibration_disagreement_ratio": recognition.get(
                "pose_max_calibration_disagreement_ratio"
            ),
            "max_face_attempts_per_batch": int(
                recognition.get("max_face_attempts_per_batch", 1)
            ),
        },
        "engine": {
            "pair_rate_fraction": 0.98,
            "camera_stale_seconds": 0.25,
        },
        "preview": {
            "fps": 10.0,
            "max_width": 960,
            "max_height": 540,
        },
        "enrollment": {
            "poll_seconds": 2.0,
            "max_pending_sessions": 1,
        },
            "passage": {
                "enabled": False,
                "shadow_only": True,
            "minimum_transition_ms": 100.0,
            "maximum_transition_ms": 8000.0,
            "maximum_lateral_delta": 0.35,
            "minimum_confidence": 0.70,
            "pending_ttl_ms": 12000.0,
                "model_path": None,
                "sequence_seconds": 4.0,
                "sample_hz": 15.0,
                "handoff_zones": {
                    "inside": [0.0, 0.45, 0.80, 1.05, 0.55],
                    "outside": [0.62, 1.0, 0.80, 1.05, 0.50],
                },
                "doorway_lines": {},
            },
        "resources": {
            "memory_warning_mib": 1024,
            "memory_critical_mib": 512,
        },
    }


def apply_model_overrides(
    config: ProductionConfig,
    overrides: Mapping[str, Any] | None,
    *,
    base_dir: str | Path,
) -> ProductionConfig:
    """Return a validated production config with explicit runtime model overrides.

    This is intentionally model-only: camera, recognition, passage, and resource
    policy continue to come from the real production config used for the live run.
    """
    if not overrides:
        return config
    raw = deepcopy(config.raw)
    model = _section(raw, "model")
    model.update(dict(overrides))
    raw["model"] = model
    app_payload = {
        name: _section(raw, name)
        for name in ("model", "face", "face_quality", "camera")
    }
    app = load_config_payload(app_payload, base_dir=Path(base_dir).expanduser().resolve())
    return replace(config, app=app, raw=raw)


def load_production_config(path: str | Path) -> ProductionConfig:
    config_path = Path(path).expanduser().resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Production config must be a JSON object")
    version = int(payload.get("version") or 0)
    if version != PRODUCTION_CONFIG_VERSION:
        raise ValueError(
            f"Production config version must be {PRODUCTION_CONFIG_VERSION}; "
            "run pipeline/migrate_config.py once"
        )
    unknown = sorted(set(payload) - PRODUCTION_SECTIONS)
    if unknown:
        raise ValueError(f"Unsupported production config section(s): {', '.join(unknown)}")

    # The shared leaf parser remains the camera/model calibration truth.
    app_payload = {
        name: _section(payload, name)
        for name in ("model", "face", "face_quality", "camera")
    }
    app = load_config_payload(app_payload, base_dir=config_path.parent)

    engine = _section(payload, "engine")
    recognition = _section(payload, "recognition")
    preview = _section(payload, "preview")
    enrollment = _section(payload, "enrollment")
    passage = _section(payload, "passage")
    resources = _section(payload, "resources")
    recognition_policy = RecognitionPolicy(
        face_path_mode=str(
            recognition.get("face_path_mode", CANONICAL_FACE_PATH_MODE)
        ).strip().lower(),
        pose_calibration_path=_optional_model_path(
            config_path,
            recognition.get("pose_calibration_path"),
        ),
        pose_min_keypoint_confidence=float(
            recognition.get("pose_min_keypoint_confidence", 0.45)
        ),
        pose_min_eye_span_ratio=float(
            recognition.get("pose_min_eye_span_ratio", 0.025)
        ),
        pose_max_nose_offset_ratio=(
            None
            if recognition.get("pose_max_nose_offset_ratio", 0.58) is None
            else float(recognition.get("pose_max_nose_offset_ratio", 0.58))
        ),
        pose_max_calibration_disagreement_ratio=(
            None
            if recognition.get("pose_max_calibration_disagreement_ratio") is None
            else float(recognition["pose_max_calibration_disagreement_ratio"])
        ),
        max_face_attempts_per_batch=int(
            recognition.get("max_face_attempts_per_batch", 1)
        ),
    )
    if recognition_policy.pose_calibration_path is not None and not Path(
        recognition_policy.pose_calibration_path
    ).is_file():
        raise ValueError(
            "recognition.pose_calibration_path does not exist: "
            f"{recognition_policy.pose_calibration_path}"
        )

    return ProductionConfig(
        app=app,
        raw=payload,
        recognition=recognition_policy,
        engine=EnginePolicy(
            pair_rate_fraction=_bounded_float(
                engine,
                "pair_rate_fraction",
                0.98,
                minimum=0.5,
                maximum=1.0,
            ),
            camera_stale_seconds=_bounded_float(
                engine,
                "camera_stale_seconds",
                0.25,
                minimum=0.1,
                maximum=5.0,
            ),
        ),
        preview=PreviewPolicy(
            fps=_bounded_float(preview, "fps", 10.0, minimum=1.0, maximum=20.0),
            max_width=_bounded_int(
                preview,
                "max_width",
                960,
                minimum=320,
                maximum=1920,
            ),
            max_height=_bounded_int(
                preview,
                "max_height",
                540,
                minimum=180,
                maximum=1080,
            ),
        ),
        enrollment=EnrollmentPolicy(
            poll_seconds=_bounded_float(
                enrollment,
                "poll_seconds",
                2.0,
                minimum=0.5,
                maximum=60.0,
            ),
            max_pending_sessions=_bounded_int(
                enrollment,
                "max_pending_sessions",
                1,
                minimum=1,
                maximum=1,
            ),
        ),
        passage=PassagePolicy(
            enabled=bool(passage.get("enabled", False)),
            shadow_only=bool(passage.get("shadow_only", True)),
            minimum_transition_ms=_bounded_float(
                passage,
                "minimum_transition_ms",
                100.0,
                minimum=0.0,
                maximum=30_000.0,
            ),
            maximum_transition_ms=_bounded_float(
                passage,
                "maximum_transition_ms",
                8_000.0,
                minimum=100.0,
                maximum=60_000.0,
            ),
            maximum_lateral_delta=_bounded_float(
                passage,
                "maximum_lateral_delta",
                0.35,
                minimum=0.0,
                maximum=1.0,
            ),
            minimum_confidence=_bounded_float(
                passage,
                "minimum_confidence",
                0.70,
                minimum=0.0,
                maximum=1.0,
            ),
            pending_ttl_ms=_bounded_float(
                passage,
                "pending_ttl_ms",
                12_000.0,
                minimum=100.0,
                maximum=120_000.0,
            ),
            model_path=_optional_model_path(config_path, passage.get("model_path")),
            sequence_seconds=_bounded_float(
                passage,
                "sequence_seconds",
                4.0,
                minimum=1.0,
                maximum=10.0,
            ),
            sample_hz=_bounded_float(
                passage,
                "sample_hz",
                15.0,
                minimum=2.0,
                maximum=30.0,
            ),
            handoff_zones=_passage_handoff_zones(passage.get("handoff_zones")),
            doorway_lines=_passage_doorway_lines(passage.get("doorway_lines")),
        ),
        resources=ResourcePolicy(
            memory_warning_mib=_bounded_int(
                resources,
                "memory_warning_mib",
                1024,
                minimum=256,
                maximum=4096,
            ),
            memory_critical_mib=_bounded_int(
                resources,
                "memory_critical_mib",
                512,
                minimum=128,
                maximum=2048,
            ),
        ),
    )


def _optional_model_path(config_path: Path, value: object) -> str | None:
    raw = "" if value is None else str(value).strip()
    return None if not raw else str((config_path.parent / raw).resolve())


def _passage_doorway_lines(
    value: object,
) -> dict[str, tuple[float, float, float, float]]:
    """Validate per-view normalized doorway calibration lines."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("passage.doorway_lines must be an object")
    lines: dict[str, tuple[float, float, float, float]] = {}
    for role, points in value.items():
        normalized_role = str(role).casefold()
        if normalized_role not in {"inside", "outside"}:
            raise ValueError("passage.doorway_lines supports inside and outside only")
        if not isinstance(points, (list, tuple)) or len(points) != 4:
            raise ValueError(f"passage.doorway_lines.{role} must contain four values")
        line = tuple(float(item) for item in points)
        if any(item < 0.0 or item > 1.0 for item in line):
            raise ValueError(f"passage.doorway_lines.{role} values must be normalized 0..1")
        if line[:2] == line[2:]:
            raise ValueError(f"passage.doorway_lines.{role} points must differ")
        lines[normalized_role] = line  # type: ignore[assignment]
    return lines


def _passage_handoff_zones(
    value: object,
) -> dict[str, tuple[float, float, float, float, float]]:
    """Validate the normalized camera-plane endpoint zones.

    The defaults are the zones measured by the first labelled doorway replay.
    They are intentionally explicit in the production schema so a site can
    calibrate them without changing engine code.
    """
    if value is None:
        value = {
            "inside": [0.0, 0.45, 0.80, 1.05, 0.55],
            "outside": [0.62, 1.0, 0.80, 1.05, 0.50],
        }
    if not isinstance(value, Mapping):
        raise ValueError("passage.handoff_zones must be an object")
    zones: dict[str, tuple[float, float, float, float, float]] = {}
    for role, values in value.items():
        normalized_role = str(role).casefold()
        if normalized_role not in {"inside", "outside"}:
            raise ValueError("passage.handoff_zones supports inside and outside only")
        if not isinstance(values, (list, tuple)) or len(values) != 5:
            raise ValueError(
                f"passage.handoff_zones.{role} must contain five values"
            )
        minimum_x, maximum_x, minimum_foot_y, maximum_foot_y, minimum_box_height = (
            float(item) for item in values
        )
        if not 0.0 <= minimum_x < maximum_x <= 1.0:
            raise ValueError(
                f"passage.handoff_zones.{role} x range must be normalized and non-empty"
            )
        if not 0.0 <= minimum_foot_y < maximum_foot_y <= 1.05:
            raise ValueError(
                f"passage.handoff_zones.{role} foot range must be normalized and non-empty"
            )
        if not 0.0 < minimum_box_height <= 1.0:
            raise ValueError(
                f"passage.handoff_zones.{role} minimum_box_height must be 0..1"
            )
        zones[normalized_role] = (
            minimum_x,
            maximum_x,
            minimum_foot_y,
            maximum_foot_y,
            minimum_box_height,
        )
    return zones
