from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from jetson.deploy import prepare_models


def _selected(tmp_path: Path, *, pad_enabled: bool = True):
    names = ("detect.pt", "pose.pt", "face.pt", "pad.onnx")
    paths = [str(tmp_path / name) for name in names]
    return SimpleNamespace(
        app=SimpleNamespace(model=SimpleNamespace(
            yolo_model=paths[0],
            yolo_engine_path=str(tmp_path / "detect.engine"),
            detector_max_side=640,
            topdown_pose_model=paths[1],
            topdown_pose_engine_path=str(tmp_path / "pose.engine"),
            topdown_pose_input=(384, 640),
            adaface_model_path=paths[2],
            adaface_engine_path=str(tmp_path / "face.engine"),
        )),
        anti_spoof=SimpleNamespace(
            enabled=pad_enabled,
            runtime="tensorrt",
            model_path=paths[3],
            engine_path=str(tmp_path / "pad.engine"),
        ),
    )


@pytest.mark.parametrize("pad_enabled", [True, False])
def test_prepare_builds_selected_models_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pad_enabled: bool,
) -> None:
    selected = _selected(tmp_path, pad_enabled=pad_enabled)
    paths = [tmp_path / name for name in ("detect.pt", "pose.pt", "face.pt", "pad.onnx")]
    for path in paths[:(4 if pad_enabled else 3)]:
        path.write_bytes(b"selected source")
    selected_configs = []
    calls = []
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("82", encoding="utf-8")
    lease_events = []

    class Lease:
        def acquire(self):
            lease_events.append("acquire")
            return True

        def release(self):
            lease_events.append("release")
            return True

    def read_config(config_path):
        selected_configs.append(config_path)
        return selected

    def launch(command, **kwargs):
        assert kwargs["oc3_baseline"] == 82
        calls.append(command)
        candidate = Path(command[command.index("--output") + 1])
        candidate.write_bytes(b"engine")
        candidate.with_suffix(candidate.suffix + ".json").write_text(
            "{}", encoding="utf-8"
        )

    monkeypatch.setattr(prepare_models, "load_production_config", read_config)
    monkeypatch.setattr(
        prepare_models, "discover_oc3_counter_paths", lambda: (counter,)
    )
    monkeypatch.setattr(
        prepare_models,
        "JetsonPerformanceLease",
        lambda **kwargs: (
            lease_events.append(
                (kwargs["initial_gpu_profile"], kwargs["monitor_interval_seconds"])
            )
            or Lease()
        ),
    )
    monkeypatch.setattr(prepare_models, "run_monitored_build", launch)
    config = tmp_path / "config.json"
    prepare_models.prepare(config, force=True)

    assert selected_configs == [config.resolve()]
    assert [command[2] for command in calls] == [
        "pipeline.detection.build",
        "pipeline.detection.build",
        "pipeline.recognition.build_adaface",
        *(["pipeline.recognition.build_pad"] if pad_enabled else []),
    ]
    assert [command[command.index("--model") + 1] for command in calls] == [
        str(path) for path in paths[:(4 if pad_enabled else 3)]
    ]
    assert all(command[-1] == "--force" for command in calls)
    assert lease_events == [("balanced", 0.1), "acquire", "release"]


def test_prepare_rejects_missing_source_before_starting_any_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _selected(tmp_path)
    for name in ("detect.pt", "pose.pt", "pad.onnx"):
        (tmp_path / name).write_bytes(b"selected source")
    monkeypatch.setattr(prepare_models, "load_production_config", lambda _: selected)
    calls = []
    monkeypatch.setattr(
        prepare_models,
        "discover_oc3_counter_paths",
        lambda: pytest.fail("source validation must happen before OC3 setup"),
    )
    monkeypatch.setattr(
        prepare_models,
        "run_monitored_build",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    with pytest.raises(FileNotFoundError, match="face.pt"):
        prepare_models.prepare(tmp_path / "config.json")
    assert calls == []


def test_monitored_build_terminates_on_oc3_increase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("82", encoding="utf-8")

    class Process:
        terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pytest.fail("graceful termination should be enough")

    process = Process()
    popen_kwargs = {}

    def popen(_command, **kwargs):
        popen_kwargs.update(kwargs)
        return process

    monkeypatch.setattr(prepare_models.subprocess, "Popen", popen)
    monkeypatch.setattr(
        prepare_models.time,
        "sleep",
        lambda _seconds: counter.write_text("83", encoding="utf-8"),
    )

    with pytest.raises(RuntimeError, match="82 -> 83"):
        prepare_models.run_monitored_build(
            ["builder"],
            oc3_paths=(counter,),
            oc3_baseline=82,
            poll_seconds=0.01,
        )
    assert process.terminated is True
    assert popen_kwargs["start_new_session"] is True


@pytest.mark.parametrize("failure_step", [1, 2, 3, 4, 5])
def test_candidate_promotion_rolls_back_both_files_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_step: int,
) -> None:
    output = tmp_path / "model.engine"
    output_manifest = output.with_suffix(".engine.json")
    output.write_bytes(b"old-engine")
    output_manifest.write_bytes(b"old-manifest")
    candidate = tmp_path / ".model.candidate.engine"
    candidate_manifest = candidate.with_suffix(".engine.json")
    candidate.write_bytes(b"new-engine")
    candidate_manifest.write_bytes(b"new-manifest")
    real_replace = prepare_models.os.replace
    calls = 0

    def replace(source, destination):
        nonlocal calls
        calls += 1
        if calls == failure_step or (failure_step == 5 and calls == 4):
            raise OSError("simulated promotion failure")
        real_replace(source, destination)

    monkeypatch.setattr(prepare_models.os, "replace", replace)

    with pytest.raises(OSError, match="promotion failure"):
        prepare_models.promote_candidate(candidate, output)
    if failure_step == 5:
        assert output.with_name(output.name + ".previous").read_bytes() == b"old-engine"
        assert output_manifest.with_name(output_manifest.name + ".previous").read_bytes() == b"old-manifest"
        candidate.write_bytes(b"next-engine")
        with pytest.raises(RuntimeError, match="Recover the previous model backup"):
            prepare_models.promote_candidate(candidate, output)
    else:
        assert output.read_bytes() == b"old-engine"
        assert output_manifest.read_bytes() == b"old-manifest"


def test_seed_candidate_does_not_alias_selected_engine(tmp_path: Path) -> None:
    output = tmp_path / "model.engine"
    output_manifest = output.with_suffix(".engine.json")
    output.write_bytes(b"selected-engine")
    output_manifest.write_bytes(b"selected-manifest")
    candidate = tmp_path / ".model.candidate.engine"

    prepare_models.seed_candidate(output, candidate)
    candidate.write_bytes(b"changed-candidate")
    candidate.with_suffix(".engine.json").write_bytes(b"changed-manifest")

    assert output.read_bytes() == b"selected-engine"
    assert output_manifest.read_bytes() == b"selected-manifest"


def test_promote_candidate_rejects_empty_engine_or_manifest(tmp_path: Path) -> None:
    output = tmp_path / "model.engine"
    candidate = tmp_path / ".model.candidate.engine"
    candidate_manifest = candidate.with_suffix(".engine.json")
    candidate.write_bytes(b"")
    candidate_manifest.write_bytes(b"{}")

    with pytest.raises(RuntimeError, match="empty engine or manifest"):
        prepare_models.promote_candidate(candidate, output)


def test_prepare_skips_promoting_unchanged_current_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _selected(tmp_path, pad_enabled=False)
    detector = tmp_path / "detect.pt"
    detector.write_bytes(b"selected source")
    output = tmp_path / "detect.engine"
    output_manifest = output.with_suffix(".engine.json")
    output.write_bytes(b"existing-engine")
    output_manifest.write_bytes(b'{"current": true}')
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("82", encoding="utf-8")

    class Lease:
        def acquire(self):
            return True

        def release(self):
            return True

    monkeypatch.setattr(prepare_models, "load_production_config", lambda _: selected)
    monkeypatch.setattr(prepare_models, "discover_oc3_counter_paths", lambda: (counter,))
    monkeypatch.setattr(prepare_models, "JetsonPerformanceLease", lambda **_kwargs: Lease())
    monkeypatch.setattr(prepare_models, "run_monitored_build", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        prepare_models,
        "promote_candidate",
        lambda *_a, **_kw: pytest.fail("unchanged current engine must not be replaced"),
    )

    prepare_models.prepare(tmp_path / "config.json", components=("detector",))
    assert output.read_bytes() == b"existing-engine"
    assert output_manifest.read_bytes() == b'{"current": true}'


def test_prepare_refuses_build_when_balanced_profile_cannot_activate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _selected(tmp_path, pad_enabled=False)
    for name in ("detect.pt", "pose.pt", "face.pt"):
        (tmp_path / name).write_bytes(b"selected source")
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("82", encoding="utf-8")

    class Lease:
        def acquire(self):
            return False

        def release(self):
            pytest.fail("an unacquired lease must not be released")

    monkeypatch.setattr(prepare_models, "load_production_config", lambda _: selected)
    monkeypatch.setattr(
        prepare_models, "discover_oc3_counter_paths", lambda: (counter,)
    )
    monkeypatch.setattr(prepare_models, "JetsonPerformanceLease", lambda **_kwargs: Lease())
    monkeypatch.setattr(
        prepare_models,
        "run_monitored_build",
        lambda *_args, **_kwargs: pytest.fail("build must not start"),
    )

    with pytest.raises(RuntimeError, match="balanced Jetson model-build profile"):
        prepare_models.prepare(tmp_path / "config.json")


def test_prepare_can_build_only_detector_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _selected(tmp_path)
    detector = tmp_path / "detect.pt"
    detector.write_bytes(b"selected source")
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("82", encoding="utf-8")
    calls = []

    class Lease:
        def acquire(self):
            return True

        def release(self):
            return True

    def build(command, **_kwargs):
        calls.append(command)
        candidate = Path(command[command.index("--output") + 1])
        candidate.write_bytes(b"engine")
        candidate.with_suffix(candidate.suffix + ".json").write_text(
            "{}", encoding="utf-8"
        )

    monkeypatch.setattr(prepare_models, "load_production_config", lambda _: selected)
    monkeypatch.setattr(
        prepare_models, "discover_oc3_counter_paths", lambda: (counter,)
    )
    monkeypatch.setattr(prepare_models, "JetsonPerformanceLease", lambda **_kwargs: Lease())
    monkeypatch.setattr(prepare_models, "run_monitored_build", build)

    prepare_models.prepare(
        tmp_path / "config.json",
        components=("detector",),
    )

    assert len(calls) == 1
    assert calls[0][2] == "pipeline.detection.build"
    assert calls[0][calls[0].index("--model") + 1] == str(detector)


def test_prepare_rejects_disabled_selected_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _selected(tmp_path, pad_enabled=False)
    monkeypatch.setattr(prepare_models, "load_production_config", lambda _: selected)

    with pytest.raises(ValueError, match="No selected model components"):
        prepare_models.prepare(
            tmp_path / "config.json",
            components=("pad",),
        )
