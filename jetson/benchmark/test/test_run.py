"""Keep benchmark claims honest and protect pilot restoration."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from jetson.benchmark import run as benchmark
from jetson.benchmark.report import summarize, compare_runs
from pipeline.production.config import PRODUCTION_CONFIG_PATH, check_production_config
from pipeline.production.pose.yolo_pose_frame import PoseFrameDetections
from pipeline.production.recognition.pose_face_crop import PoseEnrollmentDetector, PoseFaceCalibration


def test_synthetic_enrollment_reaches_real_crop(tmp_path):
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(benchmark.SCENARIO.read_text()),trace)
        selected = check_production_config(PRODUCTION_CONFIG_PATH)
        detector = PoseEnrollmentDetector(SimpleNamespace(input_size=(640,384)),selected.app.face,
            PoseFaceCalibration(),person_confidence=selected.app.model.person_confidence)
        frame = scene.frame(np.zeros((384,640,3),dtype=np.uint8),0)
        prepared = detector.prepare_detection_batch([frame])
        boxes,points = scene.geometry(prepared[0].shape[:2],1,1)
        result = detector.finish_prepared_detection_batch([frame],prepared,
            [PoseFrameDetections(boxes,np.array([.99]),points)])
        assert result[0][0] is not None, result[0][1]
        assert result[0][0].aligned.shape == (112,112,3)
    finally:
        trace.close()


def test_semantic_adapter_keeps_actual_work(tmp_path):
    calls = []
    owner = SimpleNamespace(infer=lambda frames: calls.extend(frames) or [1])
    trace = benchmark.Trace(tmp_path)
    try:
        scene = benchmark.Scene(json.loads(benchmark.SCENARIO.read_text()),trace)
        benchmark.wrap(trace,scene,owner,"infer","model",lambda output,*_: [output[0]+1])
        assert owner.infer(["a","b"]) == [2]
        assert calls == ["a","b"]
        assert trace.counts["model"] == 2
        assert trace.counts["synthetic_model"] == 2
    finally:
        trace.close()


@pytest.mark.parametrize("failed",[False,True])
@pytest.mark.parametrize("initial",[(benchmark.UNITS[0],benchmark.UNITS[3]),(benchmark.UNITS[3],)])
def test_restore_preserves_previous_service_state(tmp_path,monkeypatch,failed,initial):
    active = set(initial)
    previous = list(active)
    def systemctl(args,**_):
        action = args[2]
        if action == "is-active":
            return SimpleNamespace(returncode=0 if args[-1] in active else 3)
        if failed and action == "start" and initial[0] in args[3:]:
            return SimpleNamespace(returncode=1)
        if action == "start":
            active.update(args[3:])
            if benchmark.UNITS[3] in args[3:]:active.add(benchmark.UNITS[0])
        else:
            active.difference_update(args[3:])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark.subprocess,"run",systemctl)
    services = benchmark.PilotServices(tmp_path/"services.json")
    services.active = previous
    active.clear()
    if failed:
        with pytest.raises(RuntimeError,match="restore"):
            services.restore()
    else:
        services.restore()
        assert active == set(previous)
    assert json.loads(services.state_path.read_text())["restored"] is not failed


def test_pause_handles_terminal_starting_engine(tmp_path,monkeypatch):
    active = set(benchmark.UNITS)
    def systemctl(args,**_):
        action = args[2]
        if action == "is-active":
            return SimpleNamespace(returncode=0 if args[-1] in active else 3)
        units = args[3:]
        if action == "start":
            active.update(units)
            if benchmark.UNITS[3] in units:
                active.add(benchmark.UNITS[0])
        else:
            active.difference_update(units)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark.subprocess,"run",systemctl)
    monkeypatch.setattr(benchmark.os,"getpgrp",benchmark.os.getpid,raising=False)
    monkeypatch.setattr(benchmark,"process_identity",lambda _: 1)
    monkeypatch.setattr(benchmark.Path,"read_text",lambda *_: "test-boot")
    with benchmark.PilotServices(tmp_path/"services.json"):
        assert active == set(benchmark.UNITS[3:])
    assert active == set(benchmark.UNITS)


def empty_run(root,workload):
    root.mkdir()
    (root/"result.json").write_text(json.dumps({"scope":"synthetic", "counts":{},"scenario_sha256":workload,
        "semantic_replacements":[],"omitted":[],"added_costs":[]}))
    (root/"scenario.json").write_text(json.dumps({"phases":[{"name":"normal","faces":1,"enrollment_images":8}]}))
    (root/"services.json").write_text('{"restored":true}')
    (root/"resources.jsonl").write_text("")
    (root/"stages.jsonl").write_text("")
    return root


def test_empty_evidence_cannot_claim_coverage_or_comparison(tmp_path):
    first = empty_run(tmp_path/"reference","same")
    second = empty_run(tmp_path/"candidate","different")
    summary,_,_ = summarize(first)
    assert not summary["coverage_complete"]
    assert any("enrollment" in item for item in summary["missing_work"])
    assert not compare_runs(first,second)["comparable"]


def test_report_rejects_camera_stall_and_another_engine(tmp_path):
    root = empty_run(tmp_path/"run","same")
    result = json.loads((root/"result.json").read_text())
    result["run_id"] = "benchmark"
    (root/"result.json").write_text(json.dumps(result))
    resources = [{"wall_ns":index,"phase":"normal","cpu_percent":10,"gpu_percent":20,
                  "memory":{"memory_used_bytes":1},"status_run_id":owner,
                  "streams":{"A":{"processed":{"current_2s":rate}},"B":{"processed":{"current_2s":30}}}}
                 for index,owner,rate in ((1,"benchmark",30),(2,"pilot",0))]
    (root/"resources.jsonl").write_text("\n".join(map(json.dumps,resources)))
    summary,_,_ = summarize(root)
    assert not summary["phases"]["normal"]["coverage"]["camera_A"]
    assert not summary["phases"]["normal"]["coverage"]["engine_owner"]


def test_new_run_requires_recovery_of_interrupted_service_state(tmp_path,monkeypatch):
    monkeypatch.setattr(benchmark.Path,"home",lambda:tmp_path)
    monkeypatch.setitem(sys.modules,"fcntl",SimpleNamespace(flock=lambda *_:None,LOCK_EX=1,LOCK_NB=2))
    previous = tmp_path/"previous"
    previous.mkdir()
    state = previous/"services.json"
    state.write_text('{"restored":false}')
    with benchmark.device_lock(previous):
        pass
    with pytest.raises(RuntimeError,match="needs recovery"):
        with benchmark.device_lock(tmp_path/"next"):
            pytest.fail("Interrupted run was ignored")
    state.write_text('{"restored":true}')
    with benchmark.device_lock(tmp_path/"next"):
        pass


def test_recording_rate_uses_written_pairs_and_keeps_missing_video_unknown(tmp_path):
    root = empty_run(tmp_path/"run","same")
    result = json.loads((root/"result.json").read_text())
    result.update(run_id="benchmark",measurement_start_wall_ns=1_000_000_000)
    (root/"result.json").write_text(json.dumps(result))
    scenario = json.loads((root/"scenario.json").read_text())
    scenario["phase_seconds"] = 2
    (root/"scenario.json").write_text(json.dumps(scenario))
    session = root/"recordings"/"session"
    session.mkdir(parents=True)
    (session/"manifest.json").write_text(json.dumps({"dropped_pairs":1,"timing":{
        "index_file":"timing.jsonl","anchor":{"monotonic_ns":"1000000000"}}}))
    (session/"timing.jsonl").write_text("\n".join(json.dumps({"engine_run_id":owner,
        "recorded_monotonic_offset_ms":offset}) for owner,offset in
        (("benchmark",100),("benchmark",1100),("pilot",1500),("benchmark",2100))))
    events = [{"stage":stage,"phase":"normal","count":1,
               "start":{"wall_ns":1,"thread_cpu_ns":1},
               "end":{"wall_ns":2,"thread_cpu_ns":2}} for stage in ("detector","pose")]
    (root/"stages.jsonl").write_text("\n".join(map(json.dumps,events)))
    for slot in ("a","b"):
        (session/f"camera_{slot}.mp4").write_bytes(b"saved")
    summary,_,saved_events = summarize(root)
    assert saved_events == events
    assert summary["phases"]["normal"]["recording_written_pairs"] == 2
    assert summary["phases"]["normal"]["recording_written_fps"] == 1
    assert summary["phases"]["normal"]["recording_pair_gap_ms"]["max"] == 1000
    assert summary["recording_dropped_pairs"] == 1
    (session/"camera_b.mp4").unlink()
    summary,_,_ = summarize(root)
    assert summary["recording_written_pairs"] == 0
    assert not summary["coverage_complete"]
