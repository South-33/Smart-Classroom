"""Windows, ownership and missing evidence must keep their measured meaning."""
import json
import sqlite3
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

import jetson.benchmark.system_trace as system_trace
from jetson.benchmark.system_trace import _cupti_health, _perfetto_health, inspect, query
from jetson.benchmark.trace_report import _power_transitions


def test_shared_scheduler_totals_clip_windows_and_preserve_unknown_coverage():
    from jetson.benchmark.trace_report import _scheduler_summaries

    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            create table process(upid integer,pid integer,name text,cmdline text);
            create table thread(utid integer,tid integer,name text,upid integer,is_idle integer);
            create table sched(ts integer,dur integer,cpu integer,utid integer);
            insert into process values (1,123,'first','first'),(2,123,'reused','reused'),(4,444,'zero','zero');
            insert into thread values (0,0,'idle',null,1),(1,11,'worker',1,0),
                (2,22,'other',2,0),(3,33,'unresolved',999,0),(4,44,'zero',4,0);
            insert into sched values (0,20,0,0),(20,60,0,1),(80,20,0,0),
                (10,30,1,2),(40,30,1,3),(70,50,1,99),(30,-1,2,1),(50,0,3,4);
        """)
        summaries = _scheduler_summaries(db, [(0, 100), (20, 70), (100, 200), (0, 100)])

    whole = summaries[0, 100]
    assert whole["cpu_cores"] == [
        {"cpu": 0, "running_percent": 60.0, "observed_percent": 100.0},
        {"cpu": 1, "running_percent": 60.0, "observed_percent": 60.0},
        {"cpu": 2, "running_percent": None, "observed_percent": 0},
        {"cpu": 3, "running_percent": 0.0, "observed_percent": 0.0},
    ]
    assert [(row["utid"], row["cpu_percent_one_core"]) for row in whole["top_cpu_threads"]] == [
        (1, 60.0), (2, 30.0), (3, 30.0), (4, 0.0),
    ]
    unresolved = whole["top_cpu_threads"][2]
    assert unresolved["upid"] is None and unresolved["pid"] is None
    assert [(row["upid"], row["pid"]) for row in whole["top_cpu_processes"]] == [
        (1, 123), (None, None), (2, 123), (4, 444),
    ]
    clipped = summaries[20, 70]
    assert [(row["utid"], row["cpu_percent_one_core"]) for row in clipped["top_cpu_threads"]] == [
        (1, 100.0), (3, 60.0), (2, 40.0), (4, 0.0),
    ]
    assert clipped["cpu_cores"][1]["observed_percent"] == 100.0
    assert summaries[100, 200]["top_cpu_threads"] == []
    assert all(row["running_percent"] is None for row in summaries[100, 200]["cpu_cores"])


def test_passive_cpu_focus_excludes_command_buffers_and_preserves_missing_evidence():
    from jetson.benchmark.trace_report import _cpu_focus
    cpu = {0: {2: 100}, 2: {1: 20}, 3: {1: 30}, 4: {1: 40}, 8: {2: 100}}
    processes = [{"upid": 1, "name": "worker"}, {"upid": 2, "name": "collector"}]
    markers = [{"name": "command start", "at": .2}, {"name": "command end", "at": .5}]
    start, selection, pid = _cpu_focus(cpu, processes, 0, 1_000_000_000, 100_000_000, markers)
    assert start == .4
    assert "worker (upid 1)" in selection and "command interval" in selection
    assert "not a proved delay cause" in selection
    start, selection, pid = _cpu_focus({}, processes, 0, 1_000_000_000, 100_000_000, markers)
    assert start == .2 and "no complete CPU bins" in selection
    processes[0]["pid"], processes[1]["pid"] = 101, 102
    start, selection, pid = _cpu_focus(cpu, processes, 0, 1_000_000_000, 100_000_000, [], 101)
    assert start == .4 and pid == 101 and "requested stack target" in selection


def test_python_profile_keeps_framework_samples_without_faking_cpu_or_thread_identity(tmp_path):
    from jetson.benchmark.python_profile import summarize
    (tmp_path / "result.json").write_text(json.dumps({"python_profile": {"source_root": "/repo"}}))
    (tmp_path / "python.speedscope.json").write_text(json.dumps({
        "shared": {"frames": [{"name": "route", "file": "/repo/ui/dashboard/server/server.py", "line": 10},
                                {"name": "loads", "file": "/usr/lib/python3.10/json/__init__.py", "line": 30},
                                {"name": "wait", "file": "/usr/lib/python3.10/threading.py", "line": 50}]},
        "profiles": [{"name": "pthread 0xffff", "samples": [[0, 1], [0, 1], [2]], "weights": [.02, .02, .02]}],
    }))
    summary = summarize(tmp_path)
    assert summary["samples"] == 3 and summary["project_samples"] == 2
    assert summary["project_callers"] == [["route", "ui/dashboard/server/server.py", 10, 2]]
    assert summary["project_leaf_functions"] == [["loads", "python3.10/json/__init__.py", 30, 2]]
    assert summary["leaf_functions"][-1] == ["wait", "lib/python3.10/threading.py", 50, 1]
    assert "not CPU percentages" in summary["limits"] and "not native TIDs" in summary["limits"]
    assert summary["read_errors"] is None and not summary["leaf_functions_truncated"]
    (tmp_path / "python-collector.log").write_text("Samples: 3 Errors: 2")
    summary = summarize(tmp_path, limit=1)
    assert summary["read_errors"] == 2 and summary["leaf_functions_truncated"]


def test_python_thread_reader_excludes_venv_callers_and_does_not_invent_time_windows(tmp_path):
    from jetson.benchmark.python_profile import summarize
    (tmp_path / "result.json").write_text(json.dumps({"python_profile": {"source_root": "/repo"}}))
    (tmp_path / "python.speedscope.json").write_text(json.dumps({
        "shared": {"frames": [
            {"name": "infer", "file": "/repo/pipeline/runtime/engine.py", "line": 10},
            {"name": "wait", "file": "/repo/.venv/lib/python3.10/site-packages/torch/cuda/streams.py", "line": 20},
        ]},
        "profiles": [{"name": 'pthread 1 "MainThread"', "samples": [[0, 1], [0]]},
                     {"name": 'pthread 2 "viewer"', "samples": [[1], [1], [1]]}],
    }))
    summary = inspect(tmp_path, python_thread="MainThread")
    assert summary["samples"] == 2 and summary["profiles"] == 1
    assert summary["selected_profile_names"] == ['pthread 1 "MainThread"']
    assert summary["project_callers"] == [["infer", "pipeline/runtime/engine.py", 10, 2]]
    assert summary["leaf_functions"][0][0] == "wait"  # Framework evidence remains visible.
    assert len(summary["available_profiles"]) == 2
    assert summarize(tmp_path, thread="absent")["samples"] == 0
    for options in ({"seconds": 1}, {"start": 1}, {"pid": 123}, {"events": True}, {"work": tmp_path}):
        with pytest.raises(ValueError, match="no source timestamps"):
            inspect(tmp_path, python_thread="MainThread", **options)


def test_native_query_sorts_delayed_packets_without_losing_them(monkeypatch, tmp_path):
    launcher = tmp_path / "trace_processor"
    launcher.write_text("#!/usr/bin/env python3\n")
    monkeypatch.setattr(system_trace, "_tool", lambda name: str(launcher))
    monkeypatch.setattr(system_trace.subprocess, "check_output", lambda *a, **kw: "Perfetto v58.2")
    invoked = []

    def run(command, **kwargs):
        invoked.append(command)
        return SimpleNamespace(stdout='"id"\n1\n2\n')

    monkeypatch.setattr(system_trace.subprocess, "run", run)
    result = query(tmp_path / "system.pftrace", "select id from slice", limit=1)
    assert "--full-sort" in invoked[0]
    assert "limit 2" in invoked[0][-2]
    assert result["rows"] == [["1"]]
    assert result["truncated"] is True


def test_trace_buffer_annotation_is_not_a_writable_setting():
    assert system_trace._buffer_size("7 (expanded: 1408)") == "7"
    assert system_trace._buffer_size("8192") == "8192"
    with pytest.raises(RuntimeError, match="unequal or unknown"):
        system_trace._buffer_size("X")


def test_power_transitions_preserve_missing_samples_and_counter_reset():
    transitions = _power_transitions([
        {"at": 0, "read_end": .003, "oc3_count": 4, "gpu_selected_max_hz": 816000000},
        {"at": .1},  # Missing readings must not invent a zero or tighten the bracket.
        {"at": .2, "read_end": .205, "oc3_count": 5, "gpu_selected_max_hz": 816000000},
        {"at": .3, "read_end": .301, "oc3_count": 5, "gpu_selected_max_hz": 612000000},
        {"at": .4, "oc3_count": 0},
    ])
    assert transitions[0]["observed_between_seconds"] == [0, .205]
    assert transitions[0]["field"] == "oc3_count" and not transitions[0]["counter_reset"]
    assert transitions[1]["field"] == "gpu_selected_max_hz"
    assert transitions[2]["counter_reset"]  # Reset is not a negative current spike.
    assert transitions[2]["observed_between_seconds"][1] is None  # Older rows lack a read-end bound.


def test_trace_window_clips_intervals_and_keeps_perfetto_gpu_evidence(tmp_path, monkeypatch):
    (tmp_path / "result.json").write_text(json.dumps({
        "trace_bounds_ns": [1_000_000_000, 1_050_000_000],
        "gpu_mode": "deep",
        "complete": False,
        "boot_id": "boot-A",
        "application_start_monotonic_ns": 3_005_000_000,
        "application_end_monotonic_ns": 3_045_000_000,
        "cupti_health": {"errors": ["CUPTI dropped records"]},
        "detail": {"io": {}},
    }))
    (tmp_path / "hardware.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {"wall_ns": 99_010_000_000, "monotonic_ns": 3_010_000_000, "gpu_load_raw": 250, "clocks": {"gpu_clock_hz": 816000000}},
        {"wall_ns": 99_040_000_000, "monotonic_ns": 3_040_000_000, "gpu_load_raw": 999},
    )))
    (tmp_path / "kernel.jsonl").write_text(
        json.dumps({"__REALTIME_TIMESTAMP": "10010000", "PRIORITY": "3", "MESSAGE": "regops failed"}) + "\n"
    )
    with closing(sqlite3.connect(tmp_path / "system.sqlite")) as db:
        db.executescript("""
            create table process(upid integer,pid integer,name text,cmdline text,parent_upid integer,start_ts integer,end_ts integer);
            insert into process(upid,pid,name) values(1,77,'application'),(2,88,'application');
            create table thread(utid integer,tid integer,upid integer,name text,is_idle integer);
            insert into thread values(1,101,1,'worker-A',0),(2,102,2,'worker-B',0),(0,0,0,'idle',1);
            create table sched(ts integer,dur integer,cpu integer,utid integer);
            insert into sched values(990000000,20000000,0,1),(1010000000,10000000,0,2),
                                    (1020000000,20000000,0,1),(1000000000,-1,1,1);
            create table thread_state(ts integer,dur integer,utid integer,state text,waker_utid integer);
            insert into thread_state values(1010000000,10000000,1,'R',2);
            create table counter(ts integer,track_id integer,value real);
            insert into counter values(1010000000,4,8192),(1040000000,4,16384);
            create table track(id integer,name text,type text,dimension_arg_set_id integer);
            insert into track values
                (4,'mem.rss','process_counter_track',8),
                (5,null,'thread_execution',9),
                (6,'Channel #1','gpu_render_stage',0),
                (7,'CUDA allocation 0x1000 kind=3 device=0 context=2','process_counter_track_event',23);
            insert into counter values(1012000000,7,8192),(1028000000,7,0);
            create table args(
                id integer primary key,
                arg_set_id integer,key text,int_value integer,string_value text,
                real_value real,display_value text
            );
            insert into args(id,arg_set_id,key,int_value) values
                (1,8,'upid',1),
                (2,9,'utid',1),
                (3,20,'stream',7),
                (4,20,'context_id',2),
                (17,20,'upid',1),
                (18,32,'upid',2),
                (16,23,'upid',1);
            insert into args(id,arg_set_id,key,string_value,display_value) values
                (15,30,'gpu_api','GPU_API_CUDA','GPU_API_CUDA');
            create table slice(
                id integer,ts integer,dur integer,track_id integer,
                category text,name text,arg_set_id integer
            );
            insert into slice values
                (100,1010000000,2000000,5,'','cudaGraphLaunch',30),
                (101,1011000000,20000000,6,null,'kernel',20),
                (105,1015000000,4000000,5,null,'sys_futex',0),
                (104,1013000000,3000000,6,null,'other-process-kernel',32);
            create table flow(id integer,slice_out integer,slice_in integer,trace_id integer,arg_set_id integer);
            insert into flow values(1,100,101,1,0);
            create table stats(name text,severity text,value integer,description text);
            insert into stats values('ftrace_cpu_overrun_end','error',9,'Lost events');
            insert into stats values('traced_buf_trace_writer_packet_loss','data_loss',4,'Lost packets');
            create table clock_snapshot(ts integer,clock_name text,clock_value integer);
            insert into clock_snapshot values(1000000000,'REALTIME',10000000000);
            insert into clock_snapshot values(1000000000,'MONOTONIC',3000000000);
        """)

    result = inspect(tmp_path, start=0.005, seconds=0.025)
    assert [(row["pid"], row["running_ms"]) for row in result["cpu_processes"]] == [(77, 15.0), (88, 10.0)]
    assert result["cpu_cores"] == [{"cpu": 0, "running_ms": 25.0}]
    assert result["thread_states"][0]["state"] == "R"
    assert result["thread_states"][0]["waker_tid"] == 102
    assert result["hardware_samples"]["gpu_load_raw"]["mean"] == 250
    assert result["kernel_warnings"] == [{"message": "regops failed", "count": 1}]
    assert result["memory_counters"][0]["max_value"] == 8192
    assert result["gpu_work"][0]["name"] == "kernel"
    assert result["gpu_work"][0]["stream_id"] == 7
    assert result["gpu_work"][0]["pid"] == 77
    assert {row["pid"] for row in result["gpu_work"]} == {77, 88}
    assert result["complete"] is False
    assert result["capture_health"]["cupti_health"]["errors"]
    assert result["cuda_api"][0]["operation"] == "cudaGraphLaunch"
    assert result["cuda_api"][0]["pid"] == 77
    assert result["syscalls"][0]["process"] == "application"
    assert result["syscalls"][0]["thread"] == "worker-A"
    assert result["syscalls"][0]["name"] == "sys_futex"
    assert result["gpu_flows"][0]["source"] == "cudaGraphLaunch"
    assert result["gpu_flows"][0]["destination"] == "kernel"
    assert result["gpu_flows"][0]["flows"] == 1
    assert result["gpu_flows"][0]["mean_start_minus_api_end_ms"] == -1.0
    assert result["gpu_memory_lifetimes"][0]["address"] == "0x1000"
    assert result["gpu_memory_lifetimes"][0]["bytes"] == 8192
    assert result["gpu_memory_lifetimes"][0]["lifetime_ms"] == 16.0
    assert result["gpu_memory_lifetimes"][0]["stream_id"] is None
    assert "share this Perfetto trace clock" in result["gpu_clock"]

    filtered = inspect(tmp_path, start=0.005, seconds=0.025, pid=77)
    assert [row["pid"] for row in filtered["cpu_processes"]] == [77]
    assert filtered["cuda_api"][0]["pid"] == 77
    assert [row["pid"] for row in filtered["gpu_work"]] == [77]
    events = inspect(tmp_path, start=.005, seconds=.025, pid=77, limit=1, events=True)["events"]
    assert events["rows"][0][:2] == [-15_000_000, 20_000_000]  # Crossing intervals keep original timing.
    assert events["truncated_kinds"] == ["cpu"]  # Busy CPU cannot hide CUDA rows.
    assert events["flows"] == [[100, 101, 5_000_000, 6_000_000]]
    assert any(row[2] == "gpu" and row[5] == 101 for row in events["rows"])
    assert any(row[2] == "syscall" for row in events["rows"])
    assert all(owner["pid"] == 77 for owner in events["owners"].values())
    with pytest.raises(ValueError, match="--seconds"):
        inspect(tmp_path, events=True)
    work = tmp_path / "work"
    work.mkdir()
    (work / "result.json").write_text(json.dumps({
        "clock_alignment": {"boot_id": "boot-A", "anchors": [{"monotonic_ns": 3_000_000_000, "perf_counter_ns": 4_000_000_000,
                                                               "monotonic_uncertainty_ns": 0, "perf_counter_uncertainty_ns": 0}]},
        "measurement_start_wall_ns": 3_000_000_000,
        "counts": {"trace_drops": 1},
    }))
    (work / "stages.jsonl").write_text(json.dumps({
        "stage": "detector", "pid": 77, "tid": 101, "work_id": "77:101:4010000000", "frame_ids": ["run:A:1"],
        "start": {"wall_ns": 4_010_000_000}, "end": {"wall_ns": 4_030_000_000}, "count": 2,
    }) + "\n")
    (work / "scenario.json").write_text(json.dumps({"phase_seconds": .05, "phases": [{"name": "normal"}]}))
    linked = inspect(tmp_path, start=.005, seconds=.025, pid=77, work=work)["work_intervals"]
    assert linked["trace_drops"] == 1
    assert linked["boot_identity_verified"] is True
    assert linked["intervals"][0]["start_seconds"] == .01
    assert linked["intervals"][0]["window_ms"] == 20
    assert linked["intervals"][0]["caller_states_ms"] == [{"state": "R", "interval_ms": 10.0}]
    assert inspect(tmp_path, pid=88, work=work)["work_intervals"]["intervals"] == []
    call_links = inspect(tmp_path, start=.005, seconds=.025, pid=77, work=work, events=True)["cuda_call_links"]
    assert call_links["rows"][0]["gpu_slice_ids"] == [101]
    assert call_links["rows"][0]["frame_ids"] == ["run:A:1"]
    metadata = json.loads((work / "result.json").read_text())
    metadata["clock_alignment"]["anchors"][0]["monotonic_uncertainty_ns"] = 1
    (work / "result.json").write_text(json.dumps(metadata))
    assert not inspect(tmp_path, start=.005, seconds=.025, pid=77, work=work, events=True)["cuda_call_links"]["rows"]
    from jetson.benchmark.trace_report import _brief, report_trace
    report = report_trace(tmp_path, work, start=.005, seconds=.025)
    assert report["capture_complete"] is False  # A rendered chart must not hide capture loss.
    diagnosis = json.loads((tmp_path / "diagnosis.json").read_text())
    assert diagnosis["processes"][0]["cpu_percent_one_core"] == 60
    assert diagnosis["processes"][1]["cpu_percent_one_core"] == 20
    assert diagnosis["work_clock_boot_verified"] is True
    assert {m["name"]:m["at"] for m in diagnosis["markers"]} == {"normal":0,"command start":.005,"command end":.045}
    assert diagnosis["phases"]["normal"]["recorded_cuda_span_percent"] == 40
    assert report["cpu_cores"]["rows"] == [["normal", 0, 80, 80], ["normal", 1, None, 0]]
    assert report["cpu_threads"]["rows"][0][:4] == ["normal", 1, 1, 101]
    assert report["gpu_work"]["rows"][0]["name"] == "kernel"
    assert report["gpu_work"]["rows"][0]["pid"] == 77
    assert report["gpu_flows"]["rows"][0]["source"] == "cudaGraphLaunch"
    assert report["gpu_flows"]["rows"][0]["destination"] == "kernel"
    passive = report_trace(tmp_path, start=.005, seconds=.025)
    assert passive["cpu_threads"]["rows"][0][:4] == ["whole_capture", 1, 1, 101]
    report_trace(tmp_path, work, start=.005, seconds=.025)
    timeline = [json.loads(line) for line in (tmp_path / "timeline.jsonl").read_text().splitlines()]
    interval = next(row for row in timeline if row["type"] == "time")
    assert interval["seconds"] == .05  # Final bins use their actual clipped width.
    assert interval["recorded_cuda_span_percent"] == 40  # Overlapping kernels count once.
    assert interval["runnable_ms"] == {"1": 10}
    detail = json.loads((tmp_path / "detail.json").read_text())
    assert detail["flows"][0]["destination_id"] == 101
    assert detail["gpu"][0]["ts"] == 1_011_000_000  # Raw precision survives export.
    assert not (tmp_path / "report.html").exists()
    assert report["phases"]["rows"][0][5] == 40
    assert report["cpu"]["rows"][0][0] == "normal"
    assert (tmp_path / "brief.json").exists()
    report_trace(tmp_path, work, start=.005, seconds=.025, html=True)
    assert (tmp_path / "report.html").exists()
    # Selecting a worker alone must not repeat the full native census. I/O
    # detail still needs its own worker ranking, distinct from system calls.
    import jetson.benchmark.trace_report as reader
    original_inspect = reader.inspect
    calls = []
    def observed_inspect(*args, **kwargs):
        calls.append(kwargs.get("pid"))
        return original_inspect(*args, **kwargs)
    monkeypatch.setattr(reader, "inspect", observed_inspect)
    capture = json.loads((tmp_path / "result.json").read_text())
    capture["detail"] = {"python": {"pid": 77}}
    (tmp_path / "result.json").write_text(json.dumps(capture))
    report_trace(tmp_path, work, start=.005, seconds=.025)
    assert calls == [None]
    calls.clear()
    capture["detail"]["io"] = {}
    (tmp_path / "result.json").write_text(json.dumps(capture))
    scoped = report_trace(tmp_path, work, start=.005, seconds=.025)
    assert calls == [None, 77]
    assert scoped["wait_followup"]["syscalls"][0]["pid"] == 77
    # An OC event at a phase edge can be absent from both within-phase deltas.
    diagnosis["phases"]["normal"].update(oc3_counter={"first": 0, "last": 0}, gpu_clock_steps_hz=[816000000])
    diagnosis["phases"]["busy"] = {**diagnosis["phases"]["normal"],
                                  "oc3_counter": {"first": 1, "last": 1}, "gpu_clock_steps_hz": [612000000]}
    warning = _brief(tmp_path, diagnosis, {}, .005, .025, False)
    assert any("OC3 changed" in message for message in warning["attention"])
    assert any("GPU clocks varied" in message for message in warning["attention"])
    work_metadata = json.loads((work / "result.json").read_text())
    work_metadata["clock_alignment"]["boot_id"] = "boot-B"
    (work / "result.json").write_text(json.dumps(work_metadata))
    with pytest.raises(ValueError, match="different device boots"):
        inspect(tmp_path, work=work)
    with pytest.raises(ValueError, match="outside"):
        inspect(tmp_path, start=0.1)
    with pytest.raises(ValueError, match="positive"):
        inspect(tmp_path, seconds=float("nan"))

    (tmp_path / "result.json").write_text(json.dumps({
        "trace_bounds_ns": [1_000_000_000, 1_050_000_000],
        "gpu_mode": "none",
    }))
    cpu_only = inspect(tmp_path, start=0.005, seconds=0.025)
    assert cpu_only["cpu_processes"] == result["cpu_processes"]
    assert "gpu_work" not in cpu_only
    assert "Missing CUDA details are not zero work" in cpu_only["gpu_limits"]
    cpu_events = inspect(tmp_path, start=.005, seconds=.025, events=True)["events"]
    assert not cpu_events["flows"] and not any(row[2] == "gpu" for row in cpu_events["rows"])
    assert "Missing GPU data is unknown" in cpu_events["limits"]

    raw = query(tmp_path / "system.sqlite", "select pid,name from process order by pid", limit=1)
    assert raw["columns"] == ["pid", "name"]
    assert raw["rows"] == [[77, "application"]] and raw["truncated"]
    with pytest.raises(ValueError, match="read-only"):
        query(tmp_path / "system.sqlite", "delete from process")
    health = _perfetto_health(tmp_path / "system.sqlite")
    assert {row["name"]: row["value"] for row in health["errors"]} == {
        "ftrace_cpu_overrun_end": 9,
        "traced_buf_trace_writer_packet_loss": 4,
    }


def test_cupti_loss_summary_is_required_and_zero(tmp_path):
    log = tmp_path / "application.log"
    assert _cupti_health(log)["errors"] == ["CUPTI activity loss summary is missing"]
    log.write_text("==INJECTION== activity loss summary: dropped_records=0 query_errors=0\n")
    assert _cupti_health(log) == {
        "process_summaries": [{"dropped_records": 0, "query_errors": 0}],
        "dropped_records": 0,
        "query_errors": 0,
        "errors": [],
    }
    log.write_text("==INJECTION== activity loss summary: dropped_records=3 query_errors=1\n")
    assert _cupti_health(log)["errors"] == [
        "CUPTI dropped 3 activity records",
        "CUPTI loss accounting failed 1 times",
    ]
    log.write_text("==INJECTION== WARNING: memory activity with invalid timestamp\n"
                   "==INJECTION== activity loss summary: dropped_records=0 query_errors=0\n")
    assert 'invalid timestamp' in _cupti_health(log)["errors"][0]


def test_gpu_memory_lifetimes_keep_reused_address_cycles(tmp_path):
    with closing(sqlite3.connect(tmp_path / "system.sqlite")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            create table process(upid integer,pid integer,name text);
            insert into process values(1,77,'application');
            create table track(id integer,name text,type text,dimension_arg_set_id integer);
            insert into track values(
                7,'CUDA allocation 0x1000 kind=3 device=0 context=2','process_counter_track_event',23
            );
            create table args(arg_set_id integer,key text,int_value integer);
            insert into args values(23,'upid',1);
            create table counter(ts integer,track_id integer,value real);
            insert into counter values
                (1010000000,7,8192),(1020000000,7,0),
                (1030000000,7,4096),(1045000000,7,0);
        """)
        lifetimes, open_count = system_trace._gpu_memory_lifetimes(
            db, 1_000_000_000, 1_050_000_000, 77, 1_000_000_000, 10
        )

    assert open_count == 0
    assert {(row["bytes"], row["lifetime_ms"]) for row in lifetimes} == {
        (8192, 10.0),
        (4096, 15.0),
    }


def test_privileged_gpu_command_keeps_user_workers_writable(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "pwd",
        SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_name="jetsonnum")),
    )
    monkeypatch.setattr(system_trace.os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setattr(system_trace.os, "getgid", lambda: 1000, raising=False)
    monkeypatch.setattr(system_trace.shutil, "which", lambda name: "/venv/bin/python" if name == "python" else None)
    monkeypatch.setattr(system_trace.Path, "home", classmethod(lambda cls: tmp_path))

    command, user = system_trace._privileged_gpu_command(
        ["python", "-m", "jetson.benchmark", "run"],
        tmp_path / "libperfetto_cuda_injection.so",
    )

    assert user == "jetsonnum"
    assert "SMARTCAMPUS_BENCHMARK_SERVICE_USER=jetsonnum" in command
    assert "SMARTCAMPUS_BENCHMARK_JOB_TRACE=1" in command
    assert "INJECTION_LOW_OVERHEAD=1" not in command
    assert "SMARTCAMPUS_CUDA_GRAPH_ENVELOPES=0" in command
    envelope, _ = system_trace._privileged_gpu_command(
        ["python"], tmp_path / "libperfetto_cuda_injection.so", graph_envelopes=True,
    )
    assert "SMARTCAMPUS_CUDA_GRAPH_ENVELOPES=1" in envelope
    control, _ = system_trace._privileged_gpu_command(
        ["python"], tmp_path / "libperfetto_cuda_injection.so", job_links=False,
    )
    assert "SMARTCAMPUS_BENCHMARK_JOB_TRACE=0" in control
    assert command[-8:] == [
        "/bin/sh",
        "-c",
        'umask 0002; exec "$@"',
        "smartcampus-gpu-trace",
        "/venv/bin/python",
        "-m",
    ] + ["jetson.benchmark", "run"]
