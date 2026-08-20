from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import smartcampus.face.research_worker as research_worker
from smartcampus.face.research_worker import (
    ResearchTransportError,
    poll_research_sessions,
    process_research_session,
)


def _report() -> dict[str, object]:
    return {
        "reportVersion": "research-enrollment-v1",
        "session": {"acceptedFrameCount": 18},
        "embeddingBackend": "adaface-test",
        "quality": {"mean": 0.88},
        "strategies": [{"name": "current_7_plus_centroid"}, {"name": "global_weighted_centroid"}],
        "processingCost": {"totalMs": 123.0},
    }


def test_research_worker_publishes_report_without_touching_production_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = {
        "uploaded": True,
        "objectKey": "research-enrollment/session-1/000.jpg",
        "sha256": "a" * 64,
        "timestampMs": 1000,
        "poseBucket": "frontal",
        "guidance": {},
    }

    class Client:
        def __init__(self) -> None:
            self.paths: list[str] = []
            self.saved_report: dict[str, object] | None = None

        def query(self, path, _args):
            self.paths.append(path)
            assert path == "researchEnrollment:getSessionForWorker"
            return {"participantLabel": "participant-1", "frames": [frame]}

        def action(self, path, _args):
            self.paths.append(path)
            if path == "researchR2:verifySourceMediaForWorker":
                return {
                    "sourceMediaState": "verified",
                    "sourceMediaManifestHash": "b" * 64,
                    "results": [{
                        "objectKey": frame["objectKey"],
                        "status": "verified",
                        "sha256": "a" * 64,
                        "sizeBytes": 1,
                    }],
                }
            if path == "researchR2:createFrameDownloadUrls":
                return {"downloads": [{"objectKey": frame["objectKey"], "url": "https://example/frame"}]}
            raise AssertionError(path)

        def mutation(self, path, args):
            self.paths.append(path)
            if path == "researchEnrollment:claimUploadedSessionForWorker":
                return {"claimed": True, "status": "processing"}
            if path == "researchEnrollment:renewProcessingClaimForWorker":
                return {"renewed": True, "status": "processing"}
            if path == "researchEnrollment:saveBenchmarkForWorker":
                self.saved_report = args
                return "benchmark-id"
            if path == "researchEnrollment:updateProcessingStatus":
                assert args["status"] == "completed"
                return None
            raise AssertionError(path)

    def fake_download(*, target: Path, **_kwargs) -> Path:
        target.write_bytes(b"x")
        return target

    monkeypatch.setattr(research_worker, "_download_verified", fake_download)
    monkeypatch.setattr(research_worker, "analyze_research_frame_files", lambda **_kwargs: _report())
    runtime = SimpleNamespace(
        config=object(),
        store_for_config=lambda _config: pytest.fail("research worker must not open a production enrollment store"),
        enrollment_registry=SimpleNamespace(
            replace_store=lambda *_args: pytest.fail("research worker must not replace the production registry")
        ),
    )
    client = Client()

    report = process_research_session(
        client,
        runtime,
        "session-1",
        "token",
        shared_embedder=SimpleNamespace(backend_id="adaface-test"),
        claim_id="claim-id-1234567890",
    )

    assert report["session"]["acceptedFrameCount"] == 18
    assert client.saved_report is not None
    assert client.saved_report["frameCount"] == 18
    assert client.saved_report["strategyCount"] == 2
    assert all(path.startswith("research") for path in client.paths)
    assert client.paths[-2:] == [
        "researchEnrollment:saveBenchmarkForWorker",
        "researchEnrollment:updateProcessingStatus",
    ]


def test_research_transport_failure_returns_claimed_session_to_uploaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutations: list[tuple[str, dict[str, object]]] = []

    class Client:
        def query(self, path, _args):
            assert path == "researchEnrollment:listUploadedSessionsForWorker"
            return [{"_id": "session-1"}]

        def mutation(self, path, args):
            mutations.append((path, args))
            return None

    monkeypatch.setattr(
        research_worker,
        "process_research_session",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ResearchTransportError("temporary R2 failure")),
    )

    with pytest.raises(ResearchTransportError, match="temporary R2 failure"):
        poll_research_sessions(
            Client(),
            SimpleNamespace(),
            "token",
            1,
            shared_embedder=object(),
        )

    assert mutations == [(
        "researchEnrollment:retrySessionForWorker",
        {
            "sessionId": "session-1",
            "claimId": mutations[0][1]["claimId"],
            "workerToken": "token",
        },
    )]
