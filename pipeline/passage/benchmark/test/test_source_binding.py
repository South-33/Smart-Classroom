from pathlib import Path

import pytest

from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    source_bindings,
)


@pytest.mark.parametrize("scored_runtime_only", [False, True])
def test_source_binding_keeps_scope_and_detects_drift(tmp_path: Path, scored_runtime_only: bool) -> None:
    runtime = {
        "pipeline/passage/model.py",
        "pipeline/passage/training/scenes/example/scene.json",
        "pipeline/tracking/config.yaml",
        "pipeline/detection/config.yml",
        "pipeline/runtime/types.py",
    }
    broader = {"pipeline/runtime/config.json", "pipeline/runtime/worker.py", "dev.ps1"}
    excluded = {
        f"pipeline/passage/{directory}/nested/generated.py"
        for directory in ("test", "tests", "experiment", "output", "tmp", "data", "__pycache__")
    } | {"pipeline/passage/nested/output/generated.yml", "pipeline/passage/notes.txt"}
    for name in runtime | broader | excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")

    def bind():
        return source_bindings(tmp_path, scored_runtime_only=scored_runtime_only)

    expected = bind()
    assert set(expected) == runtime | (set() if scored_runtime_only else broader)
    for name in excluded:
        (tmp_path / name).write_text("changed", encoding="utf-8")
    require_stable_source_binding(expected, root=tmp_path, scored_runtime_only=scored_runtime_only)

    (tmp_path / "pipeline/passage/model.py").write_text("changed", encoding="utf-8")
    (tmp_path / "pipeline/tracking/config.yaml").unlink()
    (tmp_path / "pipeline/passage/added.py").write_text("new", encoding="utf-8")
    with pytest.raises(RuntimeError) as exc:
        require_stable_source_binding(expected, root=tmp_path, scored_runtime_only=scored_runtime_only)
    assert "changed=pipeline/passage/model.py" in str(exc.value)
    assert "added=pipeline/passage/added.py" in str(exc.value)
    assert "removed=pipeline/tracking/config.yaml" in str(exc.value)
