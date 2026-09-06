from __future__ import annotations

from pipeline.validation.experiments.passage_research.scene_geometry import (
    component_bounds_for_object,
)


def test_obj_component_bounds_keep_disconnected_solids_separate(tmp_path) -> None:
    path = tmp_path / "fixture.obj"
    path.write_text(
        "\n".join(
            [
                "o target",
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "f 1 2 3",
                "v 10 0 0",
                "v 11 0 0",
                "v 10 1 0",
                "f 4 5 6",
                "o other",
                "v 100 100 100",
                "v 101 100 100",
                "v 100 101 100",
                "f 7 8 9",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    components = component_bounds_for_object(path, "target")

    assert len(components) == 2
    assert {component.minimum for component in components} == {
        (0.0, 0.0, 0.0),
        (10.0, 0.0, 0.0),
    }
    assert all(component.vertex_count == 3 for component in components)

