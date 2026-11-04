from __future__ import annotations

from collections.abc import Sequence

from pipeline.passage.training.classroom_scene import (
    CLASSROOM_REFERENCE,
    reference_classroom,
)
from pipeline.passage.training.geometry import (
    SURFACE_INTERIOR_SUBDIVISIONS,
)


def dense_detector_surface(
    points: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], ...]:
    """Scalar reference for the active vectorized detector-surface densification."""

    source = tuple(tuple(float(value) for value in point[:3]) for point in points)
    if not source:
        return ()
    centroid = tuple(
        sum(point[axis] for point in source) / len(source)
        for axis in range(3)
    )
    dense = list(source)
    for point in source:
        for subdivision in range(1, SURFACE_INTERIOR_SUBDIVISIONS + 1):
            fraction = subdivision / (SURFACE_INTERIOR_SUBDIVISIONS + 1)
            dense.append(
                tuple(
                    point[axis] + (centroid[axis] - point[axis]) * fraction
                    for axis in range(3)
                )
            )
    return tuple(dense)
