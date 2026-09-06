from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ComponentBounds:
    component_index: int
    vertex_count: int
    face_count: int
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    centroid: tuple[float, float, float]

    @property
    def span(self) -> tuple[float, float, float]:
        return tuple(high - low for low, high in zip(self.minimum, self.maximum))  # type: ignore[return-value]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.rank: dict[int, int] = {}

    def add(self, item: int) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        rank_left = self.rank[root_left]
        rank_right = self.rank[root_right]
        if rank_left < rank_right:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if rank_left == rank_right:
            self.rank[root_left] += 1


def _parse_face_index(token: str, vertex_count: int) -> int:
    raw = int(token.split("/", 1)[0])
    if raw == 0:
        raise ValueError("OBJ vertex indices are 1-based and may not be zero")
    return raw - 1 if raw > 0 else vertex_count + raw


def component_bounds_for_object(path: Path, object_name: str) -> list[ComponentBounds]:
    """Return connected-component bounds for one OBJ object.

    OBJ exports from STEP often flatten the entire assembly into one named
    object. Connectivity is still useful because individual solids normally
    remain disconnected. This keeps camera-mount inspection deterministic and
    tied to the checked-in physical asset instead of eyeballing screenshots.
    """

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    in_object = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith("o "):
                current = line[2:].strip()
                if in_object and current != object_name:
                    break
                in_object = current == object_name
                continue
            if line.startswith("v "):
                parts = line.split()
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
                continue
            if in_object and line.startswith("f "):
                parts = line.split()[1:]
                face = tuple(_parse_face_index(token, len(vertices)) for token in parts)
                if len(face) >= 3:
                    faces.append(face)

    if not faces:
        raise ValueError(f"OBJ object {object_name!r} has no faces in {path}")

    union_find = _UnionFind()
    face_roots: list[int] = []
    for face in faces:
        for index in face:
            union_find.add(index)
        first = face[0]
        for index in face[1:]:
            union_find.union(first, index)
        face_roots.append(first)

    vertices_by_root: dict[int, set[int]] = {}
    faces_by_root: dict[int, int] = {}
    for face, seed in zip(faces, face_roots):
        root = union_find.find(seed)
        bucket = vertices_by_root.setdefault(root, set())
        bucket.update(face)
        faces_by_root[root] = faces_by_root.get(root, 0) + 1

    components: list[ComponentBounds] = []
    ranked = sorted(
        vertices_by_root.items(),
        key=lambda item: (-len(item[1]), min(item[1])),
    )
    for component_index, (root, indices) in enumerate(ranked):
        points = [vertices[index] for index in indices]
        minimum = tuple(min(point[axis] for point in points) for axis in range(3))
        maximum = tuple(max(point[axis] for point in points) for axis in range(3))
        centroid = tuple(
            sum(point[axis] for point in points) / len(points) for axis in range(3)
        )
        components.append(
            ComponentBounds(
                component_index=component_index,
                vertex_count=len(indices),
                face_count=faces_by_root[root],
                minimum=minimum,  # type: ignore[arg-type]
                maximum=maximum,  # type: ignore[arg-type]
                centroid=centroid,  # type: ignore[arg-type]
            )
        )
    return components


def _payload(items: Iterable[ComponentBounds]) -> list[dict[str, object]]:
    payload: list[dict[str, object]] = []
    for item in items:
        entry = asdict(item)
        entry["span"] = item.span
        payload.append(entry)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("obj", type=Path)
    parser.add_argument("--object", required=True)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    components = component_bounds_for_object(args.obj, args.object)
    report = {
        "source": str(args.obj),
        "object": args.object,
        "component_count": len(components),
        "components": _payload(components[: max(1, args.limit)]),
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()

