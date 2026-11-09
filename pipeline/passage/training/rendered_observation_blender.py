"""Blender worker for the offline rendered-observation Passage pilot.

This module is executed by Blender, not the SmartCampus Python environment.
It owns only RGB generation from a bound physical route specification. The
host process owns perception, tracking, Passage replay and reporting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector


def _args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    return parser.parse_args(argv)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, float(fraction))) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _frame_set(scene, value: float) -> None:
    base = math.floor(float(value))
    scene.frame_set(base, subframe=float(value) - base)


def _make_glass_transmissive() -> None:
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.name not in {"fixed_glass", "display_glass"}:
            continue
        material = bpy.data.materials.new(obj.name + "_rendered_observation_glass")
        material.use_nodes = True
        material.diffuse_color = (0.8, 0.9, 1.0, 0.12)
        principled = material.node_tree.nodes.get("Principled BSDF")
        if principled is not None:
            principled.inputs["Base Color"].default_value = (0.8, 0.9, 1.0, 1.0)
            principled.inputs["Roughness"].default_value = 0.1
            transmission = principled.inputs.get("Transmission Weight") or principled.inputs.get("Transmission")
            if transmission is not None:
                transmission.default_value = 0.95
        obj.data.materials.clear()
        obj.data.materials.append(material)


def _root_position(armature, root_bone) -> Vector:
    return armature.matrix_world @ root_bone.head


def _renderable_actor_height(imported: list[object]) -> float:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    z_values: list[float] = []
    for obj in imported:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        z_values.extend(
            float((evaluated.matrix_world @ Vector(corner)).z)
            for corner in evaluated.bound_box
        )
    if not z_values:
        raise RuntimeError("rendered observation actor has no renderable mesh bounds")
    height = max(z_values) - min(z_values)
    if not math.isfinite(height) or height <= 1e-6:
        raise RuntimeError(f"rendered observation actor has invalid mesh height: {height!r}")
    return height


def _apply_actor_height(
    *,
    route_root,
    imported: list[object],
    target_height_m: float | None,
) -> dict:
    source_height = _renderable_actor_height(imported)
    scale = 1.0 if target_height_m is None else float(target_height_m) / source_height
    if not math.isfinite(scale) or scale <= 0.0:
        raise RuntimeError(f"rendered observation actor has invalid height scale: {scale!r}")
    route_root.scale = (scale, scale, scale)
    bpy.context.view_layer.update()
    rendered_height = _renderable_actor_height(imported)
    if target_height_m is not None and abs(rendered_height - float(target_height_m)) > 1e-4:
        raise RuntimeError(
            "rendered observation actor height scaling did not reach target: "
            f"target={float(target_height_m):.6f}, actual={rendered_height:.6f}"
        )
    return {
        "requested_height_m": None if target_height_m is None else float(target_height_m),
        "source_height_m": round(source_height, 8),
        "uniform_scale": round(scale, 8),
        "rendered_height_m": round(rendered_height, 8),
    }


def _build_actor(
    spec: dict,
    *,
    actor_index: int = 0,
) -> tuple[
    object,
    object,
    object,
    object,
    float,
    Vector,
    Vector,
    dict,
    tuple[object, ...],
]:
    existing = set(bpy.context.scene.objects)
    existing_actions = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=str(Path(spec["animation_glb"])))
    imported = [obj for obj in bpy.context.scene.objects if obj not in existing]
    armatures = [obj for obj in imported if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise RuntimeError(
            f"rendered observation actor import must contain one armature; got {len(armatures)}"
        )
    armature = armatures[0]
    for obj in imported:
        if obj.name.lower().startswith("icosphere"):
            obj.hide_render = True
    renderable_actor_objects = tuple(
        obj for obj in imported if obj.type == "MESH" and not obj.hide_render
    )
    if not renderable_actor_objects:
        raise RuntimeError("rendered observation actor has no renderable mesh")
    actor_id = str(spec.get("actor_id") or actor_index)
    route_root = bpy.data.objects.new(f"PassageRouteRoot_{actor_id}", None)
    bpy.context.collection.objects.link(route_root)
    for obj in imported:
        if obj.parent is not None:
            continue
        world = obj.matrix_world.copy()
        obj.parent = route_root
        obj.matrix_world = world
    clip_name = str(spec["clip"])
    action = None
    if armature.animation_data is not None:
        candidate = armature.animation_data.action
        if candidate is not None and (
            candidate.name == clip_name or candidate.name.startswith(clip_name + ".")
        ):
            action = candidate
    if action is None:
        imported_actions = [action for action in bpy.data.actions if action not in existing_actions]
        action = next(
            (
                candidate
                for candidate in imported_actions
                if candidate.name == clip_name or candidate.name.startswith(clip_name + ".")
            ),
            None,
        )
    if action is None:
        action = bpy.data.actions.get(clip_name)
    if action is None:
        raise RuntimeError(f"animation clip not found: {spec['clip']}")
    armature.animation_data_create()
    armature.animation_data.action = action
    root_bone = armature.pose.bones.get("Root") or armature.pose.bones[0]
    start_frame, end_frame = (float(action.frame_range[0]), float(action.frame_range[1]))
    clip_frames = end_frame - start_frame
    if clip_frames <= 1e-6:
        raise RuntimeError("rendered observation requires a root-motion animation clip")

    scene = bpy.context.scene
    direction = str(spec.get("direction") or "mixed")
    expected_sign = 1.0 if direction == "entry" else -1.0
    trajectory = spec.get("trajectory")
    route_root.location = (0.0, 0.0, 0.0)
    route_root.rotation_euler[2] = 0.0
    bpy.context.view_layer.update()
    _frame_set(scene, start_frame)
    actor_geometry = _apply_actor_height(
        route_root=route_root,
        imported=imported,
        target_height_m=spec.get("actor_height_m"),
    )
    root_start = _root_position(armature, root_bone).copy()
    _frame_set(scene, end_frame)
    root_end = _root_position(armature, root_bone).copy()
    stride = root_end - root_start
    if trajectory is None and direction not in {"entry", "exit"}:
        raise RuntimeError("clock-driven actor requires entry or exit direction")
    if trajectory is None and stride.y * expected_sign <= 0.05:
        route_root.rotation_euler[2] = math.pi
        bpy.context.view_layer.update()
        _frame_set(scene, start_frame)
        root_start = _root_position(armature, root_bone).copy()
        _frame_set(scene, end_frame)
        root_end = _root_position(armature, root_bone).copy()
        stride = root_end - root_start
    if trajectory is None and stride.y * expected_sign <= 0.05:
        raise RuntimeError(
            f"{spec['clip']} root motion does not travel in requested {direction} direction: "
            f"delta_y={stride.y:.4f}"
        )
    if trajectory is not None and math.hypot(float(stride.x), float(stride.y)) <= 0.05:
        raise RuntimeError(f"{spec['clip']} has insufficient root stride for trajectory following")

    route_x = float(spec["route_x_m"])
    start_y = float(spec["start_y_m"])
    base_location = Vector((route_x - root_start.x, start_y - root_start.y, 0.0))
    return (
        route_root,
        armature,
        root_bone,
        action,
        clip_frames,
        stride,
        base_location,
        actor_geometry,
        renderable_actor_objects,
    )


def _place_actor_on_trajectory(
    *,
    route_root,
    armature,
    root_bone,
    stride: Vector,
    phase: float,
    sample: dict,
) -> Vector:
    target = Vector(tuple(float(value) for value in sample["position_m"]))
    heading = Vector((float(sample["heading_xy"][0]), float(sample["heading_xy"][1])))
    if heading.length <= 1e-9:
        raise RuntimeError("render trajectory heading cannot be zero")
    source_angle = math.atan2(float(stride.y), float(stride.x))
    target_angle = math.atan2(float(heading.y), float(heading.x))
    route_root.rotation_euler[2] = target_angle - source_angle
    route_root.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    _frame_set(bpy.context.scene, phase)
    root_world = _root_position(armature, root_bone)
    route_root.location.x += target.x - root_world.x
    route_root.location.y += target.y - root_world.y
    bpy.context.view_layer.update()
    _frame_set(bpy.context.scene, phase)
    return _root_position(armature, root_bone)


def _configure_animated_action_time(
    *,
    armature,
    action,
    phases: list[float],
    timeline_frames: list[int],
) -> None:
    """Drive one imported action at phases keyed on the owned world timeline."""
    if len(phases) != len(timeline_frames) or not phases:
        raise RuntimeError("animation phases and timeline frames must be non-empty and aligned")
    if any(b <= a for a, b in zip(timeline_frames, timeline_frames[1:])):
        raise RuntimeError("animation timeline frames must be strictly increasing")
    armature.animation_data_create()
    armature.animation_data.action = None
    track = armature.animation_data.nla_tracks.new()
    track.name = f"PassagePhase_{armature.name}"
    start_frame = int(timeline_frames[0])
    end_frame = int(timeline_frames[-1])
    strip = track.strips.new(action.name, start_frame, action)
    strip.frame_start = float(start_frame)
    strip.frame_end = float(max(start_frame + 1, end_frame))
    strip.action_frame_start = float(action.frame_range[0])
    strip.action_frame_end = float(action.frame_range[1])
    strip.use_animated_time = True
    for timeline_frame, phase in zip(timeline_frames, phases, strict=True):
        strip.strip_time = float(phase)
        strip.keyframe_insert(data_path="strip_time", frame=float(timeline_frame))


def _place_actor_on_current_pose(
    *,
    route_root,
    armature,
    root_bone,
    stride: Vector,
    sample: dict,
) -> Vector:
    """Place one actor after its independent NLA phase has been evaluated."""
    target = Vector(tuple(float(value) for value in sample["position_m"]))
    heading = Vector((float(sample["heading_xy"][0]), float(sample["heading_xy"][1])))
    if heading.length <= 1e-9:
        raise RuntimeError("render trajectory heading cannot be zero")
    source_angle = math.atan2(float(stride.y), float(stride.x))
    target_angle = math.atan2(float(heading.y), float(heading.x))
    route_root.rotation_euler[2] = target_angle - source_angle
    route_root.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    root_world = _root_position(armature, root_bone)
    route_root.location.x += target.x - root_world.x
    route_root.location.y += target.y - root_world.y
    bpy.context.view_layer.update()
    return _root_position(armature, root_bone)


def _build_cameras(spec: dict) -> dict[str, object]:
    cameras = {}
    for role, payload in spec["cameras"].items():
        data = bpy.data.cameras.new(role)
        data.angle_x = math.radians(float(payload["hfov_deg"]))
        camera = bpy.data.objects.new(role, data)
        bpy.context.collection.objects.link(camera)
        camera.location = tuple(float(value) for value in payload["origin"])
        camera.rotation_euler = Vector(payload["forward"]).to_track_quat("-Z", "Y").to_euler()
        cameras[role] = camera
    return cameras


def _apply_render_environment(spec: dict) -> None:
    environment = dict(spec.get("render_environment") or {})
    mode = str(environment.get("hall_opposite_wall") or "")
    if mode != "photo_parapet_assumption":
        raise RuntimeError(f"unsupported hall opposite-wall render mode: {mode!r}")
    parapet_height = float(environment["hall_parapet_height_m"])
    wall = bpy.data.objects.get("hallway_opposite_wall")
    if wall is None or wall.type != "MESH":
        raise RuntimeError("render scene is missing hallway_opposite_wall")
    current_height = float(wall.dimensions.z)
    if current_height <= 1e-6 or not 0.5 <= parapet_height <= 1.5:
        raise RuntimeError(
            f"invalid hall parapet geometry: current={current_height:.4f}, "
            f"requested={parapet_height:.4f}"
        )
    wall.scale.z *= parapet_height / current_height
    bpy.context.view_layer.update()

    backdrop_color = tuple(
        float(value) for value in environment["exterior_backdrop_rgb"]
    )
    if len(backdrop_color) != 3 or any(
        value < 0.0 or value > 1.0 for value in backdrop_color
    ):
        raise RuntimeError("exterior backdrop color must contain three values in [0, 1]")
    bpy.ops.mesh.primitive_cube_add(location=(0.0, -3.0, 2.0), scale=(5.0, 0.02, 2.0))
    backdrop = bpy.context.object
    backdrop.name = "PassageExteriorBackdrop"
    material = bpy.data.materials.new("PassageExteriorBackdropMaterial")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = (*backdrop_color, 1.0)
        principled.inputs["Roughness"].default_value = 1.0
    backdrop.data.materials.append(material)


def _configure_scene(spec: dict) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = int(spec["width"])
    scene.render.resolution_y = int(spec["height"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = bool(
        (spec.get("render_options") or {}).get("persistent_data", False)
    )
    scene.render.film_transparent = False
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.color = (0.22, 0.22, 0.22)

    bpy.ops.object.light_add(type="AREA", location=(1.5, 2.5, 2.6))
    key = bpy.context.object
    key.data.energy = 1100
    key.data.size = 5.0
    bpy.ops.object.light_add(type="AREA", location=(2.9, -1.0, 2.4))
    fill = bpy.context.object
    fill.data.energy = 700
    fill.data.size = 4.0


def _actor_mask_outputs(scene, output: Path, actors: list[dict]):
    """Optional frontmost per-actor silhouettes from the *same* RGB render.

    One numeric actor-ID pass is NOT safe: anti-aliased edges blend actor IDs
    into a fictitious intermediate ID. Each actor instead owns an independent
    binary AOV; only its materials write 1. EEVEE composites the frontmost
    visible surface, and a >0.6 coverage test drops ambiguous edge pixels.
    """
    aov_names = []
    for actor_index in range(len(actors)):
        aov_name = f"PassageActor_{actor_index:02d}"
        if any(aov.name == aov_name for aov in scene.view_layers[0].aovs):
            raise RuntimeError("duplicate Passage actor mask AOV")
        bpy.ops.scene.view_layer_add_aov()
        aov = scene.view_layers[0].aovs[-1]
        aov.name = aov_name
        aov.type = "VALUE"
        aov_names.append(aov_name)
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    nodes.clear()
    links = scene.node_tree.links
    layers = nodes.new("CompositorNodeRLayers")
    composite = nodes.new("CompositorNodeComposite")
    links.new(layers.outputs["Image"], composite.inputs["Image"])
    targets = []
    mask_dir = output / "actor-masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for actor_index, actor in enumerate(actors):
        index = actor_index + 1
        aov_name = aov_names[actor_index]
        for obj in actor["renderable_actor_objects"]:
            obj.pass_index = index
            for slot_index, material in enumerate(obj.data.materials):
                if material is None:
                    continue
                owned_material = material.copy()
                obj.data.materials[slot_index] = owned_material
                owned_material.use_nodes = True
                material_nodes = owned_material.node_tree.nodes
                output_aov = material_nodes.new("ShaderNodeOutputAOV")
                output_aov.aov_name = aov_name
                output_aov.inputs["Value"].default_value = 1.0
        selector = nodes.new("CompositorNodeMath")
        selector.operation = "GREATER_THAN"
        selector.inputs[1].default_value = 0.6
        links.new(layers.outputs[aov_name], selector.inputs[0])
        file_node = nodes.new("CompositorNodeOutputFile")
        file_node.base_path = str(mask_dir)
        file_node.format.file_format = "PNG"
        file_node.format.color_mode = "BW"
        file_node.format.color_depth = "8"
        links.new(selector.outputs[0], file_node.inputs[0])
        targets.append((actor["actor_id"], file_node))
    return targets


def _save_actor_mask_files(
    output: Path, targets: list[tuple[str, object]], *, role: str,
    source_frame: int,
) -> list[dict]:
    """Normalize Blender's appended timeline frame to source-clock paths."""
    rows = []
    mask_dir = output / "actor-masks"
    for actor_index, (actor_id, file_node) in enumerate(targets):
        prefix = f"{role}-{source_frame:04d}-actor-{actor_index:02d}-"
        found = list(mask_dir.glob(prefix + "*.png"))
        if len(found) != 1:
            raise RuntimeError(
                f"expected one compositor ID mask for {actor_id} "
                f"frame {source_frame} {role}; got {len(found)}"
            )
        relative = f"actor-masks/{role}-{source_frame:04d}-actor-{actor_index:02d}.png"
        found[0].rename(output / relative)
        rows.append({
            "actor_id": actor_id,
            "actor_index": actor_index,
            "role": role,
            "source_frame": source_frame,
            "path": relative,
        })
    return rows


def _render_multi_actor(spec_bytes: bytes, spec: dict) -> dict:
    output = Path(spec["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(spec["scene_glb"])))
    _make_glass_transmissive()
    _apply_render_environment(spec)

    fps = float(spec["fps"])
    source_frames = int(round(float(spec["duration_seconds"]) * fps)) + 1
    actors = []
    actor_manifest = []
    for actor_index, actor_spec in enumerate(spec.get("actors") or ()):
        if actor_spec.get("trajectory") is None:
            raise RuntimeError("multi-actor render requires an owned trajectory for every actor")
        (
            route_root,
            armature,
            root_bone,
            action,
            clip_frames,
            stride,
            _base_location,
            actor_geometry,
            renderable_actor_objects,
        ) = _build_actor(actor_spec, actor_index=actor_index)
        trajectory_samples = list(actor_spec["trajectory"].get("samples") or ())
        if len(trajectory_samples) != source_frames:
            raise RuntimeError(
                f"render trajectory has {len(trajectory_samples)} samples; expected {source_frames}"
            )
        stride_distance_m = math.hypot(float(stride.x), float(stride.y))
        if stride_distance_m <= 0.05:
            raise RuntimeError("multi-actor render requires a usable root stride")
        action_start = float(action.frame_range[0])
        phase_offset_fraction = float(
            actor_spec.get("animation_phase_offset_fraction", 0.0)
        )
        if (
            not math.isfinite(phase_offset_fraction)
            or phase_offset_fraction < 0.0
            or phase_offset_fraction >= 1.0
        ):
            raise RuntimeError(
                "animation_phase_offset_fraction must be finite and in [0, 1)"
            )
        phase_offset_frames = phase_offset_fraction * clip_frames
        phases = []
        for sample in trajectory_samples:
            animation_frame = (
                phase_offset_frames
                + float(sample["path_distance_m"]) / stride_distance_m * clip_frames
            )
            cycle = int(math.floor(animation_frame / clip_frames))
            phases.append(action_start + (animation_frame - cycle * clip_frames))
        timeline_frames = [
            int(sample.get("world_source_frame", sample["source_frame"]))
            for sample in trajectory_samples
        ]
        _configure_animated_action_time(
            armature=armature,
            action=action,
            phases=phases,
            timeline_frames=timeline_frames,
        )
        actor_id = str(actor_spec.get("actor_id") or actor_index)
        actors.append(
            {
                "actor_id": actor_id,
                "route_root": route_root,
                "armature": armature,
                "root_bone": root_bone,
                "stride": stride,
                "trajectory_samples": trajectory_samples,
                "renderable_actor_objects": renderable_actor_objects,
                "phases": phases,
                "timeline_frames": timeline_frames,
            }
        )
        actor_manifest.append(
            {
                "actor_id": actor_id,
                "scenario": str(actor_spec.get("scenario") or ""),
                "clip": str(actor_spec["clip"]),
                "clip_frame_range": [
                    float(action.frame_range[0]),
                    float(action.frame_range[1]),
                ],
                "actor_geometry": actor_geometry,
                "root_stride_m": [round(float(value), 8) for value in stride],
                "trajectory_animation_phase": "path_distance_over_scaled_root_stride",
                "animation_phase_evaluation": "keyframed_strip_time_on_world_frame",
                "animation_phase_offset_fraction": phase_offset_fraction,
                "trajectory": {
                    key: value
                    for key, value in actor_spec["trajectory"].items()
                    if key != "samples"
                },
            }
        )
    if not actors:
        raise RuntimeError("multi-actor render spec contains no actors")

    cameras = _build_cameras(spec)
    _configure_scene(spec)
    scene = bpy.context.scene
    mask_targets = (
        _actor_mask_outputs(scene, output, actors)
        if (spec.get("render_options") or {}).get("actor_instance_masks") is True
        else []
    )
    samples: list[dict] = []
    images: list[dict] = []
    actor_masks: list[dict] = []
    render_started = time.perf_counter()
    frame_pair_seconds: list[float] = []
    for source_frame in range(source_frames):
        frame_started = time.perf_counter()
        timestamp_ms = source_frame / fps * 1000.0
        timeline_frame = int(actors[0]["timeline_frames"][source_frame])
        if any(int(actor["timeline_frames"][source_frame]) != timeline_frame for actor in actors[1:]):
            raise RuntimeError("multi-actor render world timeline is not shared")
        scene.frame_set(timeline_frame)
        frame_actors = []
        for actor in actors:
            sample = actor["trajectory_samples"][source_frame]
            actor_present = bool(sample.get("actor_present", True))
            for obj in actor["renderable_actor_objects"]:
                obj.hide_render = not actor_present
            root_world = _place_actor_on_current_pose(
                route_root=actor["route_root"],
                armature=actor["armature"],
                root_bone=actor["root_bone"],
                stride=actor["stride"],
                sample=sample,
            )
            frame_actors.append(
                {
                    "actor_id": actor["actor_id"],
                    "actor_present": actor_present,
                    "animation_frame": round(float(actor["phases"][source_frame]), 6),
                    "path_distance_m": sample.get("path_distance_m"),
                    "root_m": [round(float(value), 8) for value in root_world],
                }
            )
        samples.append(
            {
                "source_frame": source_frame,
                "world_source_frame": timeline_frame,
                "timestamp_ms": round(timestamp_ms, 6),
                "actors": frame_actors,
            }
        )
        for role, camera in cameras.items():
            scene.camera = camera
            for actor_index, (_, file_node) in enumerate(mask_targets):
                file_node.file_slots[0].path = (
                    f"{role}-{source_frame:04d}-actor-{actor_index:02d}-"
                )
            path = output / f"{role}-{source_frame:04d}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            if mask_targets:
                actor_masks.extend(_save_actor_mask_files(
                    output, mask_targets, role=role, source_frame=source_frame,
                ))
            images.append(
                {
                    "role": role,
                    "source_frame": source_frame,
                    "world_source_frame": timeline_frame,
                    "timestamp_ms": round(timestamp_ms, 6),
                    "path": path.name,
                }
            )
        frame_pair_seconds.append(time.perf_counter() - frame_started)

    steady_frame_pair_seconds = frame_pair_seconds[1:] if len(frame_pair_seconds) > 1 else []
    manifest = {
        "schema_version": 2,
        "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "renderer": dict(spec.get("renderer") or {}),
        "fps": fps,
        "duration_seconds": float(spec["duration_seconds"]),
        "source_frames": source_frames,
        "direction": "mixed",
        "actor_count": len(actors),
        "actors": actor_manifest,
        "samples": samples,
        "images": images,
        **({"actor_masks": actor_masks, "mask_semantics": "visible_actor_one_hot_aov_threshold_without_amodal_fill"}
           if mask_targets else {}),
        "render_seconds": time.perf_counter() - render_started,
        "first_frame_pair_seconds": frame_pair_seconds[0] if frame_pair_seconds else None,
        "steady_frame_pair_seconds_p50": _percentile(steady_frame_pair_seconds, 0.50),
        "steady_frame_pair_seconds_p95": _percentile(steady_frame_pair_seconds, 0.95),
        "steady_frame_pair_seconds_max": max(steady_frame_pair_seconds) if steady_frame_pair_seconds else None,
        "total_seconds": time.perf_counter() - started,
    }
    (output / "render-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def render(spec_path: Path) -> dict:
    spec_bytes = spec_path.read_bytes()
    spec = json.loads(spec_bytes.decode("utf-8"))
    if spec.get("actors") is not None:
        return _render_multi_actor(spec_bytes, spec)
    output = Path(spec["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(spec["scene_glb"])))
    _make_glass_transmissive()
    _apply_render_environment(spec)
    (
        route_root,
        armature,
        root_bone,
        action,
        clip_frames,
        stride,
        base_location,
        actor_geometry,
        renderable_actor_objects,
    ) = _build_actor(spec)
    cameras = _build_cameras(spec)
    _configure_scene(spec)

    fps = float(spec["fps"])
    clip_fps = float(spec["clip_fps"])
    source_frames = int(round(float(spec["duration_seconds"]) * fps)) + 1
    trajectory_samples = None
    trajectory_phase_from_distance = False
    stride_distance_m = math.hypot(float(stride.x), float(stride.y))
    if spec.get("trajectory") is not None:
        trajectory_samples = list(spec["trajectory"].get("samples") or ())
        if len(trajectory_samples) != source_frames:
            raise RuntimeError(
                f"render trajectory has {len(trajectory_samples)} samples; expected {source_frames}"
            )
        trajectory_phase_from_distance = (
            str(spec["trajectory"].get("animation_phase_source") or "")
            == "path_distance_m"
        )
        if trajectory_phase_from_distance and stride_distance_m <= 0.05:
            raise RuntimeError(
                "render trajectory distance-driven animation requires a usable root stride"
            )
    action_start = float(action.frame_range[0])
    samples: list[dict] = []
    images: list[dict] = []
    scene = bpy.context.scene
    render_started = time.perf_counter()
    frame_pair_seconds: list[float] = []
    for source_frame in range(source_frames):
        frame_started = time.perf_counter()
        timestamp_ms = source_frame / fps * 1000.0
        if trajectory_phase_from_distance:
            animation_frame = (
                float(trajectory_samples[source_frame]["path_distance_m"])
                / stride_distance_m
                * clip_frames
            )
        else:
            animation_frame = source_frame / fps * clip_fps
        cycle = int(math.floor(animation_frame / clip_frames))
        phase = action_start + (animation_frame - cycle * clip_frames)
        if trajectory_samples is None:
            route_root.location = base_location + stride * cycle
            _frame_set(scene, phase)
            root_world = _root_position(armature, root_bone)
        else:
            actor_present = bool(
                trajectory_samples[source_frame].get("actor_present", True)
            )
            for obj in renderable_actor_objects:
                obj.hide_render = not actor_present
            root_world = _place_actor_on_trajectory(
                route_root=route_root,
                armature=armature,
                root_bone=root_bone,
                stride=stride,
                phase=phase,
                sample=trajectory_samples[source_frame],
            )
        samples.append(
            {
                "source_frame": source_frame,
                "timestamp_ms": round(timestamp_ms, 6),
                "animation_frame": round(phase, 6),
                "cycle": cycle,
                "path_distance_m": (
                    None
                    if trajectory_samples is None
                    else trajectory_samples[source_frame].get("path_distance_m")
                ),
                "root_m": [round(float(value), 8) for value in root_world],
                "actor_present": (
                    True
                    if trajectory_samples is None
                    else bool(
                        trajectory_samples[source_frame].get("actor_present", True)
                    )
                ),
            }
        )
        for role, camera in cameras.items():
            scene.camera = camera
            path = output / f"{role}-{source_frame:04d}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            images.append(
                {
                    "role": role,
                    "source_frame": source_frame,
                    "timestamp_ms": round(timestamp_ms, 6),
                    "path": path.name,
                }
            )
        frame_pair_seconds.append(time.perf_counter() - frame_started)

    steady_frame_pair_seconds = frame_pair_seconds[1:] if len(frame_pair_seconds) > 1 else []
    manifest = {
        "schema_version": 1,
        "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "renderer": dict(spec.get("renderer") or {}),
        "fps": fps,
        "duration_seconds": float(spec["duration_seconds"]),
        "source_frames": source_frames,
        "direction": spec["direction"],
        "clip": spec["clip"],
        "clip_fps": clip_fps,
        "clip_frame_range": [float(action.frame_range[0]), float(action.frame_range[1])],
        "actor_geometry": actor_geometry,
        "root_stride_m": [round(float(value), 8) for value in stride],
        "trajectory_animation_phase": (
            "fixed_clock"
            if trajectory_samples is None or not trajectory_phase_from_distance
            else "path_distance_over_scaled_root_stride"
        ),
        "trajectory": (
            None
            if spec.get("trajectory") is None
            else {
                key: value
                for key, value in spec["trajectory"].items()
                if key != "samples"
            }
        ),
        "samples": samples,
        "images": images,
        "render_seconds": time.perf_counter() - render_started,
        "first_frame_pair_seconds": frame_pair_seconds[0] if frame_pair_seconds else None,
        "steady_frame_pair_seconds_p50": _percentile(steady_frame_pair_seconds, 0.50),
        "steady_frame_pair_seconds_p95": _percentile(steady_frame_pair_seconds, 0.95),
        "steady_frame_pair_seconds_max": max(steady_frame_pair_seconds) if steady_frame_pair_seconds else None,
        "total_seconds": time.perf_counter() - started,
    }
    (output / "render-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    args = _args()
    result = render(args.spec.resolve())
    print(
        "PASSAGE_RENDERED_OBSERVATION="
        + json.dumps(
            {
                "source_frames": result["source_frames"],
                "render_seconds": result["render_seconds"],
                "total_seconds": result["total_seconds"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
