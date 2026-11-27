"""Fixed native SOMA raw-ONNX source probe; no retargeting or contact fitting.

The model's public 30-joint output is decoded into its supplied 77-joint
reference rig. Like the upstream decoder, disconnected predicted joints keep
their reference local pose. This probe deliberately omits endpoint correction
and chaining; it cannot qualify a full production motion source.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from pipeline.passage.experiment.contact_stepping.style_material_contact import contact_metrics, write_new
from pipeline.passage.training.source_binding import sha256_file


def fk(local, parents):
    world = local.copy()
    for j, p in enumerate(parents):
        if p >= j or (j == 0 and p != -1) or (j > 0 and p < 0):
            raise ValueError("invalid parent order")
        if p >= 0:
            world[..., j, :, :] = world[..., p, :, :] @ local[..., j, :, :]
    return world


def skin(world, rig):
    transforms = world @ np.linalg.inv(rig["bind"])
    points = np.column_stack((rig["points"], np.ones(len(rig["points"]))))
    weighted = np.einsum("vijk,vk,vi->vj", transforms[rig["indices"]], points, rig["weights"])
    return weighted[:, :3]


def rotations6d(values):
    a, b = values[..., :3], values[..., 3:]
    def unit(x):
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        if np.any(norm < 1e-6):
            raise ValueError("degenerate rotation")
        return x / norm
    x = unit(a)
    z = unit(np.cross(x, b))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def heading(positions, names):
    a = positions[..., names.index("RightLeg"), :] - positions[..., names.index("LeftLeg"), :]
    return np.arctan2(a[..., 2], -a[..., 0])


def make_inputs(rig, names, case):
    # Native relaxed bind orientation, but reference translations: same
    # anatomy as the public decoder. Fixed context faces +X at ground origin.
    parents = rig["parents"]
    bind = rig["bind"]
    local = rig["rest"].copy()
    for j, p in enumerate(parents):
        local[j, :3, :3] = (bind[j] if p < 0 else np.linalg.inv(bind[p]) @ bind[j])[:3, :3]
    local[0, :3, 3] = bind[0, :3, 3]
    world = fk(local, parents)
    indices = [rig["names"].tolist().index(n) for n in names]
    world = world[indices]
    angle = heading(world[:, :3, 3], names)
    r = yaw(np.pi/2-angle)
    world[:, :3, 3] -= world[0, :3, 3].copy() * [1, 0, 1]
    world[:, :3, :] = r @ world[:, :3, :]
    target = world.copy()
    target[:, :3, 3] -= world[0, :3, 3] * [1, 0, 1]
    target[:, :3, :] = yaw(np.deg2rad(case["yaw_deg"])) @ target[:, :3, :]
    target[:, :3, 3] += [case["x_m"], 0, case["z_m"]]
    poses = np.concatenate((np.repeat(world[None], 4, 0), np.repeat(target[None], 4, 0)))
    pos = poses[:, :, :3, 3]
    root = pos[:, 0]
    h = heading(pos, names)
    relative = pos[:, 1:] - root[:, None] * [1, 0, 1]
    rot = poses[:, :, :3, :2].swapaxes(-1, -2).reshape(8, -1)
    mask = np.ones((1, 8), dtype=np.int32)
    allowed = np.zeros((1, 11), dtype=np.int32)
    allowed[0, case["tokens"]-6] = 1
    return dict(global_root_values=np.column_stack((root, np.cos(h), np.sin(h)))[None].astype("f"),
                local_root_values=np.column_stack((np.zeros((8, 3)), root[:, 1]))[None].astype("f"),
                local_poses=np.concatenate((relative.reshape(8, -1), rot), axis=1)[None].astype("f"),
                has_global_root_values=mask, has_local_root_values=mask.copy(),
                has_local_poses=mask.copy(), allowed_pred_num_tokens=allowed)


def decode(raw, rig, names):
    model_to_pose = [rig["names"].tolist().index(n) for n in names]
    pose_to_model = {}
    for j, k in enumerate(model_to_pose):
        if rig["parents"][k] == -1 or rig["parents"][k] in pose_to_model:
            pose_to_model[k] = j
    n = len(names)
    rot = rotations6d(raw[:, 5+3*(n-1):5+3*(n-1)+6*n].reshape(len(raw), n, 6))
    local = np.broadcast_to(rig["rest"], (len(raw), *rig["rest"].shape)).copy()
    local[:, 0, :3, 3] = raw[:, :3]
    for k, j in pose_to_model.items():
        p = rig["parents"][k]
        local[:, k, :3, :3] = rot[:, j] if p == -1 else rot[:, pose_to_model[p]].swapaxes(-1, -2) @ rot[:, j]
    world = fk(local, rig["parents"])
    if not np.allclose(world[:, 0, :3, 3], raw[:, :3], atol=1e-9):
        raise ValueError("root decode differs")
    return world


def measure(raw, rig, names, case):
    world = decode(raw, rig, names)
    vertices = np.stack([skin(w, rig) for w in world])
    # Convert native X,Y,Z to floor convention X,-Z,Y for contact_metrics.
    vertices = vertices[:, :, [0, 2, 1]] * [1, -1, 1]
    feet = {}
    for side in ("Left", "Right"):
        ids = [rig["names"].tolist().index(side+n) for n in ("Foot", "ToeBase")]
        mask = (np.isin(rig["indices"], ids)*rig["weights"]).sum(1) > .5
        feet[side] = vertices[:, mask]
    clock = np.arange(len(raw))/30
    contact = contact_metrics(feet, clock, idle=case["key"] == "idle")
    root = raw[:, :3]
    x = root[:, 0] - .30
    crossing = np.flatnonzero((x[1:] < 0) != (x[:-1] < 0))
    events = []
    for i in crossing:
        alpha = -x[i]/(x[i+1]-x[i])
        events.append(dict(time_s=float((i+alpha)/30), transverse_m=float(root[i,2]+alpha*(root[i+1,2]-root[i,2]))))
    floor = float(vertices[:, :, 2].min())
    return dict(ticks=len(raw), duration_s=float(clock[-1]), min_mesh_z_m=floor, contact=contact,
                root_start=root[0].tolist(), root_end=root[-1].tolist(),
                root_max_speed_mps=float(np.linalg.norm(np.diff(root[:, [0,2]], axis=0), axis=1).max()*30),
                root_x_extent=[float(root[:,0].min()),float(root[:,0].max())],
                root_ground_excursion_m=float(np.linalg.norm(root[:,[0,2]]-root[0,[0,2]],axis=1).max()),
                endpoint_error_m=float(np.linalg.norm(root[-1,[0,2]]-[case["x_m"],case["z_m"]])),
                heading_change_deg=float(np.degrees(np.arctan2(np.sin(heading(world[-1,:, :3,3],rig["names"].tolist())-heading(world[0,:, :3,3],rig["names"].tolist())),np.cos(heading(world[-1,:, :3,3],rig["names"].tolist())-heading(world[0,:, :3,3],rig["names"].tolist()))))),
                model_contact_fraction=(raw[:,-4:]>.5).mean(0).tolist(), crossings=events,
                material_passed=bool(floor>=-.01 and contact["passed"]))


def rig_parity(rig):
    w = fk(rig["rest"], rig["parents"])
    error = float(np.linalg.norm(skin(w, rig)-rig["usd_rest_vertices"], axis=1).max())
    bind_error = float(np.linalg.norm(skin(rig["bind"], rig)-rig["points"], axis=1).max())
    if max(error, bind_error) > 1e-5:
        raise ValueError("native USD skinning parity failed")
    return dict(rest_max_error_m=error, bind_max_error_m=bind_error, vertices=len(rig["points"]),
                joints=len(rig["names"]), mesh_joints=len(rig["mesh_joint_map"]))


def run(path):
    import onnxruntime as ort
    f = json.loads(path.read_bytes())
    files = f["bindings"]["files"]
    if sha256_file(Path(__file__)) != f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in files.items():
        if sha256_file(Path(p)) != h:
            raise ValueError("binding differs: "+p)
    with np.load(f["rig"], allow_pickle=False) as data:
        rig = dict(data)
    if rig["source_sha256"].item() != files[f["usd"]]:
        raise ValueError("rig source differs")
    parity = rig_parity(rig)
    print("rig parity", parity, flush=True)
    names = json.loads(Path(f["model_spec"]).read_bytes())["joint_names"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    ort.set_seed(0)
    started = time.perf_counter()
    session = ort.InferenceSession(f["model"], sess_options=opts, providers=["CPUExecutionProvider"])
    load_seconds = time.perf_counter()-started
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("runtime provider differs")
    folder = Path(f["result_path"]).parent
    folder.mkdir(parents=True,exist_ok=True)
    cases = []
    for c in f["cases"]:
        inputs = make_inputs(rig, names, c)
        start = time.perf_counter()
        output, count = session.run(["pred_global_motions","pred_num_tokens"], inputs)
        seconds = time.perf_counter()-start
        if output.shape != (1,64,366) or count.tolist() != [c["tokens"]] or not np.isfinite(output).all():
            raise ValueError("native output contract differs")
        raw = output[0,3:4*int(count[0])-3].astype(float)
        cache = folder/(c["key"]+".npz")
        with cache.open("xb") as h:
            np.savez_compressed(h, **inputs, output=output, count=count)
        row = dict(key=c["key"], cache=cache.as_posix(), sha256=sha256_file(cache),
                   inference_seconds=seconds, **measure(raw,rig,names,c))
        write_new(folder/(c["key"]+".json"),row)
        cases.append(row)
        print(json.dumps(row),flush=True)
    write_new(Path(f["result_path"]),dict(freeze_sha256=sha256_file(path),bindings=f["bindings"],
              rig_parity=parity,onnxruntime=ort.__version__,load_seconds=load_seconds,cases=cases,
              decision="raw_material_probe_pass_only" if all(c["material_passed"] for c in cases)
              else "raw_material_probe_failed"))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
