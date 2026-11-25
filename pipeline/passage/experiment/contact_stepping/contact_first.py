"""Contact-first source preflight, on a clock independent of rendering.

The constant-height inverted pendulum is a reduced-order balance model,
not a measured human center of mass or a mesh/contact certificate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings, digest
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor


def anchors(center, yaw, side):
    return np.asarray(center) + side * .09 * np.array([-math.sin(yaw), math.cos(yaw)])


def schedule(start, commands, *, fps=60, step_ticks=28, swing_ticks=22):
    """Commands are landing positions and headings, not root samples.

    Transfer pressure between the two fixed anchors before lifting a foot.
    The other anchor remains fixed throughout each swing. Hold both feet
    for two seconds on either end to permit natural acceleration/braking.
    """
    sides = (1, -1)
    center, yaw = start
    initial = np.array([anchors(center, yaw, s) for s in sides])
    feet = initial.copy()
    angles = np.full(2, yaw, dtype=float)
    hold = 2 * fps
    count = 2 * hold + len(commands) * step_ticks + 1
    xy = np.empty((count, 2, 2)); z = np.zeros((count, 2))
    heading = np.empty((count, 2)); support = np.ones((count, 2), dtype=bool)
    pressure = np.empty((count, 2))
    xy[:hold+1] = feet; heading[:hold+1] = angles; pressure[:hold+1] = feet.mean(0)
    landings = []
    for j, (center, yaw) in enumerate(commands):
        leg = j % 2; other = 1 - leg
        a = hold + j * step_ticks
        target = anchors(center, yaw, sides[leg]); delta = target - feet[leg]
        turn = math.atan2(math.sin(yaw-angles[leg]), math.cos(yaw-angles[leg]))
        transfer = step_ticks - swing_ticks
        for k in range(1, step_ticks+1):
            i = a+k; xy[i] = feet; heading[i] = angles
            if k <= transfer:
                u = k/transfer
                pressure[i] = (1-u)*pressure[a] + u*feet[other]
            else:
                u = (k-transfer)/swing_ticks
                blend = u**3 * (10-15*u+6*u*u)
                xy[i, leg] += blend*delta
                heading[i, leg] += blend*turn
                z[i, leg] = .08*math.sin(math.pi*u)**2
                support[i, leg] = k == step_ticks
                pressure[i] = feet[other]
        landings.append(dict(leg=leg, start=a+transfer, end=a+step_ticks,
                             travel_m=float(np.linalg.norm(delta)), yaw_change_deg=math.degrees(turn)))
        feet[leg] = target; angles[leg] += turn
    end = hold+len(commands)*step_ticks
    xy[end+1:] = feet; heading[end+1:] = angles
    for k in range(1, hold+1):
        u = min(1., k/(step_ticks-swing_ticks))
        pressure[end+k] = (1-u)*pressure[end]+u*feet.mean(0)
    return dict(xy=xy, z=z, heading=heading, support=support, pressure=pressure, landings=landings)


def pelvis(pressure, fps, height=.85):
    """Solve p = x - h/g * x'' with resting endpoint positions.

    The tridiagonal system uses the full fixed support schedule, with no root
    trajectory or observed footage as an input.
    """
    k = height/9.81*fps**2
    n = len(pressure)
    system = np.diag(np.full(n, 1+2*k)) - k*(np.eye(n, k=1)+np.eye(n, k=-1))
    system[[0, -1]] = 0
    system[0, 0] = system[-1, -1] = 1
    return np.linalg.solve(system, pressure)


def turn_commands(radius=.40):
    start = ((-radius, -1.15), math.pi/2)
    commands = [((-radius, y), math.pi/2) for y in (-.9, -.45, 0.)]
    for theta in (math.pi/3, 2*math.pi/3, math.pi):
        commands.append(((-radius*math.cos(theta), radius*math.sin(theta)), math.pi/2-theta))
    commands.extend(((radius, y), -math.pi/2) for y in (-.45, -.9, -1.15, -1.15))
    return start, commands


def straight_commands(start_y, end_y, steps, x):
    # Equal landing increments, then gather; no root trajectory.
    ys = np.linspace(start_y, end_y, steps)
    return ((x, start_y), math.pi/2), [((x, float(y)), math.pi/2) for y in ys[1:]] + [((x, end_y), math.pi/2)]


def turn_placements(root, scene, fps):
    """Outside-to-inside approach: maximum Y is the peak excursion."""
    floor = walkable_floor(scene)
    peak = float(root[:, 1].max())
    pilot = crossings(root+[0., .25-peak], fps)
    x_center = (sum(e['x_m'] for e in pilot)/len(pilot) if pilot
                else float((root[:, 0].min()+root[:, 0].max())/2))
    x_offset = (scene.doorway_min_x+scene.doorway_max_x)/2-x_center
    rows = []
    for depth in (.25, .45, -.10):
        offset = [x_offset, depth-peak]
        world = root+offset; path = LineString(world); events = crossings(world, fps)
        rows.append(dict(depth_m=depth, offset_m=offset+[0.], events=events,
                         peak_y_m=float(world[:, 1].max()),
                         clearance_m=float(path.distance(floor.boundary)), contained=bool(floor.covers(path)),
                         return_gap_s=events[1]['time_s']-events[0]['time_s'] if len(events)==2 else None,
                         crossing_dx_m=abs(events[1]['x_m']-events[0]['x_m']) if len(events)==2 else None))
    return rows


def screen_motion(data, fps):
    root = pelvis(data['pressure'], fps)
    xy, z, support = data['xy'], data['z'], data['support']
    steps = data['landings']; velocity = np.diff(root, axis=0)*fps
    # Independently reconstruct pressure from the solved root; test support
    # against a line segment joining planted anchor centers (a conservative
    # point-foot model), not against the authored pressure array.
    p = root[1:-1] - .85/9.81*fps**2*np.diff(root, n=2, axis=0)
    errors = []
    for point, feet, planted in zip(p, xy[1:-1], support[1:-1], strict=True):
        q = feet[planted]
        if len(q) == 1:
            errors.append(np.linalg.norm(point-q[0]))
        elif len(q) == 2:
            segment = q[1]-q[0]; u = np.clip(np.dot(point-q[0], segment)/np.dot(segment, segment), 0, 1)
            errors.append(np.linalg.norm(point-q[0]-u*segment))
        else:
            errors.append(math.inf)
    metrics = dict(cadence_steps_per_min=60*fps/(steps[1]['end']-steps[0]['end']),
                   swing_seconds=[(s['end']-s['start'])/fps for s in steps],
                   foot_travel_m=[s['travel_m'] for s in steps],
                   minimum_foot_separation_m=float(np.linalg.norm(xy[:, 0]-xy[:, 1], axis=1).min()),
                   max_planted_drift_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=2)[support[:-1]&support[1:]].max()),
                   max_planted_height_m=float(abs(z[support]).max()),
                   max_support_error_m=float(max(errors)), unsupported_ticks=int((~support.any(1)).sum()),
                   max_horizontal_reach_m=float(np.linalg.norm(root[:, None]-xy, axis=2).max()),
                   max_pelvis_speed_m_s=float(np.linalg.norm(velocity, axis=1).max()),
                   endpoint_speed_m_s=float(max(np.linalg.norm(velocity[0]), np.linalg.norm(velocity[-1]))),
                   terminal_gather_m=float(np.linalg.norm(xy[-1, 0]-xy[-1, 1])))
    checks = dict(cadence=100<=metrics['cadence_steps_per_min']<=138,
                  swing=all(.30<=s<=.48 for s in metrics['swing_seconds']),
                  travel=all(.08<=s<=.95 for s in metrics['foot_travel_m']),
                  separation=metrics['minimum_foot_separation_m']>=.08,
                  planted=metrics['max_planted_drift_m']<=1e-8 and metrics['max_planted_height_m']<=1e-8,
                  support=metrics['max_support_error_m']<=1e-6 and metrics['unsupported_ticks']==0,
                  reach=metrics['max_horizontal_reach_m']<=.55,
                  speed=metrics['max_pelvis_speed_m_s']<=1.8,
                  endpoints=metrics['endpoint_speed_m_s']<=.03 and metrics['terminal_gather_m']<=.22)
    return root, dict(metrics=metrics, checks=checks, passed=all(checks.values()), landings=steps)


def evaluate(fps):
    scene, _ = reference_classroom(); floor = walkable_floor(scene)
    root, turn = screen_motion(schedule(*turn_commands(), fps=fps), fps)
    arms = turn_placements(root, scene, fps)
    turn_gate = ([[e['direction'] for e in a['events']] for a in arms]==[['entry', 'exit'], ['entry', 'exit'], []]
                 and all(a['contained'] and a['clearance_m']>=.20 for a in arms)
                 and arms[0]['return_gap_s']<=1.3 and arms[0]['crossing_dx_m']>=.25)
    x = (scene.doorway_min_x+scene.doorway_max_x)/2
    first, a = screen_motion(schedule(*straight_commands(-.65, 2.05, 7, x), fps=fps), fps)
    second, b = screen_motion(schedule(*straight_commands(-1.50, 1.20, 7, x), fps=fps), fps)
    events = [crossings(p, fps) for p in (first, second)]
    gap = events[1][0]['time_s']-events[0][0]['time_s'] if all(len(e)==1 for e in events) else None
    clearance = [float(LineString(p).distance(floor.boundary)) for p in (first, second)]
    separation = float(np.linalg.norm(first-second, axis=1).min())
    close_gate = (gap is not None and .5<=gap<=1.3 and all(e[0]['direction']=='entry' for e in events)
                  and all(floor.covers(LineString(p)) for p in (first, second))
                  and min(clearance)>=.20 and separation>=.45)
    passed = turn['passed'] and a['passed'] and b['passed'] and turn_gate and close_gate
    return dict(fps=fps, turn=turn, arms=arms, turn_geometry_passed=bool(turn_gate),
                close=dict(first=a, second=b, events=events, gap_s=gap, clearance_m=clearance,
                           min_center_separation_m=separation, passed=bool(close_gate)),
                decision='source_preflight_only' if passed else 'reject_contact_first_pilot')


def run(path):
    freeze = json.loads(path.read_bytes())
    for name, expected in freeze['bindings']['files'].items():
        if digest(Path(name)) != expected:
            raise ValueError('input hash mismatch: '+name)
    result = evaluate(freeze['fps'])
    result.update(kind='passage_contact_first_preflight', freeze_sha256=digest(path),
                  limits='Point-foot constant-height balance surrogate, not a full-body CoM, mesh, collision, visual, camera or counter result.')
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with Path(freeze['result_path']).open('xb') as out:
        out.write((encoded+'\n').encode())
    print(encoded)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze', type=Path)
    run(parser.parse_args().freeze)
