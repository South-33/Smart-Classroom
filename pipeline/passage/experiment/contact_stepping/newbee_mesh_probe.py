"""Exact native pose reconstruction and insole-conditioned mesh floor feasibility."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import POSE, PRESSURE, LABELS, SEGMENTS, read_columns


MAPPING = dict(pelvis='Pelvis', spine_01='L5', spine_02='T12', spine_03='T8', neck_01='Neck', Head='Head')
for s, side in [('l','Left'), ('r','Right')]:
    for bone, segment in [('clavicle','Shoulder'), ('upperarm','UpperArm'), ('lowerarm','ForeArm'),
                          ('hand','Hand'), ('thigh','UpperLeg'), ('calf','LowerLeg'), ('foot','Foot'), ('ball','Toe')]:
        MAPPING[f'{bone}_{s}'] = side+segment


def floor_check(z, feet, supported):
    """Evaluate original floor and the most permissive constant floor under penetration bound."""
    if (feet.shape != supported.shape or feet.shape != (len(z), 2) or not len(z)
            or not np.isfinite(z).all() or not np.isfinite(feet).all() or not supported.any(0).all()):
        raise ValueError('invalid mesh or support extent')
    highest_floor = float(z.min()+.01)
    required_floor = max(float(np.sort(feet[supported[:,i],i])[math.ceil(.9*supported[:,i].sum())-1]-.02)
                         for i in range(2))

    def at(floor):
        hover = supported & (feet-floor > .02+1e-9)
        hits = supported.sum(0)-hover.sum(0)
        longest = [longest_run(hover[:,i]) for i in range(2)]
        penetration = float(floor-z.min())
        return dict(floor_m=floor, maximum_penetration_m=penetration,
                    support_ticks=supported.sum(0).tolist(), contact_ticks=hits.tolist(),
                    longest_supported_hover_ticks=longest,
                    passes=bool(penetration <= .01+1e-9 and (hits >= .9*supported.sum(0)).all()
                                and max(longest)<=6))
    return dict(native_floor=at(0.), permissive_floor=at(highest_floor),
                necessary_floor_lower_m=required_floor, penetration_floor_upper_m=highest_floor)


def run(freeze_path):
    freeze = json.loads(freeze_path.read_bytes())
    for name, expected in freeze['bindings']['files'].items():
        if digest(Path(name)) != expected:
            raise ValueError('input hash mismatch: '+name)
    source = Path(freeze['source'])
    old = json.loads(Path(freeze['source_result']).read_bytes())
    selected = old['selected']
    window = old['windows'][selected['window']]
    sl = slice(window['start'],window['end']+1)
    t, p = read_columns(source/'xsens.csv', POSE)
    pt, pressure = read_columns(source/'insoles.csv', PRESSURE)
    lt, labels = read_columns(source/'labels.csv', LABELS)
    if not np.array_equal(t,pt) or not np.array_equal(t,lt):
        raise ValueError('clock mismatch')
    t, p, pressure, labels = t[sl], p[sl].astype(float), pressure[sl].astype(float), labels[sl]
    n = len(SEGMENTS)
    poses = [{s:[row[j*3:j*3+3].tolist(),row[n*3+j*4:n*3+j*4+4].tolist()]
              for j,s in enumerate(SEGMENTS)} for row in p]
    supported = (labels[:,2:]=='True') & (pressure.reshape(-1,2,8).max(2)>0)
    out = Path(freeze['output'])
    out.mkdir(parents=True, exist_ok=False)
    spec_path, worker_result = out/'spec.json', out/'mesh.json'
    spec = dict(asset=freeze['asset'], mapping=MAPPING, yaw_deg=selected['yaw_deg'],
                offset_m=selected['arms'][0]['offset_m'], poses=poses,
                timestamps_ms=t.tolist(), worker_result=str(worker_result.resolve()))
    spec_path.write_bytes((json.dumps(spec,separators=(',',':'))+'\n').encode())
    command = [freeze['blender'],'-b','--python-exit-code','1','--python',freeze['worker'],'--',str(spec_path.resolve())]
    with (out/'blender.log').open('wb') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    mesh = json.loads(worker_result.read_bytes()); rows = mesh.pop('rows')
    if len(rows)!=len(t) or any(row['index']!=i or row['timestamp_ms']!=t[i] for i,row in enumerate(rows)):
        raise ValueError('evaluated native clock mismatch')
    head_error = max(row['head_error_m'] for row in rows)
    angle_error = max(row['angle_error_deg'] for row in rows)
    floor = floor_check(np.array([r['min_z_m'] for r in rows]),np.array([r['foot_min_z_m'] for r in rows]),supported)
    # Regional pressure is descriptive, not calibrated force or individual contact-point truth.
    regions = np.array([r['region_min_z_m'] for r in rows])
    pressure = pressure.reshape(-1,2,8)
    regional = np.stack([pressure[:,:,6:].max(2)>=.5,pressure[:,:,:5].max(2)>=.5],axis=2) & supported[:,:,None]
    regional_summary = [[dict(ticks=int(regional[:,i,j].sum()),
                              min_z_m=float(regions[regional[:,i,j],i,j].min()) if regional[:,i,j].any() else None,
                              max_z_m=float(regions[regional[:,i,j],i,j].max()) if regional[:,i,j].any() else None)
                         for j in range(2)] for i in range(2)]
    result = dict(kind='passage_newbee_native_mesh_probe',freeze_sha256=digest(freeze_path),
                  frames=len(t), mapped_head_error_m=head_error, mapped_angle_error_deg=angle_error,
                  mesh=mesh, unique_meshes=len({r['mesh_sha256'] for r in rows}),
                  worker_result_sha256=digest(worker_result), spec_sha256=digest(spec_path),
                  floor=floor, strong_regional_pressure_diagnostics=regional_summary,
                  decision=('contact_candidate_only' if floor['native_floor']['passes'] else 'reject_unscaled_mesh_contact')
                  if head_error<=.002 and angle_error<=.1 else 'reject_pose_reconstruction',
                  limits='Unscaled CC0 mannequin; no participant morphology fit, no independent floor or absolute synchronization. '
                         'Foot-weighted vertices are a sole proxy; heel/forefoot regions are approximate. '
                         'Constant-floor bound is hypothetical, not a permitted root correction. No collision, sliding, visual or camera qualification.')
    Path(freeze['result_path']).write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze',type=Path)
    run(parser.parse_args().freeze)
