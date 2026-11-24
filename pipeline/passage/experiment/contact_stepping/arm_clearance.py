"""Single bounded arm-swing reduction using the existing authored idle action."""
import math
from pathlib import Path
import sys

def proximity(distance):
    # Full reduction at close passing distance, smooth return to normal swing.
    x=max(0.,min(1.,(.95-distance)/.25))
    return x*x*(3-2*x)


def arm_bone(name):
    return any(k in name.casefold() for k in ('clavicle','arm','hand','finger','thumb','index','middle','ring','pinky'))


def transform(trial,spec,poses,kw):
    from mathutils import Matrix

    arm=kw['armature']; state=trial._state[arm.name]; own=state['spec']; other=next(a for a in spec['actors'] if a['actor_id']!=own['actor_id'])
    samples=own['trajectory']['samples']; neighbors=other['trajectory']['samples']; idle=state['idle']; start,end=map(float,idle.frame_range)
    phases=[start+(float(s['timestamp_ms'])*float(own['clip_fps'])/1000)%(end-start) for s in samples]
    neutral=trial._original_sample(armature=arm,action=idle,phases=phases,timeline_frames=kw['timeline_frames'])
    for a,b,s,n in zip(poses,neutral,samples,neighbors,strict=True):
        f=proximity(math.dist(s['position_m'][:2],n['position_m'][:2])) if s['actor_present'] and n['actor_present'] else 0.
        if not f: continue
        for name in a:
            if not arm_bone(name): continue
            if f==1.: a[name]=b[name].copy(); continue
            loc,rot,scale=a[name].decompose(); loc2,rot2,scale2=b[name].decompose()
            a[name]=Matrix.LocRotScale(loc.lerp(loc2,f),rot.slerp(rot2,f),scale.lerp(scale2,f))
    return poses


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).parent))
    import joint_replay
    joint_replay.main(pose_transform=transform)
