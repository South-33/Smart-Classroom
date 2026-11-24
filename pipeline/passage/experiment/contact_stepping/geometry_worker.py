"""Run the trial's actual renderer loop without writing RGB or masks."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import bpy


class Proxy:
    def __init__(self,target,**overrides):
        self.target=target
        self.overrides=overrides

    def __getattr__(self,name):
        return self.overrides[name] if name in self.overrides else getattr(self.target,name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--renderer',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists():
        raise FileExistsError(args.output)
    raw=args.spec.read_bytes(); spec=json.loads(raw); spec['output_dir']=str(args.output)
    mod=importlib.util.spec_from_file_location('trial',args.renderer)
    r=importlib.util.module_from_spec(mod); mod.loader.exec_module(r)
    calls=0
    def render(**_kw):
        nonlocal calls
        calls+=1
        return {'FINISHED'}
    r.bpy=Proxy(bpy,ops=Proxy(bpy.ops,render=Proxy(bpy.ops.render,render=render)))
    r._actor_mask_outputs=lambda *_a,**_kw: []
    result=r._render_multi_actor(raw,spec)
    assert calls==len(result['samples'])*len(spec['cameras'])


if __name__=='__main__':
    main()
