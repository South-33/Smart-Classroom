"""Render native preview geometry directly against its original USD topology."""
import hashlib
import json
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector
import numpy as np
from pxr import Usd, UsdGeom
from bpy_extras.object_utils import world_to_camera_view


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def checked(path, expected):
    p=Path(path)
    if digest(p)!=expected:
        raise ValueError("preview input changed: "+path)
    return p


def run(manifest, key):
    started=time.perf_counter()
    spec=json.loads(manifest.read_bytes())
    case=next(c for c in spec["cases"] if c["key"]==key)
    vertices=np.load(checked(case["path"],case["sha256"]),mmap_mode="r",allow_pickle=False)
    usd=Usd.Stage.Open(str(checked(spec["usd"],spec["usd_sha256"]).resolve()))
    mesh,=[UsdGeom.Mesh(p) for p in usd.Traverse() if p.IsA(UsdGeom.Mesh)]
    with np.load(checked(spec["rig"],spec["rig_sha256"]),allow_pickle=False) as rig:
        if not np.array_equal(np.asarray(mesh.GetPointsAttr().Get(),dtype=float)*.01,rig["points"]):
            raise ValueError("USD point order differs from audited rig")
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    if counts.sum()!=len(ids) or ids.min()<0 or ids.max()>=vertices.shape[1] or len(vertices)!=case["frames"]:
        raise ValueError("invalid native topology or clock")
    faces=np.split(ids,np.cumsum(counts)[:-1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine="BLENDER_WORKBENCH"
    scene.render.resolution_x=640
    scene.render.resolution_y=480
    scene.render.resolution_percentage=100
    scene.render.fps=spec["fps"]
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGB"
    scene.display.render_aa="FXAA"
    shading=scene.display.shading
    shading.light="STUDIO"
    shading.color_type="MATERIAL"
    shading.show_shadows=True
    shading.show_cavity=True
    shading.background_type="WORLD"
    scene.world=bpy.data.worlds.new("Preview background")
    scene.world.color=(.25,.25,.25)
    def convert(v):
        return np.ascontiguousarray(v[:,[0,2,1]]*[1,-1,1],dtype=np.float32)
    bodymesh=bpy.data.meshes.new("Native material topology")
    bodymesh.from_pydata(convert(vertices[0]).tolist(),[],[f.tolist() for f in faces])
    bodymesh.update()
    body=bpy.data.objects.new("Native body",bodymesh)
    scene.collection.objects.link(body)
    def material(obj,name,color):
        mat=bpy.data.materials.new(name);mat.diffuse_color=(*color,1)
        obj.data.materials.append(mat)
    material(body,"Body",(.48,.65,.77))
    for p in bodymesh.polygons:p.use_smooth=True
    def plane(name,x,y,width,length,z,color):
        bpy.ops.mesh.primitive_plane_add(size=1,location=(x,y,z))
        obj=bpy.context.object;obj.name=name;obj.scale=(width,length,1)
        material(obj,name,color)
    # Fixed metre grid, with physical floor at zero and crossing plane X=0.
    plane("Ground",0,0,12,12,0,(.40,.40,.40))
    for i in range(-8,9):
        plane("GridX",i*.25,0,.006,4,.0001,(.22,.22,.22))
        plane("GridY",0,i*.25,4,.006,.0001,(.22,.22,.22))
    plane("Reference X=0",0,0,.018,4,.0002,(.10,.45,.75))
    low=np.array([vertices[:,:,0].min(),-vertices[:,:,2].max(),vertices[:,:,1].min()])
    high=np.array([vertices[:,:,0].max(),-vertices[:,:,2].min(),vertices[:,:,1].max()])
    center=(low+high)/2
    def camera(name,aim,offset,scale):
        data=bpy.data.cameras.new(name);data.type="ORTHO";data.ortho_scale=scale
        obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj)
        obj.location=Vector(aim)+Vector(offset)
        obj.rotation_euler=(Vector(aim)-obj.location).to_track_quat("-Z","Y").to_euler()
        return obj
    full=camera("Full body",(center[0],center[1],.88),(3,-5,2),max(3.5,high[0]-low[0]+1.4))
    feet=camera("Floor side",(center[0],center[1],.30),(0,-5,.12),max(1.4,high[0]-low[0]+.25))
    folder=manifest.parent/key;folder.mkdir(exist_ok=False)
    rows=[]
    for tick,v in enumerate(vertices):
        coords=convert(v)
        bodymesh.vertices.foreach_set("co",coords.ravel())
        bodymesh.update()
        bpy.context.view_layer.update()
        delivered=np.empty(coords.size,dtype=np.float32)
        bodymesh.vertices.foreach_get("co",delivered)
        if not np.array_equal(delivered,coords.ravel()):
            raise ValueError("renderer vertex upload differs")
        scene.camera=full
        margin=min(min(p.x,1-p.x,p.y,1-p.y) for p in
                   (world_to_camera_view(scene,full,Vector((x,y,z)))
                    for x in (coords[:,0].min(),coords[:,0].max())
                    for y in (coords[:,1].min(),coords[:,1].max())
                    for z in (coords[:,2].min(),coords[:,2].max())))
        if margin<=0:raise ValueError("full-body view clips native mesh")
        row=dict(tick=tick,geometry_sha256=hashlib.sha256(v.tobytes()).hexdigest(),full_margin=margin)
        for label,cam in (("full",full),("feet",feet)):
            scene.camera=cam
            image=folder/f"{label}-{tick:04d}.png"
            scene.render.filepath=str(image.resolve())
            bpy.ops.render.render(write_still=True)
            row[label+"_sha256"]=digest(image)
        rows.append(row)
    result=dict(kind="native_preview_render",geometry_sha256=digest(manifest),case=key,
                blender=bpy.app.version_string,vertices=vertices.shape[1],faces=len(faces),
                native_fps=spec["fps"],frames=rows,render_seconds=time.perf_counter()-started)
    with (folder/"render.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2);f.write("\n")


if __name__=="__main__":
    p,key=sys.argv[sys.argv.index("--")+1:]
    run(Path(p),key)
