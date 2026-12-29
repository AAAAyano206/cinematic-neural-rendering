"""Extract and verify a small cross-section of files for the visually cleared shortlist."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import cv2
import numpy as np

from screen import ARCHIVES, HERE, central_catalogue, extract


def obj_points(path):
    vertices, faces = [],0
    with path.open() as obj:
        for line in obj:
            if line.startswith('v '):
                vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith('f '):
                faces += 1
    if not vertices or not faces:
        raise ValueError('Expected mesh vertices and faces')
    return np.asarray(vertices),faces


def write_views(folder, vertex_sets, center_xz, center_y):
    all_views=json.loads((folder/'views.json').read_text())
    rows,calibration={},{}
    for target in range(0,360,45):
        name=min(all_views,key=lambda n:abs((all_views[n]['azimuth']-target+180)%360-180))
        if name in rows:
            continue
        meta=json.loads((folder/(name+'.json')).read_text())
        image=cv2.imread(str(folder/(name+'.jpg')),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        h,w=image.shape[:2]
        p=np.asarray(meta['projectionMatrix']).reshape(4,4)
        k=np.asarray(meta['intrinsics']).reshape(3,3)
        reconstructed=np.array([[p[0,0]*w/2,0,(1-p[0,2])*w/2-.5],
                                [0,p[1,1]*h/2,(1+p[1,2])*h/2-.5],[0,0,1]])
        transform=np.asarray(meta['cameraPoseARFrame']).reshape(4,4)
        w2c=np.diag([1,-1,-1,1])@np.linalg.inv(transform)
        calibration[name]=dict(max_intrinsics_difference_px=float(np.max(abs(k-reconstructed))),
                               pose_det=float(np.linalg.det(transform[:3,:3])))
        panels=[cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)]
        for label,vertices in vertex_sets.items():
            mask=((np.linalg.norm(vertices[:,[0,2]]-center_xz,axis=1)<2.8)&
                  (vertices[:,1]>center_y-1)&(vertices[:,1]<center_y+1.6))
            world=vertices[mask]
            xyz=world@w2c[:3,:3].T+w2c[:3,3]
            xyz=xyz[xyz[:,2]>.10]
            xyz=xyz@k.T
            uv=xyz[:,:2]/xyz[:,2:3]
            uv=np.rint((uv+.5)*np.array([320/w,240/h])-.5).astype(np.int32)
            inside=(uv[:,0]>=0)&(uv[:,0]<320)&(uv[:,1]>=0)&(uv[:,1]<240)
            im=panels[0].copy()
            scatter=np.zeros(im.shape[:2],np.uint8)
            for x,y in uv[inside]:
                scatter[y,x]=1
            hit=scatter.astype(bool)
            im[hit]=.8*np.array([240,205,35])+.2*im[hit]
            panels.append(im)
        labels=[f'{name}   {all_views[name]["azimuth"]:.1f} deg',*vertex_sets]
        stacked=[]
        for image,label in zip(panels,labels):
            image=cv2.copyMakeBorder(image,20,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
            cv2.putText(image,label,(8,14),cv2.FONT_HERSHEY_SIMPLEX,.44,(230,230,230),1,cv2.LINE_AA)
            stacked.append(image)
        rows[name]=np.hstack(stacked)
    if rows:
        cv2.imwrite(str(folder/'geometry_check.jpg'),np.vstack(list(rows.values())),
                    [cv2.IMWRITE_JPEG_QUALITY,88])
    return calibration


def retrieve(archive,car,record):
    folder=HERE/'samples'/car
    files=central_catalogue(archive)[car]
    basic=[n for n in ('export.obj','export_refined.obj','textured_output.obj',
                       'textured_output.mtl','texture_output.mtl','info.json') if n in files]
    names=list(json.loads((folder/'views.json').read_text()))
    for index in np.linspace(0,len(names)-1,4).round().astype(int):
        suffix=names[index].removeprefix('frame_')
        basic.extend(name for name in (f'depth_{suffix}.png',f'conf_{suffix}.png') if name in files)

    def fetch(name):
        target=folder/name
        if not target.is_file():
            target.write_bytes(extract(archive,files[name]))
        return target

    with ThreadPoolExecutor(max_workers=10) as pool:
        local=list(pool.map(fetch,basic))
    textures={}
    for material in local:
        if material.suffix != '.mtl':
            continue
        for line in material.read_text(errors='replace').splitlines():
            if not line.lstrip().startswith('map_'):
                continue
            texture_name=Path(line.split(maxsplit=1)[-1].strip()).name
            exact=files.get(texture_name)
            textures[texture_name]=dict(indexed=exact is not None)
            if exact is not None and exact.compressed <= 15_000_000:
                texture=fetch(texture_name)
                textures[texture_name]['downloaded_bytes']=texture.stat().st_size
    dim = {}
    shapes = {}
    points = {}
    for file in local:
        if file.suffix=='.obj':
            vertices,faces=obj_points(file)
            points[file.name]=vertices
            dim[file.name]=dict(vertex_count=len(vertices),face_count=faces,
                                bounds_lo=vertices.min(axis=0).round(4).tolist(),
                                bounds_hi=vertices.max(axis=0).round(4).tolist())
        if file.suffix=='.png':
            pixels=cv2.imread(str(file),cv2.IMREAD_UNCHANGED)
            shapes[file.name]=dict(shape=list(pixels.shape),dtype=str(pixels.dtype),
                                   min=int(pixels.min()),max=int(pixels.max()))
    visible_points={name:points[name] for name in ('export.obj','export_refined.obj','textured_output.obj')
                    if name in points}
    calibration=write_views(folder,visible_points,record['metrics']['center_xz'],
                            record['metrics']['inferred_aim_y'])
    value=dict(archive=archive,official_zip=f'https://drive.google.com/file/d/{ARCHIVES[archive]}/view',
               selected_members={n.name:n.stat().st_size for n in local},
               mesh=dim,rgbd=shapes,textures=textures,native_projection=calibration,
               indexed_paired_rgb_poses=record['pairs'],indexed_depth=record['has_depth'],
               indexed_confidence=record['has_confidence'])
    (folder/'evidence.json').write_text(json.dumps(value,indent=2)+'\n')
    print(car,json.dumps(value),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('vehicles',nargs='+')
    args=p.parse_args()
    report=json.loads((HERE/'screen.json').read_text())
    for row in report.values():
        if row['vehicle'] in args.vehicles:
            retrieve(row['archive'],row['vehicle'],row)


if __name__=='__main__':
    main()
