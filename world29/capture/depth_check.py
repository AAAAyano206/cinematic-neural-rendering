"""Check same-frame depth scale and alignment on a few downloaded raw-mesh views."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from screen import HERE

sys.dont_write_bytecode = True
sys.path.insert(0,str(HERE.parents[1]/'p1optic/real'))
from register_capture import rasterize, read_camera, read_obj


def main():
    for folder in sorted((HERE/'samples').iterdir()):
        if not (folder/'export.obj').is_file():
            continue
        vertices,faces=read_obj(folder/'export.obj')
        output={}
        for raw_depth in sorted(folder.glob('depth_*.png')):
            frame=raw_depth.stem.removeprefix('depth_')
            im=cv2.imread(str(raw_depth),cv2.IMREAD_UNCHANGED)
            conf=cv2.imread(str(folder/f'conf_{frame}.png'),cv2.IMREAD_UNCHANGED)
            cam=read_camera(folder/f'frame_{frame}.jpg',im.shape[1])
            mesh=rasterize(vertices,faces,cam)
            valid=np.isfinite(mesh)&(conf==2)&(im>=1000)&(im<=9000)
            if not valid.any():
                continue
            depth=im[valid]/1000
            residual=mesh[valid]-depth
            output[frame]=dict(pixels=int(valid.sum()),
                median_mesh_to_depth_ratio=float(np.median(mesh[valid]/depth)),
                median_abs_error_m=float(np.median(abs(residual))),
                p90_abs_error_m=float(np.quantile(abs(residual),.9)))
        (folder/'depth_check.json').write_text(json.dumps(output,indent=2)+'\n')
        print(folder.name,json.dumps(output),flush=True)


if __name__=='__main__':
    main()
