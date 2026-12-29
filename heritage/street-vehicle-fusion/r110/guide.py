"""Plot a technical guide. Never read or edit a generated photograph."""
from pathlib import Path
import cv2 as cv, numpy as np, json,runpy
d=Path(__file__).resolve().parent
a=d.parents[1]/'2026-12-28-anchor101'
cam=json.loads((a/'check/lane-camera.json').read_text())
wheel=runpy.run_path(str(a/'identity/audit-wheel.py'))
(d/'projection').mkdir(exist_ok=True)
for v in json.loads((d/'plates/geometry.json').read_text())['views']:
    i=v['index']
    orig=cam[str(i)]
    pp=np.array(v['K'])@np.linalg.inv(np.array(orig['intrinsics']))
    mask=cv.imread(str(d.parent/f'optics/foreground/{i:02}.png'),0)
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(41,41)))
    pts=max(cv.findContours((mask>0).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],key=cv.contourArea)
    outline=cv.perspectiveTransform(pts.astype('float64'),pp).round().astype('int32')
    grid=np.full((768,1152),215,np.uint8)
    cv.fillPoly(grid,[outline],75)
    for hub in orig['hubs']:
        for radius,tone in [(.329,25),(.239,156),(.044,35)]:
            proj,geo=wheel['wheel_plane'](orig,np.array(hub),radius)
            if geo['incidence_cos']<.30:continue
            ellipse=wheel['project'](pp@proj,wheel['RING']).round().astype('int32')
            cv.fillPoly(grid,[ellipse],tone,lineType=cv.LINE_AA)
    cv.imwrite(str(d/f'projection/{i:02}.png'),grid)
