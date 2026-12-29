"""Evaluate requested versus observed axle positions. No camera refit or registration."""
import cv2 as cv,numpy as np
import runpy,hashlib,json
from pathlib import Path
d=Path(__file__).resolve().parent
audit=runpy.run_path(str(d.parents[1]/'2026-12-28-relight95/audit/plate_guard.py'))
cam=json.loads((d/'plates/geometry.json').read_text())['views']
hubs=json.loads((d/'observed.json').read_text())
report={}
cv.setNumThreads(1)
for key in ['a','b','c','d','e','f']:
    tiles=[];rows=[];wheels=[]
    for i in range(1,7):
        f=d/f'take/{key if key!="a" else ""}{i:02}.png'
        if key=='b' and i in (1,5):continue
        if key in ('d','e','f'):
            prefix={'d':'cdcccd','e':'cdecce','f':'cdccce'}[key]
            f=d/f'take/{prefix[i-1]}{i:02}.png'
        src=d/f'plates/{i:02}.png'
        photo=cv.imread(str(f));ref=cv.imread(str(src));h,w=photo.shape[:2]
        assert w*2==h*3
        # Large fixed box excludes even unexpectedly enlarged vehicles. Background tested on top and edges.
        stat=audit['evaluate'](ref,photo,[80,210,1072,728],margin=20)
        meta=dict(file=f.name,i=i,size=[w,h],hash=audit['digest'](f),plate=audit['digest'](src),
                  flow=stat['background_flow'],outer_gt16=stat['outside_gt16'])
        if str(i) in hubs[key]:
            obs=np.array(hubs[key][str(i)],float)*[1152/w,768/h]
            truth=np.array(cam[i-1]['hubs'])[([2,3] if i==6 else [0,1])]
            err=np.linalg.norm(obs-truth,axis=1)
            ratio=np.linalg.norm(obs[0]-obs[1])/np.linalg.norm(truth[0]-truth[1])
            meta.update(error_px=err.tolist(),wheelbase_ratio=float(ratio),observed=obs.tolist(),planned=truth.tolist())
            for x,y in hubs[key][str(i)]:
                crop=photo[y-115:y+115,x-115:x+115]
                wheels.append(cv.resize(crop,(150,150),interpolation=cv.INTER_AREA))
        tiles.append(cv.resize(photo,(660,440),interpolation=cv.INTER_AREA))
        rows.append(meta)
    assert len(wheels)==8
    err=[x for rec in rows for x in rec.get('error_px',[])]
    report[key]=dict(rows=rows,median=float(np.median(err)),worst=float(np.max(err)),
                     drift=float(np.median([rec["flow"]["median_px"]for rec in rows if "median_px" in rec["flow"]])),untracked=[rec["i"] for rec in rows if "median_px" not in rec["flow"]])
    print(key,[round(t,1)for t in err],report[key]['median'],report[key]['drift'])
    cv.imwrite(str(d/f'{key}-views.jpg'),np.vstack([np.hstack(tiles[k:k+2])for k in range(0,len(tiles),2)]),[cv.IMWRITE_JPEG_QUALITY,96])
    row=np.hstack(wheels)
    if key=='a':strip=[row]
    elif key!="f":strip.append(row)
cv.imwrite(str(d/'rims.png'),np.vstack(strip))
(d/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
