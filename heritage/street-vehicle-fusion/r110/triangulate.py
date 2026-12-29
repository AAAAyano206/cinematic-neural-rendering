"""Can two oblique views predict the measured side-view hubs without a car-size prior?"""
from pathlib import Path
import json,cv2 as cv,numpy as np
d=Path(__file__).resolve().parent
views=json.loads((d/'plates/geometry.json').read_text())['views']
P={v['index']:np.array(v['K'])@np.array(v['transform'])[:3] for v in views}
def error(obs):
    h=cv.triangulatePoints(P[2],P[4],obs[2].T.copy(),obs[4].T.copy())
    pts=(h[:3]/h[3]).T
    pred=P[3]@h
    pix=(pred[:2]/pred[2]).T
    return np.linalg.norm(pix-obs[3],axis=1),pts,pix
ref={v['index']:np.array(v['hubs'])[:2]for v in views}
control=error(ref)[0]
assert control.max()<.01, control
results={'control_px':control.tolist()}
rng=np.random.default_rng(110)
for key,run in json.loads((d/'measurements.json').read_text()).items():
    obs={r['i']:np.array(r['observed'])for r in run['rows'] if r['i'] in (2,3,4)}
    err,pts,pred=error(obs)
    trials=[error({i:z+rng.uniform(-3,3,z.shape) for i,z in obs.items()})[0]for _ in range(500)]
    print(key,err.round(2))
    results[key]=dict(xyz=pts.tolist(),predicted=pred.tolist(),side_error_px=err.tolist(),
                  sensitivity_p05_p95=np.percentile(trials,[5,95],axis=0).tolist())
(d/'reprojection.json').write_text(json.dumps(results,indent=2)+'\n')
