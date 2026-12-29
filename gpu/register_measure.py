"""Estimate only aggregate contact landmarks. No scan or weights exported."""
from support import supported,local,classify_parts
import hashlib, numpy as np, torch, json
from pathlib import Path
ck=Path('out/ba46/state.pt')
s=torch.load(ck,map_location='cpu',weights_only=True)['s']
pts=s['xyz'].numpy()
y,h,x=local(pts)
labels=classify_parts(pts)
use=(s['a'].sigmoid().numpy().ravel()>.35)&supported(pts,2)
roof=use&(labels>1)&(h>1.15)
out=dict(sha=hashlib.sha256(ck.read_bytes()).hexdigest(),roof_count=int(roof.sum()),nodes=[],wheels=[])
for a in [-1.12,-.62,-.12,.38,.88]:
 for b in [-.57,-.19,.19,.57]:
  idx=np.flatnonzero(roof&(abs(x-a)<.25)&(abs(y-b)<.19))
  if len(idx)<4:continue
  # Trim isolated high centres, then measure the supported surface.
  top=idx[h[idx]>=np.quantile(h[idx],.76)]
  out['nodes'].append([round(float(f[top].mean()),5) for f in (x,y,h)]+[len(idx)])
for a in [1.47,-1.28]:
 for side in [1,-1]:
  m=use&(labels==1)&(side*y>0)&(a*x>0)
  out['wheels'].append(dict(n=int(m.sum()),x=np.quantile(x[m],[.02,.50,.98]).tolist(),z=np.quantile(h[m],[.02,.50,.98]).tolist(),outer=float(np.quantile(side*y[m],.97))))
print(json.dumps(out,indent=2))
