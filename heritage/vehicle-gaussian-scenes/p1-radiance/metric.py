"""Restore monocular scale against the original, immutable training camera centers."""
import numpy as np,json
from scipy.spatial.transform import Rotation,Slerp
b=np.load('base.npz');a=b['poses'];c=np.load('corrected.npy')
tr=np.flatnonzero(b['group']==0)
x=c[tr,:3,3];y=a[tr,:3,3]
x0=x.mean(0);y0=y.mean(0)
U,S,V=np.linalg.svd((y-y0).T@(x-x0))
R=U@V;assert np.linalg.det(R)>.999
scale=S.sum()/((x-x0)**2).sum()
c[tr,:3,3]=(x-x0)@R.T*scale+y0
c[tr,:3,:3]=R@c[tr,:3,:3]
shifts=c[tr,:3,3]-y
drift=np.linalg.norm(shifts,axis=1)
angles=Rotation.from_matrix(c[tr,:3,:3]@a[tr,:3,:3].transpose(0,2,1))
print('scale',scale,'drift',np.percentile(drift,[25,50,90,99,100]),'deg',np.percentile(np.rad2deg(angles.magnitude()),[50,90,100]))
for i in np.flatnonzero(b['group']!=0):
    c[i,:3,3]=a[i,:3,3]+np.array([np.interp(i,tr,row) for row in shifts.T])
    c[i,:3,:3]=Slerp(tr,angles)(i).as_matrix()@a[i,:3,:3]
np.save('metric.npy',c)
d=json.load(open('ba/report.json'));d.update(scale=float(scale),drift_corrected_m=np.percentile(drift,[50,90,100]).tolist())
open('ba/metric.json','w').write(json.dumps(d,indent=2)+'\n')
