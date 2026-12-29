"""Diagnostic after inspecting the failure set. Not a new blind test."""
import numpy as np,json
from scipy.spatial.transform import Rotation,Slerp
b=dict(np.load('align.npz'));a=np.load('base.npz')['poses'];c=b['poses'].copy()
tr=np.flatnonzero(b['group']==0)
bad=(np.linalg.norm(c[:,:3,3]-a[:,:3,3],axis=1)>.3)|(np.linalg.norm(c[:,:3,2]-a[:,:3,2],axis=1)>.06)
train_bad=np.intersect1d(tr,np.flatnonzero(bad))
tr=np.setdiff1d(tr,train_bad)
b['group'][train_bad]=3
shift=c[tr,:3,3]-a[tr,:3,3]
delta=Slerp(tr,Rotation.from_matrix(c[tr,:3,:3]@a[tr,:3,:3].transpose(0,2,1)))
for i in np.flatnonzero(b['group']!=0):
    c[i,:3,3]=a[i,:3,3]+np.array([np.interp(i,tr,row)for row in shift.T])
    c[i,:3,:3]=delta(i).as_matrix()@a[i,:3,:3]
b['poses']=c
np.savez('robust.npz',**b)
np.save('track.npy',c)
print('excluded from RGB supervision only',b['ids'][train_bad],flush=True)
