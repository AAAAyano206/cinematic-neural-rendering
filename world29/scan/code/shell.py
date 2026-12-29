"""Train-only far field on a 23 m shell. Keep foreground RGB-D, remove suspended high points."""
from prepare import *
b=dict(np.load('base.npz'));a=b['samples']
rng=np.random.default_rng(133)
A=[]; u,v=np.meshgrid(np.arange(0,960,6)+.5,np.arange(0,720,6)+.5)
for i in np.flatnonzero(b['group']==0):
    name=b['ids'][i];k=b['ks'][i];c=b['poses'][i]
    d=cv2.imread('cap/depth_'+name+'.png',-1)*.001
    rgb=cv2.imread('cap/frame_'+name+'.jpg',129)[::6,::6,::-1]/255
    ray=np.stack([2*u-1,2*v-1,np.ones_like(u)],2)@np.linalg.inv(k).T@c[:3,:3].T
    ray/=np.linalg.norm(ray,axis=2,keepdims=True)
    eye=c[:3,3];p=ray@eye
    xyz=eye+ray*(-p+np.sqrt(p*p+23**2-eye@eye))[...,None]
    depth=cv2.resize(d,u.shape[::-1])
    ok=(xyz[:,:,1]>-.7)&((depth>7)|(depth==0)|(ray[:,:,1]>.05))
    A.append(np.dstack([xyz,rgb,depth*0+26,depth*0])[ok])
A=np.concatenate(A);rng.shuffle(A)
ix=np.unique(np.floor(A[:,:3]/.13).astype(int)@[1000000,1000,1],return_index=True)[1]
keep=((a[:,6]<8.0)&(a[:,1]<1.40))|((a[:,7]>=1)&(a[:,1]<2.3))
b['samples']=np.vstack([a[keep],A[ix]]).astype('f')
print('kept, added',keep.sum(),len(ix))
np.savez('align.npz',**b)
