"""Seed surface samples only from training RGB-D pairs, in the metric ARKit frame."""
from pathlib import Path
import numpy as np,cv2,json,time
cv2.setNumThreads(1)
p=Path('cap')
def camera(f):
    j=json.loads(f.with_suffix('.json').read_text())
    cw=np.array(j['cameraPoseARFrame']).reshape(4,4)@np.diag([1,-1,-1,1])
    return np.array(j['intrinsics']).reshape(3,3),cw
def build(metric=False):
    rng=np.random.default_rng(2912)
    src=sorted(p.glob('frame_*.jpg'));assert len(src)==185
    poses=[];ks=[];group=[];samples=[]
    y,x=np.mgrid[:192,:256];uv=np.stack([(x+.5)*7.5-.5,(y+.5)*7.5-.5,np.ones_like(y)],2)
    for i,f in enumerate(src):
        k,c=camera(f)
        if metric:c=np.load("metric.npy")[i]
        ks.append(k);poses.append(c)
        group.append({5:1,11:2}.get(i%15,0))
        if group[-1]: continue
        im=cv2.imread(str(f),129);assert im.shape[:2]==(1440,1920)
        s=f.stem[6:]
        d=cv2.imread(str(p/f'depth_{s}.png'),-1).astype('f')/1000
        conf=cv2.imread(str(p/f'conf_{s}.png'),-1)
        rgb=cv2.resize(im,(256,192),interpolation=cv2.INTER_AREA)[:,:,::-1]/255
        xyz=(uv@np.linalg.inv(k).T*d[...,None])@c[:3,:3].T+c[:3,3]
        valid=(d>.4)&(d<10)&((conf>=1)|(rng.random(d.shape)<.14))
        # Keep confident surfaces dense. Thin far depth returns where ARKit drifts most.
        valid &= rng.random(d.shape)<np.where(d<5,.36,.085)
        samples.append(np.dstack([xyz,rgb,d,conf])[valid].astype('f'))
    a=np.concatenate(samples);rng.shuffle(a)
    key=np.floor(a[:,:3]/np.where(a[:,6:7]<5,.018,.056)).astype(np.int64)
    index=np.unique(key@[1000000,1000,1]+(a[:,6]>=5)*10**10,return_index=True)[1]
    ix=rng.choice(index,min(len(index),380000),replace=False)
    print('observations',len(a),'unique',len(index),'init',len(ix),'split',np.bincount(group))
    np.savez('align.npz' if metric else 'base.npz',samples=a[ix],group=group,ks=ks,poses=poses,ids=[f.stem[6:] for f in src])
if __name__=='__main__':build()
