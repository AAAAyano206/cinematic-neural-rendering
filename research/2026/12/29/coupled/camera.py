"""One camera curve computed from the coupled trial, frozen for all physical comparisons."""
from pathlib import Path
import numpy as np
def track(z):
    # 0.2s Gaussian response, linear boundary continuation.
    u=np.arange(1,37)[:,None];x=.66*z[:,:2]+.34*z[:,10:12]
    p=np.vstack([x[0]+u[::-1]*(x[0]-x[1]),x,x[-1]+u*(x[-1]-x[-2])])
    g=np.exp(-.5*(np.arange(-36,37)/12)**2);g/=g.sum()
    return np.stack([np.convolve(v,g,'valid') for v in p.T],1)
def project(i,path):
    t=i/120
    u=np.clip((t-.78)/1.75,0,1);u=u*u*(3-2*u)
    late=np.clip((t-1.75)/1.15,0,1);late=late*late*(3-2*late)
    center=np.r_[path[i],.72+.38*u]+[0.,-.70*late,-.28*late]
    eye=center+np.array([6.45-6.9*u,-9.4-.85*u,3.35+2.10*u])*(1.+.115*late)
    f=center-eye;f=f/np.linalg.norm(f)
    right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
    V=np.eye(4);V[:3,:3]=np.diag([1,-1,1])@np.stack([right,np.cross(right,f),f])
    V[:3,3]=-V[:3,:3]@eye
    K=np.array([[(686+20*u)*2,0,768],[0,(686+20*u)*2,420],[0,0,1.]])
    return eye,V,K
if __name__=='__main__':
    r=Path(__file__).resolve().parents[1]
    z=np.load(r/'carry/motion.npz')['teacher'].astype(float)
    path=track(z)
    np.savez(r/'inputs/camera.npz',path=path)
