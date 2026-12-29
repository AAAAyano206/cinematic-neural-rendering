"""Lower the lens along one continuous tracking move, while leaving the vehicle solve untouched."""
import numpy as np
from camera import project as high
def project(i,path):
    t=i/120
    x=np.clip((t-.85)/1.77,0,1);s=x*x*(3-2*x)
    u=np.clip((t-.78)/1.75,0,1);u=u*u*(3-2*u)
    late=np.clip((t-1.75)/1.15,0,1);late=late*late*(3-2*late)
    center=np.r_[path[i],.72+.38*u]+[0.,-.7*late,-.28*late]
    eye,_,K=high(i,path)
    eye=eye*(1.-s)+(center+[3.8,-10.2,1.07])*s
    f=center-eye;f=f/np.linalg.norm(f)
    right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
    V=np.eye(4);V[:3,:3]=np.diag([1,-1,1])@np.stack([right,np.cross(right,f),f])
    V[:3,3]=-V[:3,:3]@eye
    return eye,V,K
