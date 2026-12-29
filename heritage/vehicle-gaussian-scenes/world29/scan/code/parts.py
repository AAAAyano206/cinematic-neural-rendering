"""Object-space support estimated from the subject's refined measurement, in metres."""
import numpy as np
def local(xyz):
    x,y,z=xyz.T
    return (x-.086)*.99066-(z-.22)*.13637,y+.645,(z-.22)*.99066+(x-.086)*.13637
def classify_parts(xyz):
    x,h,z=local(xyz);a=abs(x)
    obj=(a<1.05)&(abs(z)<2.48)&(h>.04)&(h<1.54)
    window=(h>.90)&(h<1.33)&(z<-.1+1.32-(h-.90)*1.30)&(z>-1.64+(h-.90)*1.4)
    wheel=(a>.62)&((np.minimum(abs(z-1.47),abs(z+1.28))**2+(h-.31)**2)<.35**2)
    return np.where(obj,np.where(wheel,1,np.where(window,2,3)),0).astype(np.int64)
