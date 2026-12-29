"""Identify measured exterior support before moving the scan; never synthesize underbody."""
from parts import *
from scipy.spatial import cKDTree
def supported(pts,clean):
    x,h,z=local(pts)
    mesh=np.asarray([list(map(float,line.split()[1:4])) for line in open('export_refined.obj') if line.startswith('v ')])
    mx,mh,mz=local(mesh)
    ref=mesh[(mh>.17)&(abs(mx)<1.14)&(abs(mz)<2.53)]
    gap=cKDTree(ref).query(pts,workers=3)[0]
    wheel=(abs(x)>.67)&(abs(x)<.99)&(np.minimum(abs(z+1.28),abs(z-1.47))**2+(h-.32)**2<.32**2)
    if clean==2:
        # Avoid dropping scanned glass when the depth mesh lacks glass returns.
        cap=np.where(h>.57,.45,.16)
        return ((gap<cap)&(h>.18)&(abs(z)<2.407))|wheel
    return ((gap<.095)&(h>.175))|wheel
