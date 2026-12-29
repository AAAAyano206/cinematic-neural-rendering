"""Bake the hangar facade and an asphalt reflectance field in metres, not movie frames."""
from pathlib import Path
import sys,cv2 as c,numpy as np,hashlib,shutil
d=Path(__file__).resolve().parent
root=d.parents[2];b=d.parent.parent/'2026-12-28-rig112'
o=Path(sys.argv[1]);o.mkdir(exist_ok=True,parents=True)
src=Path(sys.argv[2])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='a23cbaa03a1407b008918fd6edcd2be55cc7f3ba8fc9f930eed0ed677b1fae45'
def save(name,a,q=96):c.imwrite(str(o/name),np.clip(a,0,255).astype('uint8'),[1,q] if name.endswith('jpg') else [])
hdr=c.imread(str(src),-1)
# Render a world-aligned hangar wall, 88m by 16m at 56 texels/m. Camera moves on a parallel track.
V,U=np.mgrid[:896,:4928].astype('f')
X=U/56-44;Y=(896-V)/56-2.84
u=(1416/1800+np.arctan2(X,28.0)/(2*np.pi))*8192
v=(.5-np.arctan2(Y,np.hypot(X,28.))/np.pi)*4096
env=c.remap(hdr,u,v,c.INTER_CUBIC,borderMode=c.BORDER_WRAP).clip(0)
plate=255*(env/(env+.73))**(1/2.2)
# Reflective wet pavement cast under the overcast.
save('hangar.jpg',plate,98)
save('probe.jpg',c.resize(255*(hdr[1620:2270]/(hdr[1620:2270]+.65))**(1/2.2),(3072,256),interpolation=3))
del hdr,plate,env,X,Y,u,v,V,U
rng=np.random.default_rng(116)
H,W=1320,8400 # 60 m x 26.4 m, longitudinal sampling 140/m, depth sampling 50/m
def noise(a,b):
    return c.resize(rng.standard_normal((int(H/a),int(W/b)),dtype=np.float32),(W,H),interpolation=c.INTER_CUBIC)
val=88+noise(75,128)*6+noise(24,37)*3+noise(5,7)*3+noise(1,1)*8
for k in range(255):
    px,py=rng.integers(0,W),rng.integers(0,H)
    n=int(rng.integers(40,130))
    a=rng.uniform(0,6.28);angle=a+np.cumsum(rng.normal(0,.24,n))
    pts=np.stack([px+np.cumsum(7*np.sin(angle)),py+np.cumsum(2.5*np.cos(angle))],1).astype('int32')
    c.polylines(val,[pts],False,float(rng.integers(36,74)),int(rng.integers(1,3)))
for s in (5.8,14.9,25.7,37,44.8):
    i=int((30+23-s)*140);val[:,i-3:i+3]*=.67
road=val[:,:,None]*np.array([1.045,1.012,1.],np.float32)
# Centre of car runs at z=5.4 on this map, X=23-s.
for y0,slope in [(2.52,.018),(10.4,-.021)]:
    xx=(np.arange(W)/140.-30)
    curve=y0+slope*xx+.0047*xx**2
    mask=(np.abs(np.arange(H)[:,None]/50.-curve[None,:])<.077)
    road[mask]*=np.array([.71,1.63,1.93])
for k in range(2):
    mask=np.zeros((H,W),'uint8')
    c.ellipse(mask,((6650,950),(1820,990))[k],(1450,620),0,180,359,1,8)
    road[mask>0]*=[.78,1.61,1.94]
save('road.jpg',road,87)
a=c.imread(str(b/'ground/final/03.png'));cab=c.imread(str(d/'cabin.png'))
assert a.shape==cab.shape==(1024,1536,3)
mask=np.zeros(a.shape[:2],'uint8')
c.fillPoly(mask,[np.int32([[640,543],[700,516],[765,498],[825,494],[809,573],[793,579],[671,582]])],255)
m=c.GaussianBlur(mask,(7,7),1.4)[:,:,None]/255
a=np.rint(a*(1-m)+cab*m).astype('uint8')
save('car.png',a[440:865,150:1390])
shutil.copy(d.parent/'motion/trace.csv',o/'trace.csv')
for name in ['body','glass','paint']:
    f=d.parent/'layers'/(name+'.png')
    if f.exists():save(name+'.png',c.imread(str(f),0)[440:865,150:1390])
