from model import *
import hashlib
start=time.perf_counter()
src=D.parent/'wheels/final'
def img(i):return cv2.imread(str(src/f'{i:02}.png'))
left=img(3)[638:838,160:360][:,::-1].copy()
front=img(1)[633:833,365:565]
full=img(6);old=full[630:830,1290:1490].copy()
right,raw,uv,A,tri,field,valid=raster()
world=field[valid]
def sample(i,texture,coords,points):
    # Reproject surface points and correct reprojection residuals from local anchor observations.
    def to_uv(x):
        return (proj(P[1],x)-[365,633]) if i==1 else (proj(P[3],x*[-1,1,1])*[-1,1]+[359,-638])
    w=1/np.maximum(np.linalg.norm(points[:,None]-right[None],axis=-1),1e-5)**2
    q=to_uv(points)+(w/w.sum(1,keepdims=True))@(coords-to_uv(right))
    return cv2.remap(texture,q.astype('f')[:,None],None,cv2.INTER_CUBIC)[:,0].astype(float)
u=sample(3,left,l,world)
v=sample(1,front,f,world)
# Preserve high frequencies of the nearest source, attenuate cross-view highlight disagreement.
pred=np.clip(u+.17*np.clip(v-u,-20,20),0,255)
surf=np.zeros_like(old,dtype=float);surf[valid]=pred
mask=np.zeros_like(valid,'uint8')
cv2.fillPoly(mask,[np.int32([[93,82],[103,80],[120,80],[124,84],[125,96],[126,131],[124,143],[120,146],[91,149],[80,148],[76,145],[75,140],[81,115],[86,96]])],255)
def render(first):
    a=valid.astype(float) if first else cv2.GaussianBlur(mask/255.,(5,5),.91)*valid
    return np.uint8(np.clip(np.rint(surf*a[:,:,None]+old*(1-a[:,:,None])),0,255))
first=render(True);finished=render(False)
out=full.copy();out[630:830,1290:1490]=finished
cv2.imwrite(str(D/'06.png'),out)
cv2.imwrite(str(D/'first-crop.png'),first)
cv2.imwrite(str(D/'detail.png'),cv2.resize(np.hstack([front,left,old,first,finished]),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
changed=(out!=full).any(2)
np.testing.assert_array_equal(changed.sum(),(old!=finished).any(2).sum())
meta=dict(positions=right.tolist(),faces=tri,raw=raw.tolist(),registered=uv.tolist(),transform=A.tolist(),outline_error_px=np.linalg.norm(raw[:7]@A[:,:2].T+A[:,2]-edge,axis=1).tolist(),modified=int(changed.sum()),inputs=[sha(src/f'{i:02}.png')for i in range(1,7)],final06=sha(D/'06.png'),seconds=time.perf_counter()-start)
(D/'surface.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta['modified'],meta['seconds'])
