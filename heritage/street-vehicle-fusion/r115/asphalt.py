"""Wet ground microstructure on a calibrated plane. Macro lighting and ground shadows stay in place."""
import cv2,numpy as np, time,hashlib,json,shutil
from pathlib import Path
d=Path(__file__).resolve().parent
p=d.parent
def src(i):return p/('finish' if i==6 else 'wheels/final')/f'{i:02}.png'
def read(i):return cv2.imread(str(src(i)))
def blur(x,s):return cv2.GaussianBlur(x,(0,0),s)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
# Top edge of the visible tarmac, interpolated along x, below the outer silhouette.
bounds={
 2:[(0,612),(220,612),(236,807),(250,819),(390,846),(498,854),(590,853),(615,861),(662,880),(733,880),(770,862),(789,819),(1160,751),(1190,783),(1240,790),(1270,781),(1290,749),(1300,730),(1355,700),(1365,610),(1536,610)],
 3:[(0,690),(166,690),(179,783),(308,800),(341,825),(390,843),(445,837),(485,806),(1049,806),(1090,839),(1162,845),(1223,812),(1373,785),(1390,670),(1536,670)],
 4:[(0,660),(216,660),(233,740),(263,755),(284,783),(337,790),(365,780),(379,757),(723,789),(759,836),(795,848),(852,844),(894,794),(1080,779),(1122,756),(1217,734),(1225,570),(1536,567)],
 6:[(0,657),(127,657),(146,779),(179,799),(312,811),(349,843),(391,860),(451,861),(496,840),(521,796),(1100,796),(1110,812),(1143,843),(1185,856),(1242,854),(1280,831),(1310,805),(1340,814),(1424,792),(1430,640),(1536,641)]}
cam=json.loads((p/'rig/bundle.json').read_text())['cases'][0]['views']
rng=np.random.default_rng(1145)
tech=time.perf_counter()
def texture():
    # Empirical residual law after removing low frequencies from the two intact views.
    hist=[]
    for i in [1,5]:
        a=read(i)[934:1014,360:1170].astype('f').mean(2)
        hist.append(((a-blur(a,2.6))/(blur(a,4)+15)).flatten())
    h=np.hstack(hist)
    return np.quantile(h,np.linspace(.01,.99,4096)).astype('f')
h=texture()
def field(n):
    a=rng.standard_normal((n,n),dtype='f')
    return a
tex=field(3072)
Y,X=np.mgrid[500:1024,0:1536].astype('f')
def plane(i):
    m=np.array(cam[str(i)]['P'])[:,[0,2,3]]
    uv=cv2.perspectiveTransform(np.stack([X,Y],axis=2),np.linalg.inv(m))
    def noise(scale):
        u=uv*scale+1536
        return cv2.remap(tex,u,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    raw=noise(165)*.70+noise(67)*.18+noise(390)*.96
    raw=blur(raw,.46)
    z=(raw-blur(raw,3))
    z/=np.sqrt(blur(z*z,12)+.0001)
    # Map a random field to the empirical wet grit distribution.
    q=np.clip(2048*(1+np.tanh(.84*z+.021*z**3)),0,4095).astype(int)
    return h[q]
def render(i):
    whole=read(i)
    a=whole[500:].astype('f')
    b=np.array(bounds[i])
    q=np.interp(X,b[:,0],b[:,1])
    mask=np.clip((Y-q)/13.,0,1)*np.clip((Y-600)/135,0,1)
    mask=(mask*mask*(3-2*mask)).astype('f')
    val=a.mean(2)
    macro=blur(a,2.8)
    # Retain cracks, paint, grass, sidewall and contact shadows.
    grad=blur(val,1.75)
    edge=np.hypot(*np.gradient(grad))
    protect=np.maximum(np.clip((edge-3)/6,0,1),np.clip((np.ptp(macro,2)-11)/13,0,1))
    mask*=1-blur(protect,1.1)*.94
    mask*=np.clip((grad-3)/12.,0,1)
    if i==3:mask*=.48
    rough=plane(i)
    low=blur(val,2.65);high=val-low
    residual=rough*(low+14)*(.69+.25*np.clip((Y-690)/240,0,1))
    offset=mask*(residual-.97*high)
    dst=np.clip(np.rint(a+offset[:,:,None]),0,255).astype('uint8')
    whole[500:]=dst
    return whole,mask
def corr(a):
    x=a.astype('f').mean(2)
    r=x-blur(x,2.65)
    return [round(float(r.std()),3)]+[round(float(np.corrcoef(r[:,n:].flatten(),r[:,:-n].flatten())[0,1]),3) for n in (1,2,4)]
out=d/'final';out.mkdir(exist_ok=True)
result=[];pairs=[];thumbs=[]
for i in range(1,7):
    file=out/f'{i:02}.png'
    a=read(i)
    if i in bounds:
        v,mask=render(i);cv2.imwrite(str(file),v)
        cv2.imwrite(str(d/f'mask-0{i}.png'),np.uint8(np.rint(mask*255)))
    else:shutil.copyfile(src(i),file);v=a
    x={2:680,4:850}.get(i,420)
    c,f=[im[890:995,x:x+620]for im in (a,v)]
    if i in bounds:pairs.append(np.hstack([c,f]))
    thumbs.append(cv2.resize(v,(720,480),interpolation=cv2.INTER_AREA))
    result.append(dict(i=i,src=sha(src(i)),output=sha(file),changed=int(np.sum(np.any(a!=v,axis=2))),before=corr(c),after=corr(f)))
    print(i,result[-1]['before'],result[-1]['after'])
cv2.imwrite(str(d/'grit.png'),np.vstack(pairs))
cv2.imwrite(str(d/'six.jpg'),np.vstack([np.hstack(thumbs[j:j+2]) for j in (0,2,4)]),[cv2.IMWRITE_JPEG_QUALITY,96])
(d/'run.json').write_text(json.dumps(dict(seed=1145,seconds=time.perf_counter()-tech,views=result),indent=2)+'\n')
