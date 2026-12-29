from pathlib import Path
import json,numpy as np,cv2,time
D=Path(__file__).resolve().parent
rig=json.loads((D.parent/'rig/bundle.json').read_text())['cases'][0]
P={int(i):np.array(row['P'])for i,row in rig['views'].items()}
# Local image coordinates on the fascia. 03 mirrored, 01 on passenger side, 06 on passenger side.
f=np.array([[67,57],[160,70],[171,153],[110,173],[54,162],[50,155],[56,106],
 [76,69],[158,71],[97,152],[68,142],[88,79],[147,76],[95,146],[72,140]],float)
l=np.array([[128,68],[172,62],[173,112],[166,127],[112,131],[108,128],[116,99],
 [126,75],[168,65],[139,121],[114,117],[131,78],[162,69],[136,116],[118,115]],float)
edge=np.array([[96,79],[125,80],[127,132],[126,147],[80,150],[74,144],[81,111]],float)
def proj(M,X):
 h=X@M[:,:3].T+M[:,3]
 return h[:,:2]/h[:,2:]
def lift():
 F=P[1].copy();F[:,0]*=-1
 X=cv2.triangulatePoints(F,P[3],(f+[365,633]).T,(l*[-1,1]+[359,638]).T)
 return (X[:3]/X[3:]).T
if __name__=='__main__':
 x=lift();dest=proj(P[6],x*[-1,1,1])-[1290,630]
 print(np.round(np.c_[x,dest,proj(P[3],x)*[-1,1]+[359,-638]-l],2))
 for fn in (cv2.estimateAffine2D,cv2.estimateAffinePartial2D):
  M=fn(dest[:7],edge,ransacReprojThreshold=6)[0];print(M);print((dest@M[:,:2].T+M[:,2]).round(1))

def model():
    x=lift()
    right=x*[-1,1,1]
    dest=proj(P[6],right)-[1290,630]
    A=cv2.estimateAffine2D(dest[:7],edge,ransacReprojThreshold=6)[0]
    uv=dest@A[:,:2].T+A[:,2]
    # Local outline registration: lock existing outer lip; interior vertices come from stereo.
    uv[:7]=edge
    return right,dest,uv,A
def raster():
    right,raw,uv,A=model()
    tri=[[0,1,8],[0,8,7],[1,2,8],[8,2,9],[9,2,3],[3,4,9],[4,10,9],[4,5,10],[5,6,10],[6,7,10],[6,0,7],[7,8,12],[7,12,11],[11,12,13],[11,13,14],[7,11,14],[7,14,10],[10,14,13],[10,13,9],[12,8,9],[12,9,13]]
    uvw=np.c_[uv,np.ones(len(uv))]
    yy,xx=np.mgrid[:200,:200]
    view=np.stack([xx,yy,np.ones_like(xx)],-1)
    field=np.full((200,200,3),np.nan)
    Z=right@P[6][2,:3]+P[6][2,3]
    for idx in tri:
        w=view@np.linalg.inv(uvw[idx])
        mask=w.min(2)>=-1e-6
        w=w[mask]/Z[idx]
        field[mask]=(w/w.sum(1,keepdims=True))@right[idx]
    valid=np.isfinite(field[:,:,0])
    return right,raw,uv,A,tri,field,valid
