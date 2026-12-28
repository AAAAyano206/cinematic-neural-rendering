"""Static car at the origin, orbit cameras, calibrated ground rays into a single HDR probe."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np,cv2 as cv
t0=time.monotonic()
src=Path(sys.argv[1]);dst=Path(sys.argv[2]);dst.mkdir(parents=True,exist_ok=True)
cv.setNumThreads(2)
cam=json.loads((Path(__file__).resolve().parents[2]/'2026-12-28-anchor101/check/lane-camera.json').read_text())
env=cv.imread(str(src),-1);H,W=env.shape[:2]
turn=float(sys.argv[3]);ev=float(sys.argv[4]);ph=1.56
poses=[];tiles=[]
for i in range(1,7):
    q=cam[str(i)];A=np.array(q['intrinsics']);m=np.array(q['world_to_camera']);R=m[:3,:3];C=-R.T@m[:3,3]
    # Off-axis lens crop to frame car. Preserve optical centre, orientation and perspective.
    zoom=[2.8,2.04,1.75,2.60,2.8,1.75][i-1]
    old_center=np.array([[272,478],[247,479],[264,477],[282,448],[272,475],[291,473]])[i-1]
    out_center=np.array([576,458])
    K=A.copy();K[:2,:2]*=zoom;K[:2,2]=(A[:2,2]-old_center)*zoom+out_center
    y,x=np.indices((768,1152),dtype='f')
    ray=np.stack((x,y,np.ones_like(x)),-1)@(R.T@np.linalg.inv(K)).T.astype('f')
    # Infinite sky, flat ground, and a 21 m cylindrical approximation to the skyline.
    X,Y,Z=ray.transpose(2,0,1)
    a=X*X+Z*Z;b=X*C[0]+Z*C[2]
    far=(-b+np.sqrt(b*b+a*(21**2-C[0]**2-C[2]**2)))/a
    depth=np.where(Y<0,np.minimum(far,-C[1]/np.minimum(Y,-1e-6)),far)
    xyz=ray*depth[:,:,None]+(C-[0,ph,0]).astype('f')
    u,v,w=xyz.transpose(2,0,1)
    s=((.5-np.arctan2(u,w)/(2*np.pi)+turn/360)%1)*W
    t=(.5-np.arctan2(v,np.hypot(u,w))/np.pi)*H
    rgb=cv.remap(env,s.astype('f'),t.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
    img=np.rint(255*(rgb/(rgb+ev))**(1/2.2)).clip(0,255).astype('uint8')
    cv.imwrite(str(dst/f'{i:02}.png'),img)
    tiles.append(cv.resize(img,(432,288),interpolation=cv.INTER_AREA))
    hubs=np.array(q['hubs']);pts=hubs@R.T+m[:3,3];uv=pts@K.T;uv=uv[:,:2]/uv[:,2:]
    poses.append(dict(index=i,center=C.tolist(),K=K.tolist(),transform=m.tolist(),hubs=uv.tolist(),zoom=zoom))
cv.imwrite(str(dst/'survey.jpg'),np.vstack([np.hstack(tiles[j:j+2]) for j in (0,2,4)]))
(dst/'geometry.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),resolution=[W,H],turn=turn,exposure=ev,views=poses,seconds=time.monotonic()-t0),indent=2)+'\n')
