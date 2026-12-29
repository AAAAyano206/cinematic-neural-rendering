"""Neural skins driven by predicted poses and damage. The missing underside is intentionally visible."""
from orbit import *
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
import draw as road
def mul(a,b):
    w,x,y,z=a.unbind(-1);W,i,j,k=b.unbind(-1)
    return t.stack((w*W-x*i-y*j-z*k,w*i+x*W+y*k-z*j,w*j-x*k+y*W+z*i,w*k+x*j-y*i+z*W),-1)
def quat(M):
    return X(Rotation.from_matrix(M).as_quat()[[3,0,1,2]].copy())
@t.no_grad()
def run(key,mode,clean=0,stress=0):
    start=time.time()
    ck=t.load('out/'+key+'/state.pt',weights_only=True,map_location=D)
    model=ck['s'];pts=model['xyz'].cpu().numpy()
    net=Look(dict(samples=pts),ck['mode']).to(D);net.load_state_dict(ck['look'])
    ids=classify_parts(pts)
    if clean:
        from support import supported
        ids[~supported(pts,clean)]=0
    use=t.tensor(ids>0,device=D)
    s={k:v[use].contiguous() for k,v in model.items()}
    pts=pts[ids>0]
    d,roof,labels=displacements(pts)
    to_car=np.array([[.13637,0,.99066],[.99066,0,-.13637],[0,1,0.]])
    origin=np.array([.086,-.085,.22])
    l,h,f=local(pts)
    wheel=X(labels==1)
    index=t.as_tensor((f<0).astype(int)*2+(l<0),device=D)
    hub=X(np.c_[np.where(f>0,1.47,-1.28),0*l,0*h-.25])
    def body(row,view):
        M=road._rotation(*row[3:6]);center=np.array([row[0],row[1],.56+row[2]])
        R=M@to_car;L=np.eye(4);L[:3,:3]=R;L[:3,3]=center-R@origin
        rgb=net(model,X(view@L))[use]
        xyz=s['xyz']
        if len(row)>10:
            xyz=xyz+row[20].item()*d
            xyz[:,1]-=roof@X(row[21:25])
        pos=(xyz-X(origin))@X(to_car.T)
        theta=X(row[6:10])[index]*wheel
        co,si=theta.cos(),theta.sin()
        dx,dy,dz=(pos-hub).unbind(1)
        pos=t.stack([dx*co+dz*si,dy,dz*co-dx*si],1)+hub
        axis=t.stack([(theta*.5).cos(),theta*0,(theta*.5).sin(),theta*0],1)
        q=mul(quat(M),mul(axis,mul(quat(to_car),s['q'])))
        return pos@X(M.T)+X(center),q,rgb
    z=np.load('../second/display.npz' if stress else '../display.npz')
    variant=2 if stress else 1
    dest=Path('out')/(('edge-' if stress else {0:'motion-',1:'support-',2:'adaptive-'}[clean])+mode);dest.mkdir(exist_ok=True)
    enc=encoder(dest/'normal.mp4',1536,864); hashes=[];shots=[]
    for i in range(480):
        cam=road._Camera(i);V=np.eye(4)
        V[:3,:3]=np.diag([1,-1,1])@cam.basis;V[:3,3]=-V[:3,:3]@cam.eye
        K=X([[cam.focal*2,0,768],[0,cam.focal*2,cam.screen_y*2],[0,0,1]])
        b=np.empty((432,768,3),'uint8')
        road._road(b,cam)
        row=z[mode][variant,i].copy()
        row[6:10]-=z[mode][variant,0,6:10];row[16:20]-=z[mode][variant,0,16:20]
        road._shadow(b,cam,row[:10]);road._shadow(b,cam,row[10:20])
        road._curb(b,cam,row[26]>(1000 if mode=='teacher' else .5))
        xyz,q,rgb=[t.cat(v).contiguous() for v in zip(body(row,V),body(row[10:20],V))]
        col,alpha,_=gsplat.rasterization(xyz,q,s['r'].exp().repeat(2,1),s['a'].sigmoid().repeat(2),rgb,X(V)[None].contiguous(),K[None].contiguous(),1536,864,packed=True,near_plane=.12,far_plane=60.,rasterize_mode='antialiased')
        bg=X(cv.resize(b,(1536,864))[:,:,::-1].copy())
        pic=(255*col[0]+(1-alpha[0])*bg).clamp(0,255).byte().cpu().numpy()
        cv.rectangle(pic,(0,0),(1536,72),(14,22,30),-1)
        cv.putText(pic,'3DGS   /   '+mode.upper()+'     |     EXTERIOR ONLY',(34,48),0,.92,(222,232,237),2,cv.LINE_AA)
        cv.putText(pic,f'ROLL   {np.rad2deg(row[5]):+.1f} deg       F{i:03}',(1070,48),0,.85,(84,207,205),2,cv.LINE_AA)
        if i in [0,112,196,280,348,479]:shots.append(cv.resize(pic[:,:,::-1],(512,288),interpolation=cv.INTER_AREA))
        if i==200:cv.imwrite(str(dest/'still.jpg'),pic[:,:,::-1],[1,96])
        u=pic.tobytes();enc.stdin.write(u);hashes.append(hashlib.sha256(u).hexdigest())
    enc.stdin.close();assert not enc.wait()
    cv.imwrite(str(dest/'six.jpg'),np.vstack([np.hstack(shots[:3]),np.hstack(shots[3:])]),[1,95])
    (dest/'render.json').write_text(json.dumps(dict(samples=len(pts),hashes=hashes,seconds=time.time()-start,mode=mode,key=key)))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
