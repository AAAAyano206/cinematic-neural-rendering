"""Couple BA46, factor or dynamics, historic chassis and physical stage in world space."""
from stage import barrier, chassis, camera as chase_camera, asphalt, plate
from orbit import *
from scipy.spatial.transform import Rotation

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
    extra=X(chassis())
    block=X(barrier())
    tex=asphalt()
    N=len(extra)
    widths=s['r'].exp()
    opacity=s['a'].sigmoid()
    if target!='open':
        widths=t.cat([widths,X(np.full((N,3),.0112))])
        opacity=t.cat([opacity,X(np.full(N,.985))])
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
        if target!='open':
            pos=t.cat([pos,extra[:,:3]])
            q=t.cat([q,quat(M).expand(N,4)])
            rgb=t.cat([rgb,extra[:,3:]/255])
        return pos@X(M.T)+X(center),q,rgb
    widths=t.cat([widths.repeat(2,1),X(np.full((len(block),3),.007))])
    opacity=t.cat([opacity.repeat(2),X(np.full(len(block),.985))])
    z=np.load('motion.npz')[mode]
    if target in ('edge','split'):
        z=np.load('edge.npz')['teacher' if target=='edge' else 'split'][2]
    dest=Path('out')/target;dest.mkdir(exist_ok=True)
    hashes=[];shots=[]
    debug='--preview' in sys.argv
    if not debug:enc=encoder(dest/'normal.mp4',1536,864)
    for i in ([0,105,180,226,280,335,410,479] if debug else range(480)):
        cam=chase_camera(i,target=='wide',target in ('crane','edge','split'));V=np.eye(4)
        V[:3,:3]=np.diag([1,-1,1])@cam.basis;V[:3,3]=-V[:3,:3]@cam.eye
        intr=np.array([[cam.focal*2,0,768],[0,cam.focal*2,cam.screen_y*2],[0,0,1.]])
        K=X(intr)
        row=z[i].copy()
        row[6:10]-=z[0,6:10];row[16:20]-=z[0,16:20]
        if target=='grid':
            b=np.empty((432,768,3),'uint8')
            road._road(b,cam)
            road._shadow(b,cam,row[:10]);road._shadow(b,cam,row[10:20])

            b=cv.resize(b,(1536,864))
        else:b=plate(tex,cam,V,intr,row)
        xyz,q,rgb=[t.cat(v).contiguous() for v in zip(body(row,V),body(row[10:20],V))]
        xyz=t.cat([xyz,block[:,:3]])
        q=t.cat([q,X([1,0,0,0]).expand(len(block),4)])
        rgb=t.cat([rgb,block[:,3:]/255])
        col,alpha,_=gsplat.rasterization(xyz,q,widths,opacity,rgb,X(V)[None].contiguous(),K[None].contiguous(),1536,864,packed=True,near_plane=.12,far_plane=60.,rasterize_mode='antialiased')
        bg=X(cv.resize(b,(1536,864))[:,:,::-1].copy())
        pic=(255*col[0]+(1-alpha[0])*bg).clamp(0,255).byte().cpu().numpy()
        if i in [0,105,180,226,280,335,410,479]:shots.append(cv.resize(pic[:,:,::-1],(448,252),interpolation=cv.INTER_AREA))
        if debug:continue
        u=pic.tobytes();enc.stdin.write(u);hashes.append(hashlib.sha256(u).hexdigest())
    if not debug:
        enc.stdin.close();assert not enc.wait()
    cv.imwrite(str(dest/'eight.jpg'),np.vstack([np.hstack(shots[j:j+2]) for j in range(0,8,2)]),[1,96])
    (dest/'render.json').write_text(json.dumps(dict(samples=len(pts),proxy=0 if target=='open' else N,hashes=hashes,seconds=time.time()-start,mode=("split" if target=="split" else mode),key=key,target=target)))
if __name__=='__main__':
    target=sys.argv[1]
    run('ba46','factor' if target=='forecast' else 'teacher',2)
