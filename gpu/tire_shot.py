"""Couple BA46, factor or dynamics, historic chassis and physical stage in world space."""
from stage import barrier, chassis, camera as chase_camera, asphalt, plate
from orbit import *
from scipy.spatial.transform import Rotation

import draw as road
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cinematic_vehicle_dynamics.footprint import tread_world, pose, rubber
from cinematic_vehicle_dynamics.tread import HUB, ring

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
    # Remove the old tread and inner discs, retain the chassis only.
    fixed=chassis()[:-4*2*1440]
    profile=ring()
    # The same wheel surface carries road and obstacle reaction. Add a
    # dark inboard wall separately for the underside, in the same z-sort.
    a,rad=np.mgrid[0:2*np.pi:108j,.025:.315:16j].reshape(2,-1)
    inner=np.stack([rad*np.cos(a),rad*0,rad*np.sin(a)],1)
    local_inner=np.stack([inner+u-[0,np.sign(u[1])*.094,0] for u in HUB])
    rim_col=np.tile(np.where(rad[:,None]<.18,44.,23.),(4,3))
    tone=25.+6*np.cos(profile[:,1]*109)
    tire_col=np.tile(tone[:,None],(4,3))
    extras=np.vstack([fixed[:,3:],rim_col,tire_col])
    extra=X(extras)
    base=X(fixed[:,:3])
    flex='rigid' not in target
    # Keep outer scan faces, remap only the rotating sidewall.
    select=t.as_tensor(labels==1,device=D)
    wid=index[select]
    piv=X(HUB)[wid]
    def tire_surface(v,mat,center,piv):
        if not flex:return v
        n=X(mat[:,1])
        diff=v-(piv@X(mat.T)+X(center))
        w=diff@n
        rad=t.linalg.vector_norm(diff-w[:,None]*n,dim=-1)
        wt=((rad-.194)/.104).clamp(0,1)
        depth=(-v[:,2]).clamp(0,.069)*wt
        v=v+(.22*(w/.106).clamp(-1,1)*depth)[:,None]*n
        v[:,2]+=depth
        if abs(center[0]-63.913)<5:
            from cinematic_vehicle_dynamics.footprint import NORMAL, BOUNDS
            val,ix=t.max(v@X(NORMAL.T)-X(BOUNDS),dim=-1)
            v+=((-val).clamp(0,.08)*wt)[:,None]*X(NORMAL)[ix]
        return v
    block=X(barrier())
    tex=asphalt()
    N=len(extra)
    widths=s['r'].exp()
    opacity=s['a'].sigmoid()
    if target!='open':
        widths=t.cat([widths,X(np.repeat(np.r_[np.full(len(fixed),.0112),np.full(4*len(inner),.009),np.full(4*len(profile),.014)][:,None],3,axis=1))])
        opacity=t.cat([opacity,X(np.full(N,.985))])
    def body(row,view,mount):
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
            # Avoid rotating outer arch points outside the finite wheel.
            mounted=HUB+mount
            outer=pos[select]
            rel=outer-piv
            radius=t.linalg.vector_norm(rel[:,[0,2]],dim=1)
            rel[:,[0,2]]*=t.minimum(.319/radius.clamp(min=.001),t.ones_like(radius))[:,None]
            rel[:,1]=rel[:,1].clamp(-.106,.106)
            pos[select]=rel+X(mounted)[wid]
            pos=t.cat([pos,base])@X(M.T)+X(center)
            pos[:len(pts)][select]=tire_surface(pos[:len(pts)][select],M,center,X(mounted)[wid])
            wall=rubber((local_inner+mount[:,None])@M.T+center,(mounted@M.T+center)[:,None],M[:,1],flex)
            pos=t.cat([pos,X(wall.reshape(-1,3)),X(tread_world(row,flex,mount).reshape(-1,3))])
            q=t.cat([q,quat(M).expand(N,4)])
            # Rotate the material pattern through the periodic tread coordinates.
            shade=extra.clone()
            a=t.atan2(X(profile[:,2]),X(profile[:,0]))[None,:]+X(row[6:10])[:,None]
            tread=((t.cos(39*a)>.8)*-5.+1.7*t.cos(11*a)).reshape(-1,1)
            shade[-len(tread):]+=tread
            rgb=t.cat([rgb,shade/255])
        return pos,q,rgb
    widths=t.cat([widths.repeat(2,1),X(np.full((len(block),3),.007))])
    opacity=t.cat([opacity.repeat(2),X(np.full(len(block),.985))])
    pack=np.load(sys.argv[2])
    z=pack[mode]
    mounts=pack.get('mounts',np.zeros((480,4,3)))
    if np.max(np.abs(pack.get('block',0)))>1.e-7 or abs(float(pack.get('angle',.7926187471506534))-.7926187471506534)>1.e-7:
        raise ValueError("off-axis obstacle probes are for CPU sensitivity only")
    if target in ('edge','split'):
        z=np.load('edge.npz')['teacher' if target=='edge' else 'split'][2]
    dest=Path('out')/target;dest.mkdir(exist_ok=True)
    hashes=[];shots=[]
    debug='--preview' in sys.argv
    if not debug:enc=encoder(dest/'normal.mp4',1536,864)
    for i in ([0,105,180,226,280,335,410,479] if debug else range(480)):
        cam=chase_camera(i,target=='wide',target in ('crane','edge','split'));V=np.eye(4)
        if '--follow' in sys.argv:
            # One continuous track, preserving lens and chassis-relative bearing.
            u=np.clip((i/120-.78)/1.75,0,1);u=u*u*(3-2*u)
            focus=z[i,:2] + [0., .20]
            cam.eye[:2]=focus+[6.45-4.9*u,-9.4-.55*u]
            cam.center_x=float(focus[0])
        if '--wheel' in sys.argv or '--arc' in sys.argv:
            # Independently calculated camera on the same continuous trajectory.
            u=np.clip((i-130)/183,0.,1.);u=u*u*(3-2*u)
            center=z[i,:3].astype(float)+[0,0,.57]
            if '--wheel' in sys.argv:
                center+=road._rotation(*z[i,3:6])@np.array([1.15*(1-u),-.65*(1-u),-.15*(1-u)])
                eye=np.array([2.5-2.3*u,-4.8-1.6*u,1.1+.7*u])
                cam.focal=750.
            else:
                center[1]+=.65*(1-u)
                eye=np.array([-6.+8*u,-8.-1.3*u,5.3-3.6*u])
                cam.focal=740.
            cam.eye=center+eye
            aim=-eye/np.linalg.norm(eye)
            right=np.cross(aim,[0.,0.,1.]);right/=np.linalg.norm(right)
            cam.basis=np.stack([right,np.cross(right,aim),aim])
            cam.center_x=float(center[0])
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
        xyz,q,rgb=[t.cat(v).contiguous() for v in zip(body(row,V,mounts[i]),body(row[10:20],V,np.zeros((4,3))))]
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
    run('ba46','teacher',2)
