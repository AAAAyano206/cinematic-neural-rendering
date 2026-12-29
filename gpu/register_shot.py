"""Couple BA46, factor or dynamics, historic chassis and physical stage in world space."""
from stage import barrier, chassis, camera as chase_camera, asphalt, plate
from orbit import *
from scipy.spatial.transform import Rotation

import draw as road
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cinematic_vehicle_dynamics.footprint import tread_world, pose, rubber
from cinematic_vehicle_dynamics.tread import HUB, ring

def unlit(tex,cam,V,K,row):
    # World metres -> texture coordinates. Camera never drives the paint marks.
    P=K@V[:3,[0,1,3]]
    A=np.array([[90,0,0],[0,90,0],[0,0,1.]])
    im=cv.warpPerspective(tex,P@np.linalg.inv(A),(1536,864),borderMode=cv.BORDER_REFLECT)
    def proj(x):
        h=np.c_[x,np.ones(len(x))]@P.T
        return np.rint(h[:,:2]/h[:,2:]).astype(np.int32)
    overlay=im.copy()
    x=8*int(cam.center_x//8)
    for y in [-6.2,-2.2,1.8,5.8,9.8,13.8,17.8,21.8,25.8,29.8,33.8,37.8]:
        for a in range(x-160,x+88,8):
            pts=[[a,y],[a+2.85,y],[a+2.85,y+.104],[a,y+.104]]
            if np.min((np.c_[pts,np.ones(4)]@P.T)[:,2])>1:cv.fillConvexPoly(overlay,proj(pts),(200,209,213),cv.LINE_AA)
    im=cv.addWeighted(overlay,.5,im,.5,0)
    # A single stripe along the closed proving ground. All coordinates in world space.
    for j in range(x-105,x+63,3):
        rect=np.array([[j,11.4],[j+3,11.4],[j+3,11.6],[j,11.6]])
        if np.min((np.c_[rect,np.ones(4)]@P.T)[:,2])>1:
            cv.fillConvexPoly(im,proj(rect),(83,157,179),cv.LINE_AA)
    im=cv.GaussianBlur(im,(9,3),2.5,sigmaY=.55)
    return im

def project_shadows(bg,xyz,V,intr):
    # Reproject the deformed vehicle samples along world-space light,
    # with a separate occlusion term only for points close to the road.
    pts=xyz[::4].cpu().numpy()
    pts=pts[np.isfinite(pts).all(1)]
    h=np.maximum(pts[:,2],0.)
    m=np.zeros((432,768),np.uint8)
    near=np.zeros_like(m)
    P=intr@V[:3,[0,1,3]]
    def footprint(mask,offset,strength):
        p=np.column_stack((pts[:,:2]+offset,np.ones(len(h),np.float32)))@P.T
        x,y=np.rint(.5*p[:,:2]/np.maximum(.001,p[:,2:])).astype(np.int32).T
        ok=(p[:,2]>0)&(x>=0)&(x<768)&(y>=0)&(y<432)
        np.maximum.at(mask,(y[ok],x[ok]),strength[ok])
    footprint(m,h[:,None]*np.array([.22,.085]),np.uint8(142/(1+.27*h)))
    footprint(near,0,np.uint8(165*np.exp(-8*h)))
    blur=lambda a,k,s:cv.GaussianBlur(cv.dilate(a,np.ones((k,k),np.uint8)),(0,0),s)
    shade=(1.-blur(m,5,5.6)/255.)*(1.-blur(near,3,1.6)/255.)
    return cv.multiply(bg,cv.cvtColor(cv.resize(shade.astype(np.float32),(1536,864)),cv.COLOR_GRAY2BGR),dtype=cv.CV_8U)

def mul(a,b):
    w,x,y,z=a.unbind(-1);W,i,j,k=b.unbind(-1)
    return t.stack((w*W-x*i-y*j-z*k,w*i+x*W+y*k-z*j,w*j-x*k+y*W+z*i,w*k+x*j-y*i+z*W),-1)
def quat(M):
    return X(Rotation.from_matrix(M).as_quat()[[3,0,1,2]].copy())
@t.no_grad()
def run(key,mode,clean=0,stress=0):
    start=time.time()
    shadow='--shadow' in sys.argv
    optics='--optics' in sys.argv
    signature=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
    cameras=hashlib.sha256()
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
    measured=json.loads(Path('scan.json').read_text())
    nodes=np.array(measured['nodes'])[:,:3]
    dist=((f[:,None]-nodes[:,0])/.235)**2+((l[:,None]-nodes[:,1])/.21)**2
    weights=np.exp(-np.minimum(60.,dist))
    weights/=weights.sum(1,keepdims=True)
    cabin=np.clip((h-.79)/.42,0,1)**2*(labels>1)*np.clip((1.65-np.abs(f))/.6,0,1)
    weights*=cabin[:,None]
    support=weights@nodes[:,2]/np.maximum(cabin,1.e-8)
    gap=np.maximum(0.,h-support-.012)*cabin
    W=X(weights)
    gap=X(gap)
    wheel=X(labels==1)
    index=t.as_tensor((f<0).astype(int)*2+(l<0),device=D)
    hub=X(np.c_[np.where(f>0,1.47,-1.28),0*l,0*h-.25])
    # Remove the old tread and inner discs, retain the chassis only.
    fixed=chassis()[:-4*2*1440]
    if '--structure' in sys.argv:
        from light import enhance
        fixed=enhance(fixed)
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
    # Analytic cabin normals are a lighting proxy, not measured reflectance.
    glass=X((labels==2).astype(float))
    cabin=X(np.clip((h-.82)/.42,0,1))
    axes=X(np.c_[np.tanh((f+.2)*2)*np.maximum(0,np.abs(f+.2)-.45)*2.9,
                   np.sign(l)*np.maximum(0,np.abs(l)-.45)*5.,.7+np.clip(h-1.,0,.5)])
    axes=axes/t.linalg.vector_norm(axes,dim=1,keepdim=True).clamp(min=.01)
    def body(row,view,mount,corners):
        M=road._rotation(*row[3:6]);center=np.array([row[0],row[1],.56+row[2]])
        R=M@to_car;L=np.eye(4);L[:3,:3]=R;L[:3,3]=center-R@origin
        rgb=net(model,X(view@L))[use]
        if optics:
            facing=axes@X(M.T)
            ray=X(-view[:3,:3].T@view[:3,3]-center)
            ray=ray/t.linalg.vector_norm(ray)
            nv=(facing@ray).abs().clamp(0,1)
            rz=2*(facing@ray)*facing[:,2]-ray[2]
            skylight=t.sigmoid(6*rz)
            env=X([.19,.18,.16])+skylight[:,None]*X([.38,.435,.50])
            amount=((.22+.34*(1-nv)**4)*glass+.14*cabin).clamp(0,.62)
            rgb=rgb*(1-.42*cabin[:,None]-.18*glass[:,None])
            rgb=rgb+amount[:,None]*env*.62
        xyz=s['xyz']
        if len(row)>10:
            xyz=xyz+row[20].item()*d
        xyz=xyz.clone()
        xyz[:,1]-=W@X(corners)+gap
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
            if optics:
                # Darken occluded underside and vary exposure with roll.
                shade[:len(base)]*=.59+.42*max(0.,-M[2,2])
                shade[:len(base)]*=(.94+.12*t.sin(base[:,0]*28)*t.sin(base[:,1]*31))[:,None]
            a=t.atan2(X(profile[:,2]),X(profile[:,0]))[None,:]+X(row[6:10])[:,None]
            tread=((t.cos(39*a)>.8)*-5.+1.7*t.cos(11*a)).reshape(-1,1)
            shade[-len(tread):]+=tread
            rgb=t.cat([rgb,shade/255])
        return pos,q,rgb
    widths=t.cat([widths.repeat(2,1),X(np.full((len(block),3),.007))])
    opacity=t.cat([opacity.repeat(2),X(np.full(len(block),.985))])
    pack=np.load(sys.argv[2])
    z=pack[mode]
    mounts=pack['mounts'];mb=pack['mounts_b'];cap=pack['cap']
    assert cap.shape==(480,2,16)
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
        if '--track' in sys.argv:
            # Continuous dolly along the pair centre, no cut, same optics and smoothing.
            from scipy.ndimage import gaussian_filter1d
            if i==0:
                ref=np.load('second/motion.npz')['teacher'] if '--locked' in sys.argv else z
                centerline=(ref[:,:2]+ref[:,10:12])*.5
                step=np.arange(1,31)[:,None]
                pad=np.vstack([centerline[0]+step[::-1]*(centerline[0]-centerline[1]),centerline,
                               centerline[-1]+step*(centerline[-1]-centerline[-2])])
                subject=gaussian_filter1d(pad,6.,axis=0)[30:-30]
                delta=np.linalg.norm(ref[:,:2]-ref[:,10:12],axis=1)
                scale=gaussian_filter1d(1.+.058*np.maximum(delta-4,0),12.,mode='nearest')
            u=np.clip((i-70)/265,0,1);u=u*u*(3-2*u)
            center=np.r_[subject[i],.79]
            eye=np.array([4.0-5.7*u,-9.4,3.75+1.55*u])*scale[i]
            cam.eye=center+eye
            aim=-eye/np.linalg.norm(eye)
            right=np.cross(aim,[0.,0.,1.]);right/=np.linalg.norm(right)
            cam.basis=np.stack([right,np.cross(right,aim),aim])
            cam.center_x=float(center[0])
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
        elif shadow:b=unlit(tex,cam,V,intr,row)
        else:b=plate(tex,cam,V,intr,row)
        cameras.update(V.tobytes()+intr.tobytes())
        xyz,q,rgb=[t.cat(v).contiguous() for v in zip(body(row,V,mounts[i],cap[i,0]),body(row[10:20],V,mb[i],cap[i,1]))]
        xyz=t.cat([xyz,block[:,:3]])
        q=t.cat([q,X([1,0,0,0]).expand(len(block),4)])
        rgb=t.cat([rgb,block[:,3:]/255])
        if shadow:b=project_shadows(b,xyz,V,intr)
        col,alpha,_=gsplat.rasterization(xyz,q,widths,opacity,rgb,X(V)[None].contiguous(),K[None].contiguous(),1536,864,packed=True,near_plane=.12,far_plane=60.,rasterize_mode='antialiased')
        bg=X(cv.resize(b,(1536,864))[:,:,::-1].copy())
        pic=(255*col[0]+(1-alpha[0])*bg).clamp(0,255).byte().cpu().numpy()
        if i in [0,105,180,226,280,335,410,479]:shots.append(cv.resize(pic[:,:,::-1],(448,252),interpolation=cv.INTER_AREA))
        if debug:continue
        u=pic.tobytes();enc.stdin.write(u);hashes.append(hashlib.sha256(u).hexdigest())
    if not debug:
        enc.stdin.close();assert not enc.wait()
    cv.imwrite(str(dest/'eight.jpg'),np.vstack([np.hstack(shots[j:j+2]) for j in range(0,8,2)]),[1,96])
    (dest/'render.json').write_text(json.dumps(dict(trajectory=signature,camera=cameras.hexdigest(),flags=sys.argv[3:],renderer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),samples=len(pts),proxy=0 if target=='open' else N,hashes=hashes,seconds=time.time()-start,mode=("split" if target=="split" else mode),key=key,target=target)))
if __name__=='__main__':
    target=sys.argv[1]
    run('ba46','teacher',2)
