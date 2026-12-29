"""Seed far geometry from triangulated features, then adaptively split only supported Gaussians."""
import pycolmap as p
from fit import *
from scipy.spatial import cKDTree
from gsplat.strategy import DefaultStrategy
def seed(b):
    r=p.Reconstruction('ba/sparse')
    names={f'frame_{k}.jpg':i for i,k in enumerate(b['ids'])}
    x=np.array([v.projection_center() for v in r.images.values()]);y=b['poses'][[names[v.name] for v in r.images.values()],:3,3]
    u,s,v=np.linalg.svd((y-y.mean(0)).T@(x-x.mean(0)))
    scale=s.sum()/np.square(x-x.mean(0)).sum()
    pts=[q for q in r.points3D.values() if q.track.length()>=2]
    xyz=(np.stack([q.xyz for q in pts])-x.mean(0))@(u@v).T*scale+y.mean(0)
    rgb=np.stack([q.color for q in pts])/255.
    ok=np.linalg.norm(xyz,axis=1)<45
    return xyz[ok],rgb[ok]
def adapt(key,steps,w,extra,depth_weight,weight):
    b=np.load('robust.npz' if key.startswith('rob') else 'align.npz');tr=np.flatnonzero(b['group']==0);dev=np.flatnonzero(b['group']==1)
    tic=time.monotonic();rng=np.random.default_rng(2912);t.manual_seed(2912)
    V,K=cams(b,w);xyz,rgb=seed(b)
    if extra:
        a=b['samples'];a=a[(a[:,7]==2)&(a[:,6]<4.7)]
        a=a[rng.choice(len(a),min(extra,len(a)),replace=False)]
        xyz=np.r_[xyz,a[:,:3]];rgb=np.r_[rgb,a[:,3:6]]
    rad=np.mean(cKDTree(xyz).query(xyz,k=4)[0][:,1:],axis=1)
    n=len(xyz); print('seed',n,np.mean(rgb),flush=True)
    z=dict(means=X(xyz),scales=X(np.log(rad.clip(.004,.28)))[:,None].repeat(1,3),quats=X([[1.,0,0,0]]).repeat(n,1),opacities=X(np.full(n,-1.5)),rgb=X(rgb))
    z={k:nn.Parameter(v.contiguous()) for k,v in z.items()}
    opt={k:t.optim.Adam([z[k]],lr=lr,fused=True)for k,lr in zip(z,[.0016,.009,.002,.045,.008])}
    policy=DefaultStrategy(refine_start_iter=300,refine_every=150,refine_stop_iter=int(.75*steps),reset_every=3000,grow_grad2d=weight,prune_scale3d=.2)
    policy.check_sanity(z,opt)
    state=policy.initialize_state(scene_scale=4.)
    dest=Path('out')/key;dest.mkdir(exist_ok=True)
    ledger=dict(key=key,seed=2912,steps=steps,width=w,extra=extra,depth=depth_weight,threshold=weight,trace=[])
    frames={i:load(b['ids'][i],w)for i in np.r_[tr,dev]}
    dep={i:depth(b['ids'][i])for i in tr}
    def project(i,train):
        out,a,info=gsplat.rasterization(z['means'],z['quats'],z['scales'].exp(),z['opacities'].sigmoid(),z['rgb'],V[i:i+1].contiguous(),K[i:i+1].contiguous(),w,w*3//4,packed=True,near_plane=.12,far_plane=32.,render_mode='RGB+ED' if train else 'RGB',rasterize_mode='antialiased')
        return out[0,:,:,:3]+(1-a[0])*X([.48,.5,.52]),out[0,:,:,-1],info
    for j in range(steps):
        if not j%len(tr):rng.shuffle(tr)
        i=tr[j%len(tr)]
        for o in opt.values():o.zero_grad(set_to_none=True)
        im,d,info=project(i,True)
        policy.step_pre_backward(z,opt,state,j,info)
        gt=frames[i].float()/255
        err=(im-gt).abs()
        target,m=dep[i]
        pred=t.nn.functional.interpolate(d[None,None],size=target.shape,mode='bilinear',align_corners=False)[0,0]
        loss=err.mean()+depth_weight*((pred-target).abs().clamp_max(.3)*m).sum()/m.sum().clamp_min(20)
        loss.backward();opt['means'].param_groups[0]['lr']=.0016*.045**(j/steps)
        for o in opt.values():o.step()
        policy.step_post_backward(z,opt,state,j,info,packed=True)
        with t.no_grad():
            z['scales'].clamp_(-7.8,-.8);z['rgb'].clamp_(0,1)
            if len(z['means'])>780000:policy.refine_stop_iter=0
            if j+1 in (300,1200,3200,steps):
                scores={};pics=[]
                for k in dev:
                    im,_,_=project(k,False);scores[str(b['ids'][k])]=round(psnr(im,frames[k].float()/255),3)
                    pics.append(cv.resize((im.clamp(0,1)*255).byte().cpu().numpy()[:,:,::-1],(320,240),interpolation=cv.INTER_AREA))
                row=dict(step=j+1,dev=scores,mean=np.mean(list(scores.values())),n=len(z['means']),seconds=time.monotonic()-tic)
                print(j+1,row['mean'],row['n'],row['seconds'],flush=True)
                cv.imwrite(str(dest/f'dev{j+1}.jpg'),np.vstack([np.hstack(pics[i:i+4])for i in range(0,12,4)]))
                ledger['trace'].append(row);(dest/'fit.json').write_text(json.dumps(ledger,indent=1)+'\n')
    s={k:z[n].detach() for k,n in zip(['xyz','r','q','a','rgb'],z)}
    t.save(dict(s=s,mode=0),dest/'state.pt')
if __name__=='__main__':adapt(sys.argv[1],*map(int,sys.argv[2:5]),*map(float,sys.argv[5:7]))
