"""Calibrated subject, analytic orbit and body-space deformation probe. Never move the road."""
from fit import *
from parts import local,classify_parts
from look import Look
import subprocess,imageio_ffmpeg,hashlib
def camera(u,w,close):
    # front -> left -> rear -> right. Bench stays on left near the impacted member.
    angle=(.77+.72*u) if close else (2*np.pi*u+.1368)
    center=np.array([.086,.075,.22])
    eye=center+np.array([np.sin(angle),.242,np.cos(angle)])*(3.55 if close else 4.94)
    z=center-eye;z/=np.linalg.norm(z)
    x=np.cross(z,[0.,1.,0.]);x/=np.linalg.norm(x)
    R=np.stack([x,np.cross(z,x),z])
    V=np.eye(4);V[:3,:3]=R;V[:3,3]=-R@eye
    f=(.92 if close else .735)*w
    return X(V),X([[f,0,w/2],[0,f,w*.375],[0,0,1]])
def displacements(xyz):
    obj=classify_parts(xyz)
    x,h,z=local(xyz)
    # A car local +Y = left; the measured point set uses +X toward the left side.
    bell=lambda x:np.maximum(0.,1.-x**2)**2
    door=(obj==3)*(x>.52)*bell((z-.09)/1.14)*bell((h-.63)/.47)
    top=((obj==2)|(obj==3))*np.clip((h-.78)/.55,0,1)**2
    front=np.clip((z+1.10)/1.63,0,1)
    left=np.clip((x+.61)/1.22,0,1)
    roof=np.stack([(1-front)*left,(1-front)*(1-left),front*left,front*(1-left)],1)*top[:,None]
    return X(door[:,None]*np.array([-.99066,0,.13637])),X(roof),obj
def encoder(dest,w,h):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r','120','-i','-','-an','-vcodec','libx264','-crf','16','-preset','veryfast','-threads','5','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
@t.no_grad()
def film(key,bench):
    start=time.time()
    ck=t.load(f'out/{key}/state.pt',weights_only=True,map_location=D)
    s=ck['s'];native=s['xyz'].cpu().numpy()
    look=None
    if ck['mode']:
        look=Look(dict(samples=native),ck['mode']).to(D)
        look.load_state_dict(ck['look'])
    dest=Path('out')/(key+('-rig' if bench else '-orbit'));dest.mkdir(exist_ok=True)
    d,r,ids=displacements(native)
    z=np.load('../display.npz')
    trace=[X(z[k][1,:,20:25]) for k in ('teacher','factor')]
    w=704 if bench else 960
    f=encoder(dest/'normal.mp4',w*2 if bench else w,3*w//2 if bench else 3*w//4)
    samples=[];sparse=[];diff=[];hashes=[]
    for i in range(480):
        v,k=camera(i/480,w,bench)
        rgb=look(s,v) if look else None
        base,a=draw(s,v,k,w,rgb)
        sparse.append(float((a<.5).float().mean()))
        pics=[base.clamp(0,1)]
        if bench:
            for state in trace:
                u=state[i]
                x=s['xyz']+u[0]*d
                x[:,1]-=r@u[1:]
                changed,_=draw(dict(s,xyz=x),v,k,w,rgb)
                pics.append(changed.clamp(0,1))
            delta=(pics[2]-pics[0]).abs()
            diff.append([float((delta.max(2).values>5/255).float().mean()),float((pics[2]-pics[1]).abs().mean())])
            pics.append((delta*5).clamp(0,1))
        raw=[(im*255+.5).byte().cpu().numpy() for im in pics]
        if bench:
            for pic,txt in zip(raw,['01   REST','02   ENGINE DEFORMATION','03   PREDICTED DEFORMATION','04   ABS (03 - 01)   x5']):
                cv.rectangle(pic,(0,0),(w,38),(14,23,31),-1)
                cv.putText(pic,txt,(15,26),0,.58,(236,242,245),1,cv.LINE_AA)
                cv.putText(pic,f'F{i:03}',(w-76,26),0,.58,(117,213,214),1,cv.LINE_AA)
            frame=np.vstack([np.hstack(raw[:2]),np.hstack(raw[2:])])
        else:frame=raw[0]
        if i%80==0:samples.append(cv.resize(frame[:,:,::-1],(480,360),interpolation=cv.INTER_AREA))
        if i==(336 if bench else 74):cv.imwrite(str(dest/'still.jpg'),frame[:,:,::-1],[1,96])
        u=frame.tobytes();hashes.append(hashlib.sha256(u).hexdigest());f.stdin.write(u)
    f.stdin.close();assert not f.wait()
    assert len(set(hashes))==480
    cv.imwrite(str(dest/'six.jpg'),np.vstack([np.hstack(samples[:3]),np.hstack(samples[3:])]),[1,95])
    changed=(d.abs().sum(1)+r.sum(1)>0).cpu().numpy()
    info=dict(key=key,seconds=time.time()-start,sparse=np.mean(sparse),affected=np.bincount(ids[changed],minlength=4).tolist(),
              changed=diff,hashes=hashes)
    (dest/'render.json').write_text(json.dumps(info,indent=1))
    print(key,bench,info['seconds'],info['sparse'],info['affected'])
if __name__=='__main__':film(sys.argv[1],int(sys.argv[2]))
