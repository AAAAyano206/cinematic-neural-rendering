"""Cross-fit a small residual radiance network with an explicit support constraint."""
import json,time,sys,hashlib
from pathlib import Path
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
t.set_num_threads(1)
t.backends.cudnn.allow_tf32=True
t.backends.cuda.matmul.allow_tf32=True
def observation(key):
    a=np.load(Path(__file__).parent/'pack'/(key+'.npz'))
    def gpu(x):return t.as_tensor(x.copy(),device='cuda',dtype=t.float32)
    rgb=gpu(a['rgb']).permute(2,0,1)[None]/255
    alpha=gpu(a['alpha'])[None,None]/255
    y,x=np.indices((600,800))
    ring=np.zeros(y.shape,np.float32)
    for cx,cy,rx,ry in a['rings']:
        r=np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
        ring=np.maximum(ring,np.clip((1.22-r)/.20,0,1))
    wheel=gpu(ring)[None,None]
    gate=alpha*(1-wheel)
    target=gpu(a['target']).permute(2,0,1)[None]/255 if a['target'].size else None
    high=rgb-F.avg_pool2d(rgb,5,1,2,count_include_pad=False)
    features=t.cat(((rgb-.25)*3,high*8,alpha,wheel),1)
    return features,rgb,gate,target
def run(fold,out,revision):
    st=time.monotonic()
    seed=10500+fold
    np.random.seed(seed);t.manual_seed(seed)
    train=[k for k in range(1,7) if k!=fold]
    net=nn.Sequential(nn.Conv2d(8,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(32,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,1),nn.Tanh()).cuda().to(memory_format=t.channels_last)
    opt=t.optim.AdamW(net.parameters(),lr=.0015)
    trainset=[]
    for i in train:
        f,r,g,y=observation(f'arc-{i:02}')
        # Sample tiles by actual visibility. Exclude contact strip outside the matte.
        im=t.cat([f,r,g,y],1)[0]
        loc=t.nonzero(g[0,0]>.7)
        trainset.append((im,loc))
    def patches():
        tiles=[]
        idx=t.arange(48,device='cuda')
        for im,loc in trainset:
            c=loc[t.randint(len(loc),(4,),device='cuda')]
            yy=(c[:,0]-24).clamp(0,552)[:,None]+idx
            xx=(c[:,1]-24).clamp(0,752)[:,None]+idx
            tiles.append(im[:,yy[:,:,None],xx[:,None,:]].permute(1,0,2,3))
        return t.cat(tiles).contiguous(memory_format=t.channels_last)
    def blur(x):return F.avg_pool2d(x,7,1,3,count_include_pad=False)
    curve=[]
    for step in range(850):
        q=patches()
        f,r,g,y=q.split([8,3,1,3],1)
        pred=r+.23*net(f)
        # A sharp residual can follow teacher texture displaced by 1-2 px.
        # Revision: fit low frequencies, regularise local contrast against input.
        delta=pred-y
        error=(delta.abs() if not revision else blur(delta).abs()+.6*((pred-blur(pred))-(r-blur(r))).abs())
        loss=(g*error).sum()/(3*g.sum().clamp(min=1))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in (0,99,399,849):curve.append([step+1,loss.item()])
        if step==649:opt.param_groups[0]['lr']=.00035
    out.mkdir(parents=True,exist_ok=True)
    weight=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()
    report=dict(fold=fold,seed=seed,train=train,revision=revision,curve=curve,weights_sha256=weight,torch=str(t.__version__),gpu=t.cuda.get_device_name(),results={})
    with t.no_grad():
        for street in ('arc','lane'):
            f,r,g,y=observation(f'{street}-{fold:02}')
            d=.23*net(f)
            scores={}
            for name,k in [('base',0.),('free',1.),('lock',g)]:
                z=(r+k*d).clamp(0,1).mul(255).round()
                if name!='base':Image.fromarray(z[0].permute(1,2,0).byte().cpu().numpy()).save(out/f'{street}-{name}.png')
                diff=(z-(r*255).round()).abs().amax(1,keepdim=True)
                row={'outside':int(((f[:,6:7]==0)&(diff>0)).sum()),'wheel':int(((f[:,7:8]==1)&(diff>0)).sum()),'changed':int((diff>0).sum())}
                if y is not None:
                    row['core_mae']=float((z-255*y).abs().masked_select(g>.9).mean())
                    row['texture']=float((z-blur(z)).abs().masked_select(g>.9).mean())
                if name=='lock':assert row['outside']==row['wheel']==0
                scores[name]=row
            report['results'][street]=scores
    report['seconds']=round(time.monotonic()-st,3)
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(fold,report['seconds'],scores['lock'])
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
