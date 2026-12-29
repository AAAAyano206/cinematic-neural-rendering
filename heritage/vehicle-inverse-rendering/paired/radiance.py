"""Two-street view-conditioned neural color on observed surface rays, not a BRDF estimate."""
from pathlib import Path
import time,json,sys,hashlib
import numpy as np
import torch
from torch import nn

class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(48,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.base=nn.Linear(64,3)
        self.response=nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,3))
    def forward(self,features,conditional):
        v=self.shared(features[:,:48])
        return self.base(v)+conditional*self.response(torch.cat((v,features[:,48:]),dim=-1))

def encode(x,d,street):
    f=torch.arange(8,device=x.device)
    phase=x[:,:,None]*(np.pi*2.**f)
    h=torch.cat((torch.sin(phase),torch.cos(phase)),2).flatten(1)
    dd=torch.cat((d,d.square(),d[:,0:1]*d[:,1:2],d[:,2:3]*d[:,0:1]),1)
    return torch.cat((h,dd,street[:,None]*dd),dim=1)

def train(root,out,omit,conditional,steps=1800,device='cuda',callback=None):
    start=time.perf_counter()
    seed=96017
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    rows=[]
    for road,sign in [('arc',1),('lane',-1)]:
        for v in range(1,7):
            p=root/f'{road}-{v:02}.npz'
            with np.load(p,allow_pickle=False) as z:
                inputs=[torch.from_numpy(z[k].astype('f')).to(device) for k in ['xyz','direction','weight','rgb']]
            x,d,w,goal=inputs
            f=encode(x,d,x.new_full((len(x),),sign))
            rows.append((f,w.clamp(.1,2)/2,(goal-45)/50,v,p.stem,hashlib.sha256(p.read_bytes()).hexdigest()))
    ids=[i for i,row in enumerate(rows) if row[3]!=omit]
    feats,weights,y=[torch.cat([rows[i][k] for i in ids])for k in range(3)]
    model=Surface().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    trace=[]
    for n in range(steps):
        if n in (int(steps*.72),int(steps*.93)):
            for g in opt.param_groups:g['lr']*=.3
        index=torch.randint(len(feats),(8192,),device=device)
        delta=model(feats[index],conditional)-y[index]
        loss=(weights[index,None]*torch.sqrt(delta.square()+.0025)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if n%300==0 or n==steps-1:trace.append([n,float(loss.detach())])
    out.mkdir(parents=True,exist_ok=True)
    stats=[]
    with torch.no_grad():
        for f,w,target,v,name,digest in rows:
            pred=(model(f,conditional)*50+45).clamp(0,255)
            error=(pred-(target*50+45)).abs().mean(1)
            stats.append(dict(view=name,train=v!=omit,mae=error.mean().item(),p90=torch.quantile(error,.9).item(),sha256=digest))
            if not omit or v==omit:
                np.save(out/(name+'.npy'),pred.cpu().numpy().astype('f2'))
    result=dict(views=stats,omit=omit,conditional=conditional,seed=seed,steps=steps,batch=8192,training_samples=len(y),trace=trace,
                gpu=torch.cuda.get_device_name() if device=='cuda' else device,torch=str(torch.__version__),seconds=time.perf_counter()-start)
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    if callback is not None:callback(model,rows,ids,out,start)
    print(omit,conditional,result['seconds'],len(y),flush=True)
if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
