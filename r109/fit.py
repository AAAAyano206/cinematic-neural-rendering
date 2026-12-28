"""Learn a smooth nonnegative directional response per part with one instant withheld."""
import json,sys,time,math
from pathlib import Path
import torch as t
from torch import nn
t.set_num_threads(1)
start=time.monotonic()
base=Path(__file__).resolve().parent
args=json.loads((base/'parts.json').read_text())
k=int(sys.argv[1]);assert 0<=k<7
device='cuda'
x=t.tensor(args['x'],device=device)
y=t.tensor(args['y'],device=device).log2()
idx=[i for i in range(7)if i!=k]
a=(t.arange(8,device=device)+.5)*math.pi/8
b=(t.arange(16,device=device)+.5)*math.pi/8
u,v=t.meshgrid(a,b,indexing='ij')
xyz=t.stack([u.sin()*v.cos(),u.cos(),u.sin()*v.sin()],-1).reshape(-1,3)
def predict(m):
    z=(x@m).clamp_min(1.e-9).log2()
    return z+(y[idx]-z[idx]).mean(0)
def rec(z):
    return dict(pred=z[k].detach().tolist(),abs_stop_error=(z[k]-y[k]).abs().detach().tolist())
results={'constant':rec(y[idx].mean(0).expand_as(y)),'energy':rec(predict(t.ones(128,5,device=device)))}
for seed in [1091,1092,1093]:
    t.manual_seed(seed)
    net=nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,5)).to(device)
    opt=t.optim.AdamW(net.parameters(),lr=.015)
    for it in range(600):
        logits=net(xyz)
        logits=logits-logits.mean(0)
        p=predict(logits.exp())
        loss=(p[idx]-y[idx]).square().mean()+.002*logits.square().mean()
        opt.zero_grad();loss.backward();opt.step()
    with t.no_grad():
        w=net(xyz);w=(w-w.mean(0)).exp()
        results[str(seed)]=rec(predict(w))
        # Rotate only the unseen lighting. Keep trained weights and calibration locked.
        turn=x.clone()
        turn[k]=x[k].view(8,16).roll(8,dims=1).flatten()
        shifted=predict(w)[k]+((turn[k]@w)/(x[k]@w)).log2()
        results['rot'+str(seed)]=rec(shifted.expand_as(y))
out=dict(time=k,device=t.cuda.get_device_name(),torch=t.__version__,seconds=time.monotonic()-start,
         truth=y[k].tolist(),results=results)
(base/f'fold{k}.json').write_text(json.dumps(out,indent=2)+'\n')
