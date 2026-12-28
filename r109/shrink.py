"""Nested leave-one-time-out. Cross-validate a shrinkage toward uniform illumination."""
from pathlib import Path
import json,time,sys,torch as t
t.set_num_threads(1)
d=Path(__file__).resolve().parent
k=int(sys.argv[1]);begin=time.monotonic()
args=json.loads((d/'parts.json').read_text())
device='cuda'
x=t.tensor(args['x'],device=device,dtype=t.float64)
y=t.tensor(args['y'],device=device,dtype=t.float64).log2()
# First angular moment and a zero-residual baseline, no held-out target in tuning.
a,b=t.meshgrid((t.arange(8,device=device)+.5)*t.pi/8,(t.arange(16,device=device)+.5)*t.pi/8,indexing='ij')
xyz=t.stack([a.sin()*b.cos(),a.cos(),a.sin()*b.sin()],-1).reshape(-1,3).double()
E=x.sum(1,True).log2()
F=(x@xyz)/x.sum(1,True)
tr=[i for i in range(7) if i!=k]
penalties=[1.e-3,.01,.1,1.,10.,1.e8]
def estimate(tr,test):
    mu=F[tr].mean(0);z=F[tr]-mu
    r=(y-E)[tr];b=r.mean(0)
    lhs=z.T@z+t.eye(3,device=device,dtype=x.dtype)[None]*t.tensor(penalties,device=device)[:,None,None]
    beta=t.linalg.solve(lhs,(z.T@(r-b)).expand(len(lhs),-1,-1))
    return E[test]+b+(F[test]-mu)@beta
loss=t.stack([(estimate([j for j in tr if j!=i],i)-y[i]).abs()for i in tr]).mean(0)
best=loss.argmin(0);pred=estimate(tr,k)[best,t.arange(5,device=device)]
(d/f'check{k}.json').write_text(json.dumps(dict(time=k,penalty=[penalties[i]for i in best.tolist()],error=(pred-y[k]).abs().tolist(),seconds=time.monotonic()-begin),indent=2)+'\n')
