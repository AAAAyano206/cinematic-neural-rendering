"""Low-rank view residuals. The rendering path reads only learned state and camera."""
import torch as t
from torch import nn
import numpy as np
from parts import classify_parts
class Look(nn.Module):
    def __init__(self,b,mode):
        super().__init__()
        self.mode=mode
        if mode==4:
            from fitted import classify_parts as improved
            ids=improved(b["samples"][:,:3])
        else:ids=classify_parts(b['samples'][:,:3]) if mode!=1 else np.zeros(len(b['samples']),np.int8)
        self.register_buffer('ids',t.as_tensor(ids,dtype=t.long))
        self.register_buffer('base',t.tensor([-.10,.24,.19]))
        self.register_buffer('one',t.eye(4))
        self.net=nn.Sequential(nn.Linear(19,48),nn.SiLU(),nn.Linear(48,24),nn.Tanh())
        self.latent=nn.Parameter(t.randn(len(ids),8)*.003)
        print('labels',np.bincount(ids),flush=True)
    def rates(self):return [dict(params=self.net.parameters(),lr=.003),dict(params=[self.latent],lr=.006)]
    def forward(self,s,v):
        pos=-(v[:3,:3].T@v[:3,3])
        u=nn.functional.normalize(pos-self.base,dim=0)
        x=t.cat((u,t.sin(u*3.),t.cos(u*3.),t.sin(u*7.),t.cos(u*7.)))
        z=self.net(t.cat([x.expand(4,-1),self.one],1)).view(4,8,3)
        gain=t.tensor([.26,.15,.45,.30],device=v.device) if self.mode==3 else .32
        if self.mode==3:z=z*gain[:,None,None]
        else:z=z*gain
        return s['rgb']+t.bmm(self.latent[:,None,:],z[self.ids]).squeeze(1)
    def reg(self):return .003*self.latent.square().mean()
