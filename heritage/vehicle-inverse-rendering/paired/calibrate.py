"""Freeze the shared fit, learn a small street-response offset only on fitted samples."""
import sys, json, time
from pathlib import Path
import torch
import numpy as np
from radiance import Surface, train

def design(rgb, d, lamp, angular):
    # common and street-specific offset and gain; optional bounded first-order view correction
    one=torch.ones_like(rgb[:,:1])
    brightness=((rgb.mean(1,keepdim=True)-45)/50).clamp(-1.,2.)
    basis=[one,brightness]
    if angular:
        basis.extend([d,brightness*d])
    x=torch.cat(basis,dim=1)
    return torch.cat((x,lamp*x),dim=1)

def fit_head(x,y,weight):
    x=x.double()
    w=weight.double().reshape(-1,1)
    penalty=torch.eye(x.shape[1],device=x.device,dtype=x.dtype)*(.025*w.sum())
    return torch.linalg.solve(x.T@(x*w)+penalty,x.T@(w*y.double())).float()

def evaluate(model, rows, ids, out, start):
    with torch.no_grad():
        pred=[(model(r[0],0)*50+45).clamp(0,255) for r in rows]
        for angular in (0,1):
            folder=out/('direction' if angular else 'ambient')
            folder.mkdir(parents=True,exist_ok=True)
            features=[design(pred[i],r[0][:,48:51],1 if i<6 else -1,angular) for i,r in enumerate(rows)]
            residual=[(rows[i][2]*50+45-pred[i]).clamp(-15,15) for i in ids]
            coef=fit_head(torch.cat([features[i] for i in ids]),torch.cat(residual),torch.cat([rows[i][1] for i in ids]))
            report=[]
            for i,r in enumerate(rows):
                rgb=(pred[i]+(features[i]@coef).clamp(-8,8)).clamp(0,255)
                err=(rgb-(r[2]*50+45)).abs().mean(1)
                report.append(dict(view=r[4],train=i in ids,mae=err.mean().item(),p90=torch.quantile(err,.9).item()))
                if i not in ids or len(ids)==12:
                    np.save(folder/(r[4]+'.npy'),rgb.cpu().numpy().astype('f2'))
            (folder/'metrics.json').write_text(json.dumps(dict(views=report,coef=coef.cpu().tolist(),seconds=time.perf_counter()-start),indent=2)+'\n')

if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),0,callback=evaluate)
