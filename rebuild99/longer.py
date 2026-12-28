"""Refit the complete car, including geometry. Invoke in prism78 using gpy."""
from pathlib import Path
import sys,time,tempfile,hashlib,json
import numpy as np
from split import plan,TEST,OLD
root=Path('../unify43').resolve()
sys.path.append(str(root/'code'))
import fuse,train
def execute(fold,dest):
    start=time.monotonic()
    fuse.cv.setNumThreads(1);train.t.set_num_threads(1)
    seed=9916+fold//2;wide=fold%2
    dest.mkdir(exist_ok=True,parents=True)
    scan=root/'car/scan.npz'
    with np.load(scan) as raw:
        pose=raw['pose'].copy()
    pose[:,:3,3]=(pose[:,:3,3]-fuse.ORIGIN)@fuse.AXES.T
    split=plan(pose,fuse.BAD,seed,wide)
    fuse.TEST=list(TEST)
    fuse.BAD=sorted(set(range(len(pose)))-set(split['train']+TEST))
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        src=Path(tmp)/'fusion'
        fuse.fuse(root/'car',root/'masks',src)
        geometry=json.loads((src/'points.json').read_text())
        assert geometry['train']==split['train'] and geometry['test']==TEST
        out=Path(tmp)/'fit'
        train.main(src,out,225000,10800,'sharp',seed)
        stats=json.loads((out/'train.json').read_text())
        with np.load(out/'model.npz') as p,np.load(src/'pts.npz') as s:
            t=train.t
            with t.no_grad():
                x,r,q,a,dc,sh=[train.gpu(p[k]) for k in ['x','r','quat','opacity','dc','sh']]
                for j,i in enumerate(TEST):
                    v=train.gpu(np.linalg.inv(s['pose'][i]));k=train.gpu(s['K'][i])
                    color=(dc+(-v[2,:3,None,None]*sh).sum(0)).sigmoid()
                    y,m=train.raster(x,r,q,a,color,v,k,640,480)
                    train.Image.fromarray((y.clamp(0,1)*255).round().byte().cpu().numpy()).save(dest/f'held-{j+1:02}.png')
                    (dest/f'canonical-{j+1:02}.png').write_bytes((out/f'{j+1:02}.png').read_bytes())
        record=dict(split=split,wide=wide,scan_digest=hashlib.sha256(scan.read_bytes()).hexdigest(),
                    voxels=geometry['voxels'],fit=stats,gpu=train.t.cuda.get_device_name(),
                    seconds=time.monotonic()-start)
        (dest/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(seed,wide,np.mean([r['masked_mae']for r in stats['held_out']]))
if __name__=='__main__':execute(int(sys.argv[1]),Path(sys.argv[2]).resolve())
