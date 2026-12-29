"""Prepare local training data, not distributed as raw sensor material."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
r=Path(sys.argv[1])
data=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
seed=r/'2026-12-28-paired98'
rois=json.loads((r/'2026-12-28-relight95/audit/rois.json').read_text())
meta={}
for street in rois:
    for i,region in enumerate(rois[street],1):
        key=f'{street}-{i:02}'
        src=seed/'road/final'/street/f'{i:02}.png'
        teacher=seed/'photo/arc'/f'{i:02}.png'
        mask=data/(key+'.npz')
        obs=np.load(mask)
        img=np.asarray(Image.open(src).convert('RGB'))
        target=np.asarray(Image.open(teacher).convert('RGB').resize((800,600),Image.Resampling.BOX)) if street=='arc' else np.empty(0)
        dst=out/(key+'.npz')
        np.savez_compressed(dst,rgb=img,alpha=(obs['matte'].clip(0,1)*255).round().astype('uint8'),target=target,rings=np.array(region['rings']))
        meta[key]={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in [('rgb',src),('calibration',mask),('pack',dst)]+([('target',teacher)] if street=='arc' else [])}
(out/'inputs.json').write_text(json.dumps(meta,indent=2)+'\n')
