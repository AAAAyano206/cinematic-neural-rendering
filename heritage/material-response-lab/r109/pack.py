"""Small numerical transport experiment. Derive quadrature and part statistics from WildRelight."""
from pathlib import Path
import numpy as np,sys,json,runpy
d=Path(__file__).resolve().parent
audit=runpy.run_path(str(d.parent/'capture/audit-light.py'))
root=Path(sys.argv[1])
a=audit['SCENES']['parking']
source=json.loads((d.parent/'capture/lighting.json').read_text())['scenes']['parking']['file_integrity']
for name,info in source.items():assert audit['checksum'](root/name)==info
x=[];y=[]
for i in range(7):
    p=audit['load_luma'](root/f'photo/time{i}_hdr.exr')
    e=audit['load_luma'](root/f'envmap/time{i}_envmap.exr')
    h,w=e.shape
    area=np.sin(np.pi*(np.arange(h)+.5)/h)
    # Sum the actual pixel solid angles in each cell.
    z=e*area[:,None]/(w*area.sum())
    x.append([float(tile.sum())for row in np.array_split(z,8,0)for tile in np.array_split(row,16,1)])
    y.append([float(np.median(p[y0:y1,x0:x1]))for x0,y0,x1,y1 in a['roi'].values()])
assert np.min(y)>0 and np.min(x)>=0
(d/'parts.json').write_text(json.dumps(dict(roi=a['roi'],x=x,y=y),indent=2)+'\n')
