"""Verify final images, support, registered rims, shadow and intake detail. Never writes image pixels."""
from pathlib import Path
import cv2, numpy as np, hashlib,json
d=Path(__file__).resolve().parent
q=d.parent/'wheels'
rows=[]
run=json.loads((d/'run.json').read_text())
for row in run['views']:
    i=row['i'];name=f'{i:02}.png'
    def checked(file,key):
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row[key]
        v=cv2.imread(str(file))
        assert v.shape==(1024,1536,3)
        return v
    before=checked((d.parent/'finish' if i==6 else q/'final')/name,'src')
    final=checked(d/'final'/name,'output')
    wheel=cv2.imread(str(q/'masks'/name),0)>0
    dif=np.any(final!=before,2)
    assert dif.sum()==row['changed']
    assert not (dif&wheel).any()
    assert not dif[:600].any()
    if i in (1,5):assert not dif.any()
    if i==6:
        part=np.any(before!=cv2.imread(str(q/'final'/name)),2)
        assert part.sum()==3022 and not (part&dif).any()
    rows.append(dict(view=i,pixels=int(dif.sum()),wheel=int(wheel.sum()),overlap=int((dif&wheel).sum())))
print(rows)
(d/'verified.json').write_text(json.dumps(rows,indent=2)+'\n')
