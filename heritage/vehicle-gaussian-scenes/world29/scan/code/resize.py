import cv2 as cv,sys,hashlib,json,shutil
from pathlib import Path
src=Path(sys.argv[1])
files=sorted(src.glob('frame_*.jpg'));assert len(files)==214
Path('cap').mkdir(exist_ok=True)
checks={}
for f in files:
    k=f.stem[6:]
    x=cv.imread(str(f),129);assert x.shape[:2]==(1440,1920)
    cv.imwrite('cap/'+f.name,cv.resize(x,(960,720),interpolation=cv.INTER_AREA),[1,97])
    checks[k]=[hashlib.sha256(f.read_bytes()).hexdigest()]
    for p in [f.with_suffix('.json'),src/('depth_'+k+'.png'),src/('conf_'+k+'.png')]:
        shutil.copy2(p,Path('cap')/p.name)
        checks[k].append(hashlib.sha256(p.read_bytes()).hexdigest())
Path('capture.json').write_text(json.dumps(checks,indent=1))
