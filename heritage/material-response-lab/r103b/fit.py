"""Measure angular dependence on held-out azimuth wedges in CarPaint tables."""
from pathlib import Path
import time,hashlib,gzip,sys,json
import numpy as np
import cv2 as cv
start=time.monotonic()
dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True,parents=True)
rows=[]
panel=np.full((530,1140,3),(29,25,21),np.uint8)
def label(x,y,str_,scale=.52):
    cv.putText(panel,str_,(x,y),cv.FONT_HERSHEY_SIMPLEX,scale,(233,226,211),1,cv.LINE_AA)
label(28,40,'R103b   /   MEASURED PAINT RESPONSE     +     HELD AZIMUTH SECTORS',.78)
label(28,72,'Error in log radiance (stops)   |   constant   /   half-angle   /   half + difference angle')
for j,tag in enumerate(('ford_f8','BMW339','OPEL_titan')):
    p=Path(sys.argv[1])/(tag+'.gz')
    x=np.frombuffer(gzip.open(p).read()[84:],'<f').reshape(180,90,90,3)
    valid=(x>0).all(-1)&np.isfinite(x).all(-1)
    phi,h,d=np.nonzero(valid)
    y=np.log2(x[valid].astype(np.float64))
    train=(phi//15)%3!=1
    # Identical observed bins and held pixels across all baselines.
    estimates=[]
    for count,binid in ((1,h*0),(90,h),(8100,h*90+d)):
        support=np.bincount(binid[train],minlength=count)
        sums=np.stack([np.bincount(binid[train],weights=c,minlength=count) for c in y[train].T],1)
        estimates.append((sums/support.clip(1)[:,None])[binid])
    test=(~train)&(support[binid]>=8)
    e=[float(np.abs(y[test]-z[test]).mean())for z in estimates]
    rows.append(dict(sample=tag,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,valid=int(valid.sum()),train=int(train.sum()),test=int(test.sum()),excluded_test=int((~train&~test).sum()),mae_stops=e))
    top=119+j*133
    label(28,top+13,tag,.67);label(28,top+43,f'{test.sum():,} tests')
    for k,(a,c) in enumerate(zip(e,[(108,119,156),(175,151,79),(142,202,93)])):
        pos=top+29*k;end=230+round(a*204)
        cv.rectangle(panel,(230,pos),(end,pos+17),c,-1)
        label(end+10,pos+14,f'{a:.3f}')
label(28,509,'Three different physical samples. No absolute colour calibration or match to the street car.',.5)
cv.imwrite(str(dst/'response.png'),panel)
meta=dict(rows=rows,numpy=np.__version__,elapsed_s=round(time.monotonic()-start,3))
(dst/'results.json').write_text(json.dumps(meta,indent=2)+'\n')
print([(z['sample'],z['test'],z['mae_stops']) for z in rows])
