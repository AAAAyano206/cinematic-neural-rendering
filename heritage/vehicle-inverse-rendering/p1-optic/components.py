"""Compare exact pixel crops between three independent Cycles renders, no crossfade."""
import json,cv2 as cv,numpy as np,sys
from pathlib import Path
cv.setNumThreads(1)
w=Path(sys.argv[1]);d=Path(__file__).resolve().parents[1]/'bench'
rows=json.loads((d/'witness-i.json').read_text())
out=[];strip=[]
for i in sorted(set(v['frame'] for v in rows if v['origin']=='glass')):
    ims=[cv.imread(str(w/k/('%04d.jpg'%i))) for k in ['sedan-i','transmit2','reflect2']]
    assert all(x.shape==(1080,1920,3) for x in ims)
    for v in rows:
        if v['frame']!=i or v['origin']!='glass':continue
        x,y=round(v['u']),round(v['v'])
        if (i,v['track']) in [(284,165),(288,68),(336,28),(344,15)]:
            strip.append(np.hstack([im[y-86:y+86,x-164:x+164] for im in ims]))
        def feature(im):
            z=cv.cvtColor(im[y-9:y+10,x-9:x+10],cv.COLOR_BGR2GRAY).astype(float)
            return (z-z.mean()).flatten()
        a,b,c=map(feature,ims)
        def corr(z):return float(a@z/(1e-9+np.linalg.norm(a)*np.linalg.norm(z)))
        out.append(dict(frame=i,track=v['track'],refraction_correlation=corr(b),reflection_correlation=corr(c),std=float(a.std())))
(d/'components.json').write_text(json.dumps(out,indent=1)+'\n')
cv.imwrite(str(d/'components.jpg'),np.vstack(strip),[1,96])
for k in sorted(set(i['track'] for i in out)):
 print(k,np.round(np.median([[i['std'],i['refraction_correlation'],i['reflection_correlation']] for i in out if i['track']==k],0),3))
