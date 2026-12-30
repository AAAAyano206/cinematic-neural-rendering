"""Separately veto loss of motion, stale geometry, sampling and appearance."""
import json,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
ref=d.parent/'2026-12-29-coupled/cushion'
def load(p):return json.loads(p.read_text())
import cv2 as cv
cv.setNumThreads(1)
def compare(left,right):
    streams=[cv.VideoCapture(str(d/s/'source.mp4')) for s in (left,right)]
    mae=[]
    for i in range(96):
        x,y=[c.read()[1] for c in streams]
        assert x is not None and y is not None and x.shape==y.shape
        mae.append(round(float(cv.absdiff(x,y).mean()),5))
    for c in streams:c.release()
    return {'pair':[left,right],'pre_contact_0_19':float(np.mean(mae[:20])),
            'trip_35_45':float(np.mean(mae[35:46])),'roof_69_85':float(np.mean(mae[69:86])),
            'peak_frame':int(np.argmax(mae)),'absolute_difference_8bit':mae}
report={}
from score import score,TOP
for i in [1,2,4,8]:
    s=score(d/f'solver/shear1000{i}/motion.npz',TOP,None)
    report[str(i)]={k:s[k] for k in ('hz','motion_sha256','decision','failed','diagnostic_flags','events')}
for k,tag in [('frame30','frame1'),('fail30','joint1'),('intact30','intact10001'),('union30','shear10001'),('eye30','shear10001'),('safe30','shear10001')]:
    assert load(d/k/'render.json')['trajectory']==__import__('hashlib').sha256((d/'solver'/tag/'motion.npz').read_bytes()).hexdigest()
    p=d/k
    if not p.exists():continue
    sol=d/'solver'/tag if tag else ref
    data=load(sol/'solve.json')
    trajectory=np.load(sol/'motion.npz')
    damage=trajectory['teacher'][:,20]*1000
    inc=np.where(np.diff(damage)>0)[0]
    end=int(inc[-1]+1)
    assert (trajectory['loads'][inc,3]>0).all() and np.ptp(damage[end:])==0
    x=np.load(p/'surface.npy')*1000
    assert x.shape==(480,2,8) and np.isfinite(x).all()
    gaps=x[:,:,6]
    f,c=np.unravel_index(gaps.argmin(),gaps.shape)
    reason=[]
    if data['events']!=[109,182,339]:reason.append('event_time')
    if data['inverted_m']<22.:reason.append('slide_regression')
    if gaps.min() < -.001:reason.append('roof_centers')
    if x[:,:,2:6].max()>.001:reason.append('rubber_centers')
    if not tag or min(a['min_mm'] for a in data['metrics']['geometry'].values())<-.001:reason.append('independent_contact')
    report[k]=dict(peak_mm=x.max((0,1))[:6].tolist(),roof_min_mm=float(gaps.min()),roof_frame=int(f),
      roof_car='AB'[c],roof_negative_frames=int((gaps.min(1)<-.001).sum()),events=data['events'],slide_m=data['inverted_m'],
      final_dent_mm=float(damage[-1]),frozen_from=end,blocked=reason)
if (d/'memory/job.json').exists():
    u,v=[load(d/n/'job.json')['steps'] for n in ('legacy','memory')]
    assert u[0]['noise']==v[0]['noise'] and u[1]['v0']==v[1]['v0']
    for name,steps in zip(('legacy','memory'),[u,v]):
        active=[i for i in steps[1:-1] if i['changed']]
        assert [i['step'] for i in active]==list(range(6,13)) and all(i['other_changed']==0 for i in active)
        report[name]=[i['changed'] for i in active]
    report['rgb']=compare('legacy','memory')
(d/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
