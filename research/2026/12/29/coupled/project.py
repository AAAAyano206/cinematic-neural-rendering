"""Register solver states on native target tokens. Use only force windows ending before the token."""
import json,hashlib
from pathlib import Path
import numpy as np
from camera import project
r=Path(__file__).resolve().parents[1]
def rot(a,b,c):
 cy,cp,cr=np.cos([a,b,c]);sy,sp,sr=np.sin([a,b,c])
 return np.array([[cy*cp,-cy*sp*sr-sy*cr,-cy*sp*cr+sy*sr],
                  [sy*cp,-sy*sp*sr+cy*cr,-sy*sp*cr-cy*sr],[sp,cp*sr,cp*cr]])
def build(tag='scan'):
 q=np.load(r/tag/'motion.npz',allow_pickle=False);z=q['teacher']
 nodes=np.array(json.loads((r/'scan.json').read_text())['nodes'])[:,:3];nodes[:,2]-=.56
 track=np.load(r/'inputs/camera.npz')['path']
 groups=json.loads((r/'ablation/offline.json').read_text())['nominal_token_frames_half_open']
 roof=q['roof'][:,0];loads=q['loads'];mount=q['mounts']
 start=[int(np.argmax(loads[:,j]>0)) for j in [0,1]]
 events=[];assert start==[182,314 if tag=='scan' else 316]
 for k,(a,b) in enumerate(groups):
  if k>=27 or 5*a<=start[0]:continue
  i=5*a
  _,V,K=project(i,track);R=rot(*z[i,3:6]);pos=z[i,:3]+[0,0,.56]
  def uv(loc):
   pt=(pos+R@loc)@V[:3,:3].T+V[:3,3]
   screen=K@pt
   return screen[:2]/screen[2]*np.array([42/1536,24/864])-.5
  if start[0]<i<=start[0]+38:
   c=np.array([1.47,-.775,-.25]);x=uv(c);u=uv(c+mount[i,1])
   if np.linalg.norm(u-x)>.01:events.append(dict(kind='wheel',token=k,frame=i,window=[a,b],xy=u.tolist(),vector=(u-x).tolist(),weight=1.))
  if i>start[1]:
   # At i use displacements after the previous solver interval. Local depth and
   # visibility are projections, not a segmentation of the eventual neural clip.
   imp=roof[max(0,i-20):i,:,1].sum(0)
   for j,(l,mm) in enumerate(zip(nodes,q['surface'][i,0])):
    if mm<.006:continue
    x=uv(l);u=uv(l-[0.,0.,mm])
    events.append(dict(kind='roof',token=k,frame=i,window=[a,b],node=j,xy=u.tolist(),vector=(u-x).tolist(),
        weight=float(.32+.68*imp[j]/max(imp.max(),1e-8)),impulse=float(imp[j]),set_m=float(q['cap'][i,0,j])))
 assert {v['kind'] for v in events}=={'wheel','roof'}
 for lag,name in ([(0,'fuse'),(1,'shift')] if tag=='scan' else [(0,'bridge')]):
  cfg=dict(name=name,mode='load',algorithm='field',delay=lag,steps=list(range(3,12)),bound=.16,strength=.55,
           trajectory=hashlib.sha256((r/tag/'motion.npz').read_bytes()).hexdigest(),events=events)
  if tag=='margin':cfg.update(steps=[13],strength=1.,bound=.40)
  (r/f'inputs/{name}.json').write_text(json.dumps(cfg,indent=1)+'\n')
 (r/'inputs/null.json').write_text(json.dumps(dict(name='null',mode='empty',algorithm='field',events=[]))+'\n')
 print(start,len(events),[(q['kind'],q['token'],np.round(q['xy'],1).tolist(),np.round(q['vector'],3).tolist()) for q in events[:4]])
if __name__=='__main__':build();build('margin')
