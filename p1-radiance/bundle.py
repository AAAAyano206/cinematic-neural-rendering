"""Training-only bundle adjustment, alignment to the metric camera track."""
from pathlib import Path
import numpy as np,pycolmap as p, json
b=np.load('base.npz');tr=np.where(b['group']==0)[0]
path=Path('ba');path.mkdir(exist_ok=True)
db=path/'sift.db'; im=Path('cap');names={f"frame_{b['ids'][i]}.jpg":i for i in tr}
if not db.exists():
    e=p.FeatureExtractionOptions();e.max_image_size=1440;e.sift.max_num_features=3800;e.num_threads=8
    p.extract_features(db,im,list(names),p.CameraMode.PER_IMAGE,p.ImageReaderOptions(camera_model='PINHOLE'),e,p.Device.cpu)
r=p.Reconstruction()
with p.Database.open(db) as conn:
    for f in conn.read_all_images():
        i=names[f.name];k=b['ks'][i]
        c=conn.read_camera(f.camera_id); c.params=np.array([k[0,0],k[1,1],k[0,2]+.5,k[1,2]+.5])
        conn.update_camera(c);r.add_camera_with_trivial_rig(c)
        r.add_image_with_trivial_frame(f,p.Rigid3d(np.linalg.inv(b['poses'][i])[:3]))
pairs=path/'pairs.txt'; a=b['poses']; keys=list(names);rows=set()
for j,i in enumerate(tr):
    dist=np.linalg.norm(a[tr,:3,3]-a[i,:3,3],axis=1)+2*np.linalg.norm(a[tr,:3,2]-a[i,:3,2],axis=1)
    for k in [*range(j+1,min(j+5,len(tr))),*dist.argsort()[1:10]]:
        if j!=k:rows.add(tuple(sorted((keys[j],keys[k]))))
pairs.write_text(''.join(f'{x} {y}\n' for x,y in sorted(rows)))
if not (path/'matched').exists():
    p.match_image_pairs(db,p.FeatureMatchingOptions(num_threads=10),p.ImportedPairingOptions(match_list_path=pairs),device=p.Device.cpu)
    (path/'matched').touch()
out=path/'sparse';out.mkdir(exist_ok=True)
opts=p.IncrementalPipelineOptions();opts.num_threads=8
q=p.triangulate_points(r,db,im,out,options=opts)
print(q.summary(),flush=True)
opt=p.BundleAdjustmentOptions();opt.refine_focal_length=False;opt.refine_extra_params=False
opt.ceres.loss_function_type=p.LossFunctionType.CAUCHY;opt.ceres.loss_function_scale=2
opt.ceres.solver_options.num_threads=8
p.bundle_adjustment(q,opt)
sim=p.align_reconstructions_via_proj_centers(q,r,.3);assert sim
q.transform(sim)
corr=a.copy()
for f in q.images.values():
    if f.has_pose:corr[names[f.name],:3]=f.cam_from_world().inverse().matrix()
diff=np.linalg.norm(corr[:,:3,3]-a[:,:3,3],axis=-1)
print('drift',np.percentile(diff[tr],[25,50,90,99,100]))
np.save('corrected.npy',corr)
stats=dict(pairs=len(rows),points=q.num_points3D(),observations=q.compute_num_observations(),median_shift=float(np.median(diff[tr])),max_shift=float(diff.max()))
(path/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
