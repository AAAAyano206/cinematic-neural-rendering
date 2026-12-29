"""Three paired folds. Choose by position, before any reference image is read."""
import numpy as np

TEST=[46,84,79,31,25,57]
OLD=[1,40,34,74,24,14]
def plan(pose,bad,seed,wide):
    eye=pose[:,:3,3]-[0,.75,0]
    eye/=np.linalg.norm(eye,axis=1,keepdims=True)
    deg=np.degrees(np.arccos(np.clip(eye@eye[TEST].T,-1,1)))
    pool=sorted(set(range(len(eye)))-set(TEST+OLD+list(bad)))
    near=[i for i in pool if min(deg[i])<12.]
    far=sorted(set(pool)-set(near))
    rnd=np.random.default_rng(seed)
    controls=sorted(map(int,rnd.choice(far,len(near),replace=False)))
    # Match size. Exclude all near views in the wide condition.
    train=far if wide else sorted(set(pool)-set(controls))
    assert len(train)==len(far) and not set(train).intersection(OLD+TEST)
    if wide: assert deg[train].min()>=12.
    return dict(test=TEST,train=train,near=near,control_drop=controls,
                minimum_deg=deg[train].min(0).tolist(),count=len(train))
