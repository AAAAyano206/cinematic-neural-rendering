"""Generate BA46 renderer using the trajectory's wheel envelope and roof field."""
from pathlib import Path
import sys
p=Path(__file__).resolve().parent
s=(p.parent/'2026-12-29-coupled/code/render.py').read_text()
s=s[:s.index('    def tire_surface')]+'''    from unified30 import contacts, elastic, geometry
    from cinematic_vehicle_dynamics.footprint import NORMAL, BOUNDS
    records=[]
    assert np.array_equal(profile,geometry()[0])
    wallid=t.arange(4,device=D).repeat_interleave(local_inner.shape[1])
    treadid=t.arange(4,device=D).repeat_interleave(len(profile))
    group=t.cat([wid,wallid,treadid])
    topmask=t.as_tensor((cabin>.88)&(h>1.19),device=D)
    def measure(p):
        return t.stack([(-p[:,2]).max().clamp_min(0),(-(p@X(NORMAL.T)-X(BOUNDS)).amax(1)).max().clamp_min(0)])
''' + s[s.index('    block=X(barrier())'):]
s=s[:s.index('            pos[:len(pts)][select]')]+'''            plane=contacts(mounted,M,center)
            wall=(local_inner+mount[:,None])@M.T+center
            raw=t.cat([pos[:len(pts)][select],X(wall.reshape(-1,3)),X(plane[0].reshape(-1,3))])
            skin=elastic(t,X,raw,group,M,plane)
            pos[:len(pts)][select]=skin[:len(wid)]
            pos=t.cat([pos,skin[len(wid):]])
            visible=t.cat([pos[:len(pts)][select],pos[-len(wallid)-len(treadid):]])
            rooflow=pos[:len(pts)][topmask,2].min()
            records.append(t.cat([measure(raw),measure(visible),measure(visible[-len(treadid):]),rooflow[None],t.linalg.vector_norm(visible-raw,dim=1).max()[None]]))
''' +s[s.index('            q=t.cat([q,quat(M)'):]
s=s.replace("    cv.imwrite(str(dest/'eight.jpg')", """    np.save(dest/'surface.npy',t.stack(records).cpu().numpy().reshape(-1,2,8))
    cv.imwrite(str(dest/'eight.jpg')""")
assert s.count('visible=t.cat')==1
Path(sys.argv[1]).write_text(s)
