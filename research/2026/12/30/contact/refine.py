"""Register measured scan to contact proxy and localise roof displacement."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
s=s.replace('    weights=np.exp(-np.minimum(60.,dist))','''    doorpoint=json.loads((Path(sys.argv[2]).parent/'point.json').read_text())['point']
    px,_,pz=doorpoint
    radius=((f-px)/.71)**2+((h-.56-pz)/.42)**2
    weight=(labels==3)*(l>.57)*np.maximum(0,1-radius)**2
    assert weight.max()>.25
    d=X(weight[:,None]*np.array([-.99066,0,.13637]))
    # Interpolate on the 4x4 support grid. The old soft approximation
    # attenuates a local fold even at its own node.
    from scipy.spatial import Delaunay
    mesh=Delaunay(nodes[:,:2])
    sample=np.stack((f,l),1)
    simplex=mesh.find_simplex(sample)
    weights=1/(1.e-5+dist)**2
    sel=simplex>=0
    m=mesh.transform[simplex[sel]]
    uv=np.einsum('ijk,ik->ij',m[:,:2],sample[sel]-m[:,2])
    weights[sel]=0
    weights[np.flatnonzero(sel)[:,None],mesh.simplices[simplex[sel]]]=np.c_[uv,1-uv.sum(1)]
    ''')
s=s.replace("    np.save(dest/'surface.npy'", """    (dest/'support.json').write_text(json.dumps(dict(door=doorpoint,peak_weight=float(weight.max()),affected=int((weight>0).sum()),peak_x=float(f[weight.argmax()]),peak_h=float(h[weight.argmax()]),roof_inside=int((sel & topmask.cpu().numpy()).sum()))))
    np.save(dest/'surface.npy'""")
Path(sys.argv[2]).write_text(s)
