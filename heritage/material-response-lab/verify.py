from pathlib import Path
import numpy as np, json, hashlib
base=Path(__file__).parent
meta=json.loads((base/'centered.json').read_text())
assert hashlib.sha256((base/'observations.json').read_bytes()).hexdigest()==meta['reference']
knots=np.load(base/'centered-knots.npy',allow_pickle=False)[:,0,:]
q=np.linspace(0,64,510)
gradient=.38*np.tanh(np.stack([np.interp(q,np.arange(65),row) for row in knots]))
y=np.cumsum(np.pad(gradient,((0,0),(1,0))),axis=1)
cap=np.array(meta['bounds_luma'])[:,None]
lut=cap*np.tanh((y-y[:,255:256])/cap)
frozen=np.load(base/'centered.npy',allow_pickle=False)
print('Max deviation',abs(lut-frozen).max())
np.testing.assert_allclose(lut,frozen,atol=.00003)
assert (lut[:,255]==0).all() and (1+np.diff(lut,axis=1)).min()>.619
stats=json.loads((base/'final-audit.json').read_text())
a,b=stats['neutral'],stats['tyre']
for v in [a,b]:
    z=np.mean([p['independent_centered_error'] for p in v['parts']])
    assert abs(z-v['independent_centered_mean']) < 1e-5
    print('mean and worst edge',z,v['edge_p90_max'])
assert a['independent_centered_mean']>b['independent_centered_mean'] and a['edge_p90_max']<b['edge_p90_max']
