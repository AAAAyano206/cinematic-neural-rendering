from pathlib import Path
import csv
import numpy as np
from memory import basis, fit, predict

base = Path(__file__).parent
with np.load(base / "appearance.npz", allow_pickle=False) as pack:
    assert np.bincount(pack['part_kind']).tolist() == [420,420]
    assert pack['weights'].shape == (840,4,3)
    assert np.isfinite(pack['weights']).all()
    fallback = int((np.rint(pack['confidence'] * 54) < 5).sum())
    print("G40 low-observation primitives",fallback)
    assert fallback == 0
with (base / "holdout.csv").open() as f:
    view, constant = list(csv.DictReader(f))
assert view["visible_samples"] == constant["visible_samples"] == "23750"
print("Archived MAE change vs intercept only %.2f%%" % (100*(float(view['mae_bgr'])/float(constant['mae_bgr'])-1)))
t = np.arange(480)
train = t % 5 != 4
features = np.stack([basis(np.array([[i,100],[2*i,160],[500,200]]),np.array([8,7,6])) for i in t])
colors = np.repeat((110+features[:,:,1:2]*125),3,axis=2)
colors[3:,1] = np.nan
colors[:,2] = np.nan
w,c = fit(colors,features,train)
poison = colors.copy()
poison[~train] = 255
w2,c2 = fit(poison,features,train)
np.testing.assert_array_equal(w,w2)
np.testing.assert_array_equal(c,c2)
assert np.all(w[2,0] == 58)
out = predict(w,features)
assert np.abs(out[~train,0]-colors[~train,0]).mean() < 2
print("Synthetic test passed for ordinary, rare and missing observations")
