from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
d=Path(__file__).resolve().parent
names=list(json.loads((d/'parts.json').read_text())['roi'])
runs=[json.loads((d/f'fold{k}.json').read_text())for k in range(7)]
assert all(i==r['time']for i,r in enumerate(runs))
keys=['constant','energy','1091','1092','1093','rot1091','rot1092','rot1093']
mae=np.array([[r['results'][key]['abs_stop_error']for r in runs]for key in keys])
groups=np.stack([mae[0],mae[1],mae[2:5].mean(0),mae[5:].mean(0)])
summary=dict(parts=names,errors=groups.mean(1).tolist(),all_parts=groups.mean((1,2)).tolist(),seed_mae=mae[2:5].mean((1,2)).tolist(),better_than_energy=(groups[2]<groups[1]).sum(0).tolist(),better_than_reversed=(groups[2]<groups[3]).sum(0).tolist())
print(summary)
(d/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(12,4.3),width_ratios=[1,1.35],layout='constrained')
for i,(title,data,labels) in enumerate([('Absolute error   /   stops',groups.mean(1).T,['Static','Energy','Neural','Rotated']),('Neural error minus energy baseline', (groups[2]-groups[1]).T, [f'T{k}'for k in range(7)])]):
    ax=axes[i];m=max(abs(data.min()),abs(data.max()))
    ax.imshow(data,cmap='RdBu_r'if i else 'Blues',vmin=-m if i else 0,vmax=m,aspect='auto')
    ax.set_xticks(range(data.shape[1]),labels);ax.set_yticks(range(len(names)),names if not i else ['']*len(names))
    ax.set_title(title,loc='left',pad=13)
    for (y,x),v in np.ndenumerate(data):ax.text(x,y,f'{v:+.2f}'if i else f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>m*.63 else '#1b2637',fontsize=10)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('WILDRELIGHT    /    PARKING     •     One time withheld per fold     •     Lower is better',x=.008,ha='left',fontsize=15)
fig.savefig(d/'validation.png',dpi=135)
nested=np.array([json.loads((d/f'check{i}.json').read_text())['error']for i in range(7)])
assert nested.shape==(7,5)
summary.update(nested_parts=nested.mean(0).tolist(),nested_avg=float(nested.mean()))
(d/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
