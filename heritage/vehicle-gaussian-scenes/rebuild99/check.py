"""Verify paired observation exclusions and reproduce scores without CUDA."""
import json,statistics,sys
from pathlib import Path

def check(folder):
    groups=[]
    previous={}
    for run,steps in [('g99',3600),('g99b',10800)]:
        for wide in (0,1):
            scores=[];ious=[]
            for j in [wide,wide+2,wide+4]:
                d=json.loads((Path(folder)/run/f'v{j}'/'result.json').read_text())
                s=d['split'];fit=d['fit'];tr=set(s['train']);te=set(s['test'])
                assert s['test']==[46,84,79,31,25,57] and len(tr)==70 and not (tr&te)
                assert not tr.intersection([1,40,34,74,24,14])
                assert fit['steps']==steps and fit['seed']==9916+j//2 and d['wide']==wide
                assert fit['count']==225000 and fit['mode']=='sharp'
                assert set(s['near']).isdisjoint(s['control_drop'])
                if wide:
                    assert min(s['minimum_deg'])>=12 and tr.isdisjoint(s['near'])
                    assert tr-set(previous[run,j-1]['train'])==set(s['control_drop'])
                else:
                    assert max(s['minimum_deg'])<12 and tr.issuperset(s['near'])
                assert previous.setdefault(('pair',j),s)==s
                previous[run,j]=s
                row=fit['held_out']
                assert [p['index']for p in row]==s['test']
                scores.append([q['masked_mae']for q in row])
                ious.append(statistics.mean(q['mask_iou'] for q in row))
            groups.append(dict(steps=steps,wide=wide,mae=statistics.mean(map(statistics.mean,scores)),iou=statistics.mean(ious),
                               seeds=list(map(statistics.mean,scores)),cameras=list(map(statistics.mean,zip(*scores)))))
    return groups
if __name__=='__main__':print(json.dumps(check(sys.argv[1]),indent=2))
