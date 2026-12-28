"""Recompute paired scores from public metrics. Run without models or images."""
from pathlib import Path
import json,statistics,sys

def pair(root,round_id):
    root=Path(root)
    groups=['shared','free'] if round_id==96 else ['repeat','ambient','direction']
    records={}
    for g in groups:
        data={}
        for i in range(7):
            report=json.loads((root/f'{g}-{i}.json').read_text())
            if i==0:continue
            for r in report['views']:
                if r['train']:continue
                key=r['view']
                assert int(key.split('-')[1])==i and key not in data
                data[key]=r['mae']
        assert set(data)=={f'{road}-{i:02}' for road in ('arc','lane') for i in range(1,7)}
        records[g]=data
    base=records[groups[0]]
    return {g:dict(mean=statistics.mean(s.values()),better=sum(s[k]<base[k] for k in s),views=s) for g,s in records.items()}

if __name__=='__main__':
    print(json.dumps(pair(sys.argv[1],int(sys.argv[2])),indent=2))
