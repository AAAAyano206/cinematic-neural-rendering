"""Fixed camera. Change text only, then test roof transport against a delayed placebo."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
source=here.parent/'2026-12-29-coupled'/'inputs'
for name,delay in [('plain',None),('onset',0),('late',1)]:
    cfg=json.loads((source/('passive.json' if delay is None else 'pressure.json')).read_text())
    cfg['name']=name
    if delay is not None:
        cfg.update(delay=delay,steps=[6,7,8,9,10,11,12],strength=.85,bound=.22)
        cfg['events']=[e for e in cfg['events'] if e['kind']=='roof']
        assert max(e['token'] for e in cfg['events'])+delay<28
    (here/(name+'.json')).write_text(json.dumps(cfg,indent=1)+'\n')
