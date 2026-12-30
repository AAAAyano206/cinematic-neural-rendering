"""Rebuild the exact renderer family in a new directory, without bundling private weights."""
from pathlib import Path
import sys,shutil,subprocess,json,hashlib
d=Path(__file__).resolve().parent
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
for x,y in [('surface','unified30'),('video','stream30')]:
    shutil.copyfile(d/(x+'.py'),out/(y+'.py'))
def build(script,*names):
    subprocess.run([sys.executable,'-B',d/(script+'.py'),*[out/(name+'.py') for name in names]],check=True)
build('build','skin30')
build('refine','skin30','fit32')
(out/'film32.py').write_text((out/'fit32.py').read_text().replace('if not debug:enc=encoder','from stream30 import writer; enc=writer'))
for script,old,new in [('panel','film32','sheet33'),('patch','film32','patch34'),('dense','patch34','dense35'),('anchor','patch34','anchor36'),('nearest','anchor36','near37'),('hazard','near37','hazard38')]:
    build(script,old,new)
ids={hashlib.sha256(p.read_bytes()).hexdigest():p.name for p in out.glob('*.py')}
for meta in sorted(d.glob('*/render.json')):
    x=json.loads(meta.read_text())
    assert x['renderer'] in ids,meta
    print(meta.parent.name,ids[x['renderer']])
