from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time, sys, json, hashlib, zlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'2026-12-28-optic/real'))
import fetch_views as f
root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
entries=f.catalogue()
print(len(entries),sum(e[1] for e in entries.values()),flush=True)
def get(k):
    p=root/k
    for i in range(5):
        try:
            if not (p.exists() and zlib.crc32(p.read_bytes())==entries[k][-1]):p.write_bytes(f.extract(entries[k]))
            return k, hashlib.sha256(p.read_bytes()).hexdigest()
        except Exception as e:
            print(k, str(e)[:50], flush=True);time.sleep(2+i)
    raise RuntimeError(k)
with ThreadPoolExecutor(10) as pool:
    d=dict(pool.map(get, sorted(entries,key=lambda k:k[-4:],reverse=True)))
(root.parent/'capture.json').write_text(json.dumps(d,sort_keys=True,indent=1)+'\n')
