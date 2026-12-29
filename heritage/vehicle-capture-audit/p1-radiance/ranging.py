from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time, sys, json, hashlib, zlib
import source as f
root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
all_files=f.catalogue()
ids={n[6:11] for n in all_files if n.endswith(".jpg")}
entries={k:v for k,v in all_files.items() if k.split("_")[-1][:5] in ids and k.endswith(".png")}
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
(root.parent/'ranging.json').write_text(json.dumps(d,sort_keys=True,indent=1)+'\n')
