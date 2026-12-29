"""Screen a bounded sample of official 3DRealCar ZIPs via guarded HTTP byte ranges."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
from threading import Lock
from urllib.request import Request, urlopen
import zlib

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVES = {
    'HQ200': '1OdLv3_tJeO4fQa6rPaR8fxfVqLHMloqN',
    'HQ339': '157R_hLNlVGM36DPizqbjCNjA2yvnDjQZ',
    '600-800': '1pRkrOaJTKEZgV_0B47_wDDxdo711kZzJ',
    '0-200': '1nsYDY9hdat9LA4rHR0yQUFVfxNUfdChN',
}
INDEX_BYTES = 3_000_000
BUDGET = 400_000_000
LEDGER = HERE/'range-ledger.tsv'
LIMIT_LOCK = Lock()
SPENT = sum(int(line.split('\t')[0]) for line in LEDGER.read_text().splitlines()) if LEDGER.exists() else 0
# Four tails were retrieved before this script was written.
SPENT += 4*INDEX_BYTES


@dataclass(frozen=True)
class Entry:
    offset: int
    compressed: int
    uncompressed: int
    method: int
    crc: int


def range_bytes(archive, offset, size):
    global SPENT
    if not 0 < size <= 45_000_000:
        raise ValueError(f'Refusing {size} byte range')
    first = offset if offset >= 0 else None
    span = f'{first}-{first+size-1}' if first is not None else str(-size)
    with LIMIT_LOCK:
        if SPENT + size > BUDGET:
            raise ValueError('400 MB download budget')
        SPENT += size
        with LEDGER.open('a') as out:
            out.write(f'{size}\t{archive}\t{span}\n')
    url = f'https://drive.usercontent.google.com/download?export=download&confirm=t&id={ARCHIVES[archive]}'
    with urlopen(Request(url, headers={'Range': 'bytes='+span}), timeout=13) as response:
        reported = response.headers.get('Content-Range','')
        if response.status != 206 or int(response.headers.get('Content-Length',-1)) != size:
            raise ValueError('Expected bounded HTTP 206')
        if first is not None and not reported.startswith(f'bytes {span}/'):
            raise ValueError('Returned unexpected range')
        payload = response.read(size+1)
        if len(payload) != size:
            raise ValueError('Incomplete response')
    return payload


def central_catalogue(archive):
    path = HERE/(archive+'.zip.tail')
    if not path.is_file():
        path.write_bytes(range_bytes(archive,-INDEX_BYTES,INDEX_BYTES))
    data = path.read_bytes()
    pos = data.find(b'PK\x01\x02')
    groups = defaultdict(dict)
    while pos >= 0 and data[pos:pos+4] == b'PK\x01\x02':
        header = struct.unpack_from('<4s6H3L5H2L',data,pos)
        name_len, extra_len, comment_len = header[10:13]
        name = data[pos+46:pos+46+name_len].decode(errors='replace')
        extra = data[pos+46+name_len:pos+46+name_len+extra_len]
        pos += 46+name_len+extra_len+comment_len
        if name.count('/') != 2 or name.endswith('/'):
            continue
        offset, compressed, uncompressed = header[16],header[8],header[9]
        if 0xffffffff in (offset,compressed,uncompressed):
            while len(extra) >= 4:
                tag, length = struct.unpack_from('<HH',extra)
                if tag == 1:
                    fields = iter(struct.unpack('<'+'Q'*(length//8),extra[4:4+length]))
                    if uncompressed == 0xffffffff:
                        uncompressed = next(fields)
                    if compressed == 0xffffffff:
                        compressed = next(fields)
                    if offset == 0xffffffff:
                        offset = next(fields)
                    break
                extra = extra[4+length:]
        if 0xffffffff == offset:
            continue
        _,vehicle,member = name.split('/')
        groups[vehicle][member] = Entry(offset,compressed,uncompressed,header[4],header[7])
    return groups


def extract(archive, entry):
    length = entry.compressed
    if not 0 < entry.uncompressed <= 280_000_000:
        raise ValueError('Uncompressed ZIP member exceeds local bound')
    data = range_bytes(archive,entry.offset,30+512+length)
    if data[:4] != b'PK\x03\x04':
        raise ValueError('Wrong local ZIP header')
    name,extra = struct.unpack_from('<HH',data,26)
    start = 30+name+extra
    compressed = data[start:start+length]
    if entry.method == 8:
        raw = zlib.decompress(compressed,-15)
    elif entry.method == 0:
        raw = compressed
    else:
        raise ValueError('Unsupported ZIP compression')
    if len(raw) != entry.uncompressed or zlib.crc32(raw) != entry.crc:
        raise ValueError('ZIP length/CRC mismatch')
    return raw


def read_pose(raw):
    meta = json.loads(raw)
    c2w = np.asarray(meta['cameraPoseARFrame'],float).reshape(4,4)
    if not np.allclose(c2w[3],[0,0,0,1]) or not np.allclose(c2w[:3,:3].T@c2w[:3,:3],np.eye(3),atol=1e-4):
        raise ValueError('Expected row-major rigid camera pose')
    return dict(c=c2w[:3,3].tolist(),ray=(-c2w[:3,2]).tolist(),
                exposure=meta.get('exposureDuration'),motion=meta.get('motionQuality'))


def full_pairs(files):
    return sorted(name[:-5] for name in files if re.fullmatch(r'frame_\d+\.json',name) and
                  name[:-5]+'.jpg' in files)


def traj_stats(poses):
    names = sorted(poses)
    centers = np.array([poses[name]['c'] for name in names])
    rays = np.array([poses[name]['ray'] for name in names])
    pos = centers[:,[0,2]]
    dxz = rays[:,[0,2]]
    dxz /= np.linalg.norm(dxz,axis=1)[:,None]
    normals = np.column_stack((dxz[:,1],-dxz[:,0]))
    rhs = np.sum(normals*pos,axis=1)
    center = np.linalg.lstsq(normals,rhs,rcond=None)[0]
    for _ in range(4):
        residual = np.abs(normals@center-rhs)
        weight = np.sqrt(np.minimum(1,.65/np.maximum(residual,1e-8)))
        center = np.linalg.lstsq(normals*weight[:,None],rhs*weight,rcond=None)[0]
    offset = pos-center
    distances = np.linalg.norm(offset,axis=1)
    aim = np.sum(dxz*(-offset),axis=1)/np.maximum(distances,1e-8)
    angles = np.degrees(np.arctan2(offset[:,0],offset[:,1]))%360
    keep = (distances>=2.35)&(distances<=7)&(aim>=.75)
    base = np.percentile(centers[:,1]+rays[:,1]*distances/np.linalg.norm(rays[:,[0,2]],axis=1),50)
    elev = np.degrees(np.arctan2(centers[:,1]-base,distances))
    sectors = set((angles[keep]//30).astype(int))
    sorted_angles = np.sort(angles[keep])
    gap = float(np.diff(np.r_[sorted_angles,360+sorted_angles[:1]]).max()) if len(sorted_angles)>1 else 360.
    return dict(center_xz=center.tolist(), inferred_aim_y=float(base),
                sampled=len(names), eligible=int(keep.sum()), sectors=len(sectors),
                largest_gap_deg=round(gap,2),
                distance_p10_p50_p90=np.quantile(distances,[.1,.5,.9]).round(3).tolist(),
                relative_camera_height_range=(centers[:,1]-base).min().round(3).item(),
                height_p10_p90=np.quantile(centers[:,1]-base,[.1,.9]).round(3).tolist(),
                elevation_p10_p90=np.quantile(elev,[.1,.9]).round(3).tolist(),
                frames={name:{'azimuth':round(float(a),3),'radius':round(float(r),3),
                              'elevation':round(float(e),3),'eligible':bool(ok)}
                        for name,a,r,e,ok in zip(names,angles,distances,elev,keep)})


def catalogue():
    out = {}
    for archive in ARCHIVES:
        for vehicle,files in central_catalogue(archive).items():
            if len(full_pairs(files)) >= 90 and not vehicle.endswith('special vehicles'):
                out[(archive,vehicle)] = files
    return out


def screen(args, catalog):
    existing = HERE/'screen.json'
    report = json.loads(existing.read_text()) if existing.exists() else {}
    def download(archive, entry):
        return read_pose(extract(archive,entry))
    queue = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for (archive,vehicle),files in catalog.items():
            if args.vehicle and vehicle not in args.vehicle:
                continue
            pairs = full_pairs(files)
            names = [pairs[i] for i in np.linspace(0,len(pairs)-1,args.poses).round().astype(int)]
            key = archive+'/'+vehicle
            record = report.setdefault(key,dict(
                archive=archive,vehicle=vehicle,pairs=len(pairs),
                assets={n:{'compressed': e.compressed,'raw': e.uncompressed}
                        for n,e in files.items() if n.endswith(('.obj','.mtl','info.json','.arkit'))},
                has_depth=sum(n.startswith('depth_') for n in files),
                has_confidence=sum(n.startswith('conf_') for n in files),
                poses={}))
            for name in names:
                if name not in record['poses']:
                    queue[pool.submit(download,archive,files[name+'.json'])]=(key,name)
        errors=0
        for future in as_completed(queue):
            key,name=queue[future]
            try:
                report[key]['poses'][name]=future.result()
            except Exception as error:
                if errors < 10:
                    print('Error',key,name,type(error).__name__,str(error),flush=True)
                errors += 1
    for key in report:
        if len(report[key]['poses']) >= 7:
            report[key]['metrics']=traj_stats(report[key]['poses'])
    existing.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    ranked = sorted((r for r in report.values() if 'metrics' in r), key=rank)
    for row in ranked:
        m=row['metrics']
        print(row['archive'],row['vehicle'],row['pairs'],m['sampled'],m['eligible'],
              m['sectors'],m['largest_gap_deg'],m['distance_p10_p50_p90'],
              m['elevation_p10_p90'], list(row['assets']),flush=True)
    print('errors',errors,'total budget reserved bytes',SPENT)


def rank(row):
    metrics = row['metrics']
    return (metrics['largest_gap_deg'], -metrics['sectors'], -metrics['eligible'])


def pick_views(row, count):
    frames = row['metrics']['frames']
    candidates = [(k,v) for k,v in frames.items() if v['eligible']]
    if len(candidates) < 6:
        candidates = list(frames.items())
    def quality(row, angle):
        _,v=row
        diff=abs((v['azimuth']-angle+180)%360-180)
        return diff + max(0,3-v['radius'])*10
    result={}
    for angle in np.linspace(0,360,count,endpoint=False):
        name,pose = min(candidates,key=lambda p:quality(p,angle))
        result[name]=pose
    return sorted(result.items(),key=lambda p:p[1]['azimuth'])


def previews(args,catalog):
    report = json.loads((HERE/'screen.json').read_text())
    ranked = sorted((r for r in report.values() if 'metrics' in r),key=rank)
    rows = [r for r in ranked if r['vehicle'] in args.vehicle] if args.vehicle else ranked[:args.top]
    for row in rows:
        archive,car=row['archive'],row['vehicle']
        folder=HERE/'samples'/car
        folder.mkdir(parents=True,exist_ok=True)
        names=pick_views(row,args.views)
        files=catalog[(archive,car)]
        def fetch(record):
            name,_=record
            for suffix in ('.jpg','.json'):
                target=folder/(name+suffix)
                if not target.is_file():
                    target.write_bytes(extract(archive,files[name+suffix]))
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(fetch,names))
        tile=[]
        for name,meta in names:
            im=cv2.imread(str(folder/(name+'.jpg')),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            thumb=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
            thumb=cv2.copyMakeBorder(thumb,21,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
            s=f"{name}  {meta['azimuth']:.1f} deg  {meta['radius']:.2f} m"
            cv2.putText(thumb,s,(7,15),cv2.FONT_HERSHEY_SIMPLEX,.44,(230,230,230),1,cv2.LINE_AA)
            tile.append(thumb)
        visible=(folder/'views.json')
        visible.write_text(json.dumps(dict(zip((n for n,_ in names),(m for _,m in names))),indent=2)+'\n')
        while len(tile)%4:
            tile.append(np.zeros_like(tile[0]))
        cv2.imwrite(str(folder/'contact.jpg'),np.vstack([np.hstack(tile[i:i+4]) for i in range(0,len(tile),4)]),
                    [cv2.IMWRITE_JPEG_QUALITY,90])
        print(car,'photos',len(names),'reserved bytes',SPENT,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('screen','preview'))
    parser.add_argument('--poses',type=int,default=16)
    parser.add_argument('--views',type=int,default=12)
    parser.add_argument('--top',type=int,default=5)
    parser.add_argument('--vehicle',action='append',default=[])
    args=parser.parse_args()
    if args.stage=='screen':
        screen(args,catalogue())
    else:
        previews(args,catalogue())


if __name__=='__main__':
    main()
