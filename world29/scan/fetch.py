#!/usr/bin/env python3
"""Resume a 214-frame 3DRealCar RGB-D capture via public ZIP byte ranges.

Uses only the Python standard library. Existing files are verified and preserved.
All new assets, checkpoints and request evidence stay beside this script.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from urllib.request import Request, urlopen
import zlib

ROOT = Path(__file__).resolve().parent
CAPTURE = '2024_07_05_16_24_36'
PREFIX = f'0-200/{CAPTURE}/'
FILE_ID = '1nsYDY9hdat9LA4rHR0yQUFVfxNUfdChN'
URL = f'https://drive.usercontent.google.com/download?export=download&confirm=t&id={FILE_ID}'
OUT = ROOT/'samples'/CAPTURE
LEDGER = ROOT/'fetch_ranges.jsonl'
MANIFEST = ROOT/'fetch_manifest.json'
PRESERVED = ROOT/'fetch_existing.json'
BUDGET = 950_000_000
TAIL_LENGTH = 3_000_000
MAX_CHUNK = 9_000_000
MAX_GAP = 500_000
LOCAL_HEADER_ALLOWANCE = 542


@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    compressed: int
    size: int
    method: int
    crc: int

    @property
    def end(self):
        return self.offset+self.compressed+LOCAL_HEADER_ALLOWANCE


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    os.replace(temp,path)


class Download:
    def __init__(self):
        self.lock = threading.Lock()
        previous = ROOT/'range-ledger.tsv'
        self.prior = (4*TAIL_LENGTH + sum(int(line.split('\t')[0])
                       for line in previous.read_text().splitlines())) if previous.is_file() else 0
        self.reserved = 0
        if LEDGER.is_file():
            for line in LEDGER.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get('event')=='request':
                    self.reserved += record['bytes']

    def log(self, data):
        with LEDGER.open('a') as log:
            log.write(json.dumps(data,separators=(',',':'))+'\n')

    def get(self, begin, size):
        if not 0 < size <= MAX_CHUNK:
            raise ValueError(f'invalid range length {size}')
        suffix = begin < 0
        span = f'-{size}' if suffix else f'{begin}-{begin+size-1}'
        with self.lock:
            if self.prior+self.reserved+size > BUDGET:
                raise RuntimeError('950 MB cumulative budget exhausted')
            self.reserved += size
            self.log(dict(event='request',at=now(),range=span,bytes=size))
        try:
            request = Request(URL,headers={'Range':'bytes='+span,'Accept-Encoding':'identity'})
            with urlopen(request,timeout=24) as response:
                content = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                if response.status!=206 or int(response.headers.get('Content-Length',-1))!=size or content is None:
                    raise ValueError('expected bounded HTTP 206 with exact Content-Length')
                a,b,total = map(int,content.groups())
                if b-a+1!=size or a!=(total-size if suffix else begin):
                    raise ValueError('unexpected Content-Range offsets')
                block = response.read(size+1)
                if len(block)!=size:
                    raise ValueError(f'incomplete range ({len(block)} / {size})')
            with self.lock:
                self.log(dict(event='read',at=now(),range=span,bytes=len(block)))
            return block
        except Exception as exc:
            with self.lock:
                self.log(dict(event='error',at=now(),range=span,reason=f'{type(exc).__name__}: {exc}'))
            raise


def zip64_values(extra, original):
    if 0xffffffff not in original:
        return original
    while len(extra)>=4:
        tag,n = struct.unpack_from('<HH',extra)
        data,extra = extra[4:4+n],extra[4+n:]
        if tag==1:
            values=iter(struct.unpack('<'+'Q'*(len(data)//8),data))
            return tuple(next(values) if i==0xffffffff else i for i in original)
    raise ValueError('missing ZIP64 information')


def index(download):
    tail = ROOT/'0-200.zip.tail'
    if not tail.is_file():
        block=download.get(-TAIL_LENGTH,TAIL_LENGTH)
        tail.write_bytes(block)
    else:
        block=tail.read_bytes()
    entries={}
    at=block.find(b'PK\x01\x02')
    while at>=0 and block[at:at+4]==b'PK\x01\x02':
        fields=struct.unpack_from('<4s6H3L5H2L',block,at)
        n,x,c=fields[10:13]
        path=block[at+46:at+46+n].decode('utf-8',errors='replace')
        extra=block[at+46+n:at+46+n+x]
        at+=46+n+x+c
        if not path.startswith(PREFIX):
            continue
        name=path[len(PREFIX):]
        if re.fullmatch(r'(?:frame_\d+\.(?:jpg|json)|(?:depth|conf)_\d+\.png)',name) is None:
            continue
        size,compressed,offset=zip64_values(extra,(fields[9],fields[8],fields[16]))
        entries[name]=Member(name,offset,compressed,size,fields[4],fields[7])

    stems=sorted(n[:-4] for n in entries if n.endswith('.jpg') and n[:-4]+'.json' in entries)
    if len(stems)!=214:
        raise ValueError(f'expected 214 RGB/pose pairs, found {len(stems)}')
    groups={}
    for stem in stems:
        number=stem.removeprefix('frame_')
        names=(stem+'.jpg',stem+'.json',f'depth_{number}.png',f'conf_{number}.png')
        if not all(name in entries for name in names):
            raise ValueError(f'incomplete indexed quartet: {stem}')
        groups[number]={name:entries[name] for name in names}
    return groups


def jpeg_shape(data):
    if data[:2] != b'\xff\xd8' or data[-2:] != b'\xff\xd9':
        raise ValueError('missing JPEG SOI/EOI')
    i=2
    while i<len(data)-9:
        if data[i]!=255:
            raise ValueError('invalid JPEG header stream')
        while data[i]==255:
            i+=1
        marker=data[i]
        i+=1
        length=struct.unpack_from('>H',data,i)[0]
        if marker in (0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf):
            bits,height,width,channels=struct.unpack_from('>BHHB',data,i+2)
            return width,height,bits,channels
        if length<2 or marker in (0xda,0xd9):
            break
        i+=length
    raise ValueError('no JPEG frame header')


def inspect(member,data):
    if len(data)!=member.size or zlib.crc32(data)!=member.crc:
        raise ValueError('ZIP size or CRC mismatch')
    name=member.name
    if name.endswith('.jpg'):
        if jpeg_shape(data)!=(1920,1440,8,3):
            raise ValueError('unexpected RGB dimensions, depth or channels')
    elif name.endswith('.png'):
        if data[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
            raise ValueError('invalid PNG signature/IHDR')
        width,height,bits,color=struct.unpack_from('>IIBB',data,16)
        if (width,height,bits,color)!=(256,192,16 if name.startswith('depth_') else 8,0):
            raise ValueError(f'unexpected PNG format {(width,height,bits,color)}')
    else:
        meta=json.loads(data)
        frame=int(name[6:-5])
        if meta.get('frame_index')!=frame:
            raise ValueError(f'frame_index disagrees with {name}')
        for key,length in (('cameraPoseARFrame',16),('intrinsics',9),('projectionMatrix',16)):
            values=meta.get(key)
            if not isinstance(values,list) or len(values)!=length or not all(
                isinstance(x,(float,int)) and math.isfinite(x) for x in values
            ):
                raise ValueError(f'invalid camera field {key}')
        if any(abs(a-b)>1e-6 for a,b in zip(meta['cameraPoseARFrame'][12:],(0,0,0,1))):
            raise ValueError('unexpected ARKit homogeneous row')
    return hashlib.sha256(data).hexdigest()


def asset_kind(name):
    return 'rgb' if name.endswith('.jpg') else 'pose' if name.endswith('.json') else name.split('_')[0]


def verify_existing(groups):
    valid,errors={},{}
    for members in groups.values():
        for name,member in members.items():
            path=OUT/name
            if path.exists():
                try:
                    valid[name]=inspect(member,path.read_bytes())
                except Exception as exc:
                    errors[name]=f'existing file preserved: {type(exc).__name__}: {exc}'
    return valid,errors


def install(member,data):
    digest=inspect(member,data)
    path=OUT/member.name
    temp=path.with_suffix(path.suffix+'.partial')
    try:
        with temp.open('wb') as fd:
            fd.write(data)
        # The hard-link creates the verified output atomically without replacing a file.
        try:
            os.link(temp,path)
        except FileExistsError:
            if inspect(member,path.read_bytes())!=digest:
                raise ValueError('concurrent existing file is different')
    finally:
        temp.unlink(missing_ok=True)
    return digest


def chunks(missing):
    gap_limit = MAX_GAP if any(m.compressed >= 50_000 for m in missing) else 8_000
    ranges=[]
    for member in sorted(missing,key=lambda m:m.offset):
        if ranges:
            start,end,items=ranges[-1]
            if member.offset-end<=gap_limit and member.end-start<=MAX_CHUNK:
                ranges[-1]=(start,member.end,items+[member])
                continue
        ranges.append((member.offset,member.end,[member]))
    return ranges


def unpack(block,start,member):
    offset=member.offset-start
    if block[offset:offset+4]!=b'PK\x03\x04':
        raise ValueError('local ZIP signature mismatch')
    n,x=struct.unpack_from('<HH',block,offset+26)
    local_name=block[offset+30:offset+30+n].decode('utf-8')
    if local_name!=PREFIX+member.name:
        raise ValueError('local ZIP name disagrees with central directory')
    index=offset+30+n+x
    compressed=block[index:index+member.compressed]
    if len(compressed)!=member.compressed:
        raise ValueError('truncated member in range')
    if member.method==8:
        return zlib.decompress(compressed,-15)
    if member.method==0:
        return compressed
    raise ValueError(f'unsupported ZIP method {member.method}')


def fetch_chunk(downloader,group,tries):
    begin,end,members=group
    for attempt in range(tries):
        try:
            data=downloader.get(begin,end-begin)
            break
        except Exception as exc:
            if attempt+1==tries or 'budget exhausted' in str(exc):
                return {},{member.name:f'{type(exc).__name__}: {exc}' for member in members}
            time.sleep((attempt+1)*.65)
    good,bad={},{}
    for member in members:
        try:
            good[member.name]=install(member,unpack(data,begin,member))
        except Exception as exc:
            bad[member.name]=f'{type(exc).__name__}: {exc}'
    return good,bad


def checkpoint(groups,valid,errors,download,state):
    totals=Counter(asset_kind(n) for n in valid)
    records={}
    for index,members in groups.items():
        records[index]={name:dict(size=e.size,crc32=f'{e.crc:08x}',sha256=valid.get(name),
                                   error=errors.get(name)) for name,e in members.items()}
    complete=[number for number,row in groups.items() if row.keys()<=valid.keys()]
    value=dict(capture=CAPTURE,source=f'https://drive.google.com/file/d/{FILE_ID}/view',
               state=state,checked_at=now(),expected_frames=len(groups),complete_frames=len(complete),
               files_verified=dict(totals),previous_screen_reserved_bytes=download.prior,
               current_fetch_reserved_bytes=download.reserved,budget_bytes=BUDGET,
               errors=errors,frames=records)
    atomic_json(MANIFEST,value)
    print(f'{state}: {len(complete)}/214 complete, {len(valid)}/856 files; '
          f'{download.reserved:,} fetch bytes reserved',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6,choices=range(1,9))
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    downloader=Download()
    groups=index(downloader)
    valid,errors=verify_existing(groups)
    if not PRESERVED.exists():
        atomic_json(PRESERVED,dict(checked_at=now(),sha256=valid,errors=errors))
    previous=json.loads(PRESERVED.read_text())['sha256']
    if any(valid.get(name)!=digest for name,digest in previous.items()):
        raise SystemExit('a pre-existing file differs from the preserved SHA-256 snapshot')
    if args.verify_only:
        state='complete' if len(valid)==856 and not errors else 'incomplete'
        checkpoint(groups,valid,errors,downloader,state)
        return 0 if state=='complete' else 1
    checkpoint(groups,valid,errors,downloader,'running')
    missing=[member for row in groups.values() for name,member in row.items()
             if name not in valid and name not in errors]
    plan=chunks(missing)
    if plan:
        workers=ThreadPoolExecutor(max_workers=args.workers)
        try:
            futures=[workers.submit(fetch_chunk,downloader,group,3) for group in plan]
            for i,future in enumerate(as_completed(futures),1):
                good,bad=future.result()
                valid.update(good)
                errors.update(bad)
                if i%4==0 or i==len(futures):
                    checkpoint(groups,valid,errors,downloader,'running')
        except KeyboardInterrupt:
            workers.shutdown(cancel_futures=True)
            validated,verify_errors=verify_existing(groups)
            checkpoint(groups,validated,verify_errors|{'_run':'interrupted by SIGINT'},
                       downloader,'interrupted')
            return 130
        finally:
            workers.shutdown(cancel_futures=True)
    validated,verify_errors=verify_existing(groups)
    errors={name:why for name,why in errors.items() if name not in validated}|verify_errors
    state='complete' if len(validated)==856 and not errors else 'incomplete'
    checkpoint(groups,validated,errors,downloader,state)
    return 0 if state=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
