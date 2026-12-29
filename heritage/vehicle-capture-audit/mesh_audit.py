"""Audit the first 7V Collada mesh; report counts only. No redistribution of assets."""
import hashlib,json,mmap,re,time,sys
from pathlib import Path
import numpy as np

def blocks(buf,start,end):
    while start<end:
        stop=min(start+4_000_000,end)
        if stop<end:stop=buf.rfind(b' ',start,stop)+1
        if stop<=start:raise ValueError('bad chunk')
        yield buf[start:stop].strip()
        start=stop

def audit(path,private=None):
    start=time.perf_counter()
    with path.open('rb') as f:
        b=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        assert b[-64:].strip().endswith(b'</COLLADA>')
        scale=re.search(b'<matrix sid="transform">([^<]*)</matrix>',b).group(1)
        M=np.fromstring(scale,sep=' ').reshape(4,4)
        assert b'<up_axis>Z_UP</up_axis>' in b[:1024] and b'meter="1"' in b[:1024]
        counts=[]; arrays=[]
        for i,m in enumerate(re.finditer(rb'<float_array [^>]*count="(\d+)">',b)):
            end=b.find(b'</float_array>',m.end())
            assert end>m.end()
            n=0; parts=[]
            for chunk in blocks(b,m.end(),end):
                vals=np.fromstring(chunk,sep=' ',dtype='f')
                assert np.isfinite(vals).all()
                n+=len(vals)
                if i==0:parts.append(vals)
            assert n==int(m[1])
            if i==0:xyz=np.concatenate(parts).reshape(-1,3)@M[:3,:3].T+M[:3,3]
            counts.append(n//[3,3,2][i])
        tri=re.search(rb'<triangles [^>]*count="(\d+)">',b)
        pos=b.find(b'<p>',tri.end())
        assert re.findall(rb'semantic="(\w+)".*?offset="(\d+)"',b[tri.end():pos])==[(b'VERTEX',b'0'),(b'NORMAL',b'1'),(b'TEXCOORD',b'2')]
        end=b.find(b'</p>',pos)
        assert pos>0 and end>pos
        tail=np.empty(0,'i');n=0;bad=0;deg=0
        for chunk in blocks(b,pos+3,end):
            data=np.concatenate([tail,np.fromstring(chunk,sep=' ',dtype='i')])
            size=len(data)//9*9
            tail=data[size:].copy()
            ids=data[:size].reshape(-1,3)
            bad+=int(((ids<0)|(ids>=np.array(counts))).any(axis=1).sum())
            v=ids[:,0].reshape(-1,3)
            deg+=int(((v[:,0]==v[:,1])|(v[:,0]==v[:,2])|(v[:,1]==v[:,2])).sum())
            n+=len(v)
        assert len(tail)==0 and n==int(tri[1])
        # The lowest vertices sit on the tires. Inspect central sections relative to that plane.
        xyz[:,2]-=xyz[:,2].min()
        x,y,z=xyz.T
        inner=(abs(x)<1.)&(abs(y)<.55)
        cabin=inner&(z>.65)&(z<1.10)
        under=inner&(z<.42)
        def cells(mask):
            return int(len(np.unique(np.floor(x[mask]*20)*100+np.floor(y[mask]*20))))
        if private is not None:
            import cv2 as cv
            frames=[]
            for u,v,mask in [(x,z,np.abs(y)<.25),(x,z,np.abs(y)>.65),(x,y,under),(x,y,cabin)]:
                img=np.zeros((440,1050),'uint8')
                off=392 if v is z else 220
                a=np.rint(440+u[mask]*195).astype('i')
                c=np.rint(off-v[mask]*195).astype('i')
                img[c,a]=255
                frames.append(img)
            cv.imwrite(str(private),np.vstack(frames))
        return dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),arrays=counts,triangles=n,
                    invalid_indices=bad,repeated_vertex_faces=deg,matrix=M.tolist(),bounds_m=np.ptp(xyz,axis=0).tolist(),
                    central_points=int(inner.sum()),upper_points=int(cabin.sum()),low_points=int(under.sum()),
                    upper_cells=cells(cabin),low_cells=cells(under),seconds=time.perf_counter()-start)
if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None),indent=2))
