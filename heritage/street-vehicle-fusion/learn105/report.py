import json,hashlib,sys,cv2 as cv,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
old=base.parents[1]/'2026-12-28-paired98'
pack=Path(sys.argv[1])
meta=json.loads((base/'inputs.json').read_text())
data={}
for street in ('arc','lane'):
    rows=[]
    for i in range(1,7):
        key=f'{street}-{i:02}'
        orig=cv.imread(str(old/f'road/final/{street}/{i:02}.png'))
        buf=pack/f'{key}.npz'
        assert hashlib.sha256(buf.read_bytes()).hexdigest()==meta[key]['pack']
        a=np.load(buf)
        assert np.array_equal(a['rgb'][:,:,::-1],orig)
        yy,xx=np.indices(orig.shape[:2])
        wheel=np.zeros_like(xx,bool)
        for x,y,rx,ry in a['rings']:
            wheel|=((xx-x)/rx)**2+((yy-y)/ry)**2<=1
        left=([134,114,136,158,128,124] if street=='arc' else [0,0,0,6,0,8])[i-1]
        def show(im,caption):
            tile=im[351:592,left:left+560].copy()
            cv.putText(tile,caption,(6,19),cv.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1,cv.LINE_AA)
            return tile
        tiles=[show(orig,f'{i:02}   R99')]
        for v in (0,1):
            d=base/f'v{v}{i}'
            result=json.loads((d/'result.json').read_text())
            assert result['fold']==i and set(result['train'])==set(range(1,7))-{i}
            rowscores=result['results'][street]
            for k in ('free','lock'):
                im=cv.imread(str(d/f'{street}-{k}.png'))
                changed=(im!=orig).any(-1)
                assert changed.sum()==rowscores[k]['changed']
                if k=='lock':
                    assert not changed[(a['alpha']==0)|wheel].any()
                    tiles.append(show(im,['RGB loss','low-frequency loss'][v]))
            data.setdefault(street+str(v),[]).append(rowscores)
        rows.append(tiles)
    cv.imwrite(str(base/f'{street}-compare.jpg'),np.vstack([np.hstack(row)for row in rows]),[cv.IMWRITE_JPEG_QUALITY,96])
    for v in (0,1):
        cv.imwrite(str(base/f'{street}-v{v}.jpg'),np.vstack([np.hstack([rows[i][v+1],rows[i+1][v+1]]) for i in (0,2,4)]),[cv.IMWRITE_JPEG_QUALITY,96])
for name,arr in data.items():
    print(name,[(k,round(np.mean([e[k].get('core_mae',0)for e in arr]),3),sum(e[k]['outside']for e in arr),sum(e[k]['wheel']for e in arr))for k in ('base','free','lock')])
(base/'scores.json').write_text(json.dumps(data,indent=2)+'\n')
