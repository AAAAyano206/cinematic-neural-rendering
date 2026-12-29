from orbit import *
@t.no_grad()
def compare(keys):
    base=np.load('base.npz');V,K=cams(base,768)
    ids=np.flatnonzero(base['group']==2)
    rows=[];result={}
    for name in keys:
        ck=t.load('out/'+name+'/state.pt',map_location=D,weights_only=True)
        s=ck['s'];look=None
        if ck['mode']:
            look=Look({'samples':s['xyz'].cpu().numpy()},ck['mode']).to(D)
            look.load_state_dict(ck['look'])
        score=[];center=[]
        for n,i in enumerate(ids):
            v,k=V[i],K[i]
            a=draw(s,v,k,768,look(s,v) if look else None)[0].clamp(0,1)
            y=load(base['ids'][i],768)/255.
            score.append(psnr(a,y));center.append(psnr(a[140:440,120:648],y[140:440,120:648]))
            def crop(im):return cv.resize((255*im).byte().cpu().numpy()[:,:,::-1],(336,252),interpolation=cv.INTER_AREA)
            if n<6:
                if name==keys[0]:rows.append([crop(y)])
                rows[n].append(crop(a))
        print(name,np.mean(score),np.mean(center))
        result[name]=dict(full=np.mean(score),central=np.mean(center),per_view=dict(zip(base['ids'][ids],score)))
    Path('measure.json').write_text(json.dumps(result,indent=2))
    cv.imwrite('blind.jpg',np.vstack([np.hstack(y)for y in rows]),[1,95])
if __name__=='__main__':compare(sys.argv[1:])
