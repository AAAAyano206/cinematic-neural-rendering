"""Metric road plane, body-space hybrid surface and one continuous chase dolly."""
import numpy as np
import cv2 as cv
from belly import _chassis
from draw import _rotation, _Camera, _curb

def chassis():
    # Deterministic triangle quadrature makes P7's underside visible in the same depth sort as the exterior.
    rng=np.random.default_rng(629)
    blocks=[]
    for pts,n,bgr in _chassis():
        if bgr is None:continue
        for j in range(1,len(pts)-1):
            a,b,c=pts[[0,j,j+1]]
            count=1+int(np.linalg.norm(np.cross(b-a,c-a))*3200)
            u,v=rng.random((2,count,1));u=np.sqrt(u)
            p=(1-u)*a+u*((1-v)*b+v*c)
            col=np.tile(np.array(bgr)[::-1],(count,1))*rng.normal(.89,.054,(count,1))
            blocks.append(np.c_[p[:,2]*.982+.095,p[:,0],p[:,1]-.56,col])
    # Fill only the wheel's unseen inboard side and tread. Outer face remains scan-only.
    for axle in [1.47,-1.28]:
        for sign in [-1,1]:
            a,y=np.mgrid[:6.283:120j,.64:.795:12j]
            rr=.302-.006*(np.cos(159*y)>.63)
            for x,z,w in [(rr*np.cos(a),rr*np.sin(a),y),(.995*rr*np.cos(a)*(y-.64)/.155,.995*rr*np.sin(a)*(y-.64)/.155,y*0+.65)]:
                lum=(31+6*np.sin(a*4)+3*np.cos(y*91))
                blocks.append(np.stack([x+axle,w*sign,z-.25,lum,lum,lum+2],-1).reshape(-1,6))
    return np.vstack(blocks)

def camera(i,legacy=False,crane=False):
    cam=_Camera(i)
    if legacy:return cam
    t=i/120
    u=np.clip((t-.78)/1.75,0,1);u=u*u*(3-2*u)
    late=np.clip((t-2.85)/1.15,0,1);late=late*late*(3-2*late)
    target=np.array([23.5+24.77*t-1.46*max(t-1.63,0)**2, -2.1+1.74*t+1.55*u+.6*late,.65+.24*u])
    cam.eye=target+[6.45-4.9*u,-9.4-.55*u,3.35+.9*u]
    if crane:
        v=np.clip((t-.91)/1.18,0,1);v=v*v*(3-2*v)
        cam.eye+=np.array([-4.55,6.8,7.0])*(1-v)
        target+=np.array([-.82,.45,-.18])*(1-v)
    f=target-cam.eye;f=f/np.linalg.norm(f)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r)
    cam.basis=np.stack([r,np.cross(r,f),f]);cam.focal=686+36*u;cam.screen_y=210
    cam.center_x=target[0]
    return cam

def asphalt():
    raw=cv.imread('road.jpg')
    assert raw is not None
    rng=np.random.default_rng(304)
    tex=cv.resize(raw,(2048,2048),interpolation=cv.INTER_AREA)
    return cv.convertScaleAbs(cv.GaussianBlur(tex,(5,5),1.15),alpha=.40,beta=54)

def plate(tex,cam,V,K,row):
    # World metres -> texture coordinates. Camera never drives the paint marks.
    P=K@V[:3,[0,1,3]]
    A=np.array([[90,0,0],[0,90,0],[0,0,1.]])
    im=cv.warpPerspective(tex,P@np.linalg.inv(A),(1536,864),borderMode=cv.BORDER_REFLECT)
    def proj(x):
        h=np.c_[x,np.ones(len(x))]@P.T
        return np.rint(h[:,:2]/h[:,2:]).astype(np.int32)
    overlay=im.copy()
    x=8*int(cam.center_x//8)
    for y in [-6.2,-2.2,1.8,5.8,9.8,13.8,17.8,21.8,25.8,29.8,33.8,37.8]:
        for a in range(x-160,x+88,8):
            pts=[[a,y],[a+2.85,y],[a+2.85,y+.104],[a,y+.104]]
            if np.min((np.c_[pts,np.ones(4)]@P.T)[:,2])>1:cv.fillConvexPoly(overlay,proj(pts),(200,209,213),cv.LINE_AA)
    im=cv.addWeighted(overlay,.5,im,.5,0)
    # A single stripe along the closed proving ground. All coordinates in world space.
    for j in range(x-105,x+63,3):
        rect=np.array([[j,11.4],[j+3,11.4],[j+3,11.6],[j,11.6]])
        if np.min((np.c_[rect,np.ones(4)]@P.T)[:,2])>1:
            cv.fillConvexPoly(im,proj(rect),(83,157,179),cv.LINE_AA)
    im=cv.GaussianBlur(im,(9,3),2.5,sigmaY=.55)
    for car in [row[:10],row[10:20]]:
        M=_rotation(*car[3:6])
        corners=np.array(np.meshgrid([-2.16,2.16],[-.83,.83],[-.29,.68])).reshape(3,-1).T@M.T
        pts=corners[:,:2]+car[:2]+np.outer(corners[:,2]+.56+car[2],[.22,.085])
        mask=np.zeros((216,384),np.uint8)
        cv.fillConvexPoly(mask,cv.convexHull(proj(pts)//4),154,cv.LINE_AA)
        shadow=cv.GaussianBlur(mask,(0,0),3.0+3.1*max(car[2],0))
        im=cv.multiply(im,cv.cvtColor(255-cv.resize(shadow,(1536,864)),cv.COLOR_GRAY2BGR),scale=1/255)
    return im

def barrier():
    angle=.7926187471506534
    along=np.array([np.cos(angle),np.sin(angle),0])
    inward=np.array([along[1],-along[0],0])
    corners=np.array([[63.913088,-.495379,0]+a*along+b*inward+[0,0,h]
                     for h in (0.,.37731352) for a,b in ((-.9811172,.615*h),(.9811172,.615*h),(.9811172,.46701759),(-.9811172,.46701759))])
    pts=[]
    rng=np.random.default_rng(516)
    for i in range(5):
        j=(i+1)%4
        a,b,c,d=corners[[i,j,j+4,i+4] if i<4 else [4,5,6,7]]
        u,v=np.mgrid[0:1:180j,0:1:40j].reshape(2,-1,1)
        p=(a*(1-u)+b*u)*(1-v)+(d*(1-u)+c*u)*v
        value=[106,93,132,116,174][i]+rng.normal(0,12,u.shape)
        pts.append(np.c_[p,value*np.array([1.04,1.,.91])])
    return np.vstack(pts)
