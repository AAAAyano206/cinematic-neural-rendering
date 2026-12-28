"""R87 projected-support vehicle matte."""
import cv2 as cv
import numpy as np


def mask(b,plate,sh,mass):
    # Reject free-space returns using the calibrated rendering and its empty plate.
    # A change consisting entirely of an achromatic ground shadow is not a surface.
    x1,y1,x2,y2=sh['box'];y,x=np.mgrid[:600,:800]
    support=(x>=x1-1)&(x<=x2+1)&(y>=y1-1)&(y<=y2+1)
    f=b.astype('f');q=plate.astype('f')
    t=((f*q).sum(-1)/(q*q).sum(-1).clip(1)).clip(0,1)
    delta=np.abs(f-t[...,None]*q).max(-1)
    seed=support&(mass>0)&(delta>2.5)
    dense=cv.boxFilter(seed.astype('f'),-1,(5,5))
    v=cv.morphologyEx((dense>.33).astype('uint8'),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))
    _,labels,stats,_=cv.connectedComponentsWithStats(v,8)
    v=(stats[labels,4]>26)&(labels!=0)
    cnts,_=cv.findContours(v.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    matte=np.zeros_like(mass);cv.drawContours(matte,cnts,-1,1.,cv.FILLED)
    matte=cv.GaussianBlur(matte,(5,5),.72)*support
    return matte
