"""Rasterize visible surface samples. Images are OpenCV BGR, display units."""
import cv2 as cv
import numpy as np

def project(z,values,sigma=.6):
    yy,xx=z['address'].T
    assert len(yy)==len(values) and values.shape[1]==3
    mask=z['mask'].astype('f').clip(0,1)
    w=np.zeros_like(mask)
    w[yy,xx]=z['weight'].clip(.2,1)
    a=np.zeros((*mask.shape,3),'f')
    a[yy,xx]=values.astype('f')*w[yy,xx,None]
    def blur(x,s):return cv.GaussianBlur(x,(0,0),s)
    w1=blur(w,sigma)
    w2=blur(w,2.)
    small=blur(a,sigma)/w1.clip(1e-6)[...,None]
    wide=blur(a,2.)/w2.clip(1e-6)[...,None]
    gate=np.clip(w1*6,0,1)[...,None]
    return small*gate+wide*(1-gate),mask*np.clip(w2*12,0,1)

def compose(base,field,weight):
    return np.rint(base+(field-base)*weight[...,None]).clip(0,255).astype('uint8')
