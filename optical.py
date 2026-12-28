"""Single-sample observed irradiance proxy and matched optical filtering."""
from lock import wheel_mask
from field import project,compose
import numpy as np
import cv2 as cv

def optical(z,viewfit,base,paint,neural,rings,source,matrix,sigma=.62):
    sy,sx=np.array(source.shape[:2])/np.array(base.shape[:2])
    transform=np.array(matrix,'f')*np.array([[sx],[sy]],'f')
    transform[:,2]+=.5*(np.array([sx,sy])-1)
    tex=cv.warpAffine(source,transform,(base.shape[1],base.shape[0]),
                      flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REFLECT)
    pred,w=project(z,viewfit,.85)
    delta=cv.GaussianBlur(pred-tex,(0,0),2.).clip(-28,28)
    free=wheel_mask(w.shape,rings)[...,None]
    surface=tex+.23*delta+(.55*paint+.45*neural).clip(-5,5)
    combined=base+(surface-base)*free
    filtered=cv.GaussianBlur(combined,(0,0),sigma) if sigma else combined
    return compose(base,filtered,w**1.35)
