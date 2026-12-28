"""Observed-view transfer. No inference of unseen geometry or lens parameters."""
import cv2 as cv
import numpy as np
from field import compose,project

def wheel_mask(shape,rings):
    y,x=np.ogrid[:shape[0],:shape[1]]
    free=np.ones(shape,'f')
    for cx,cy,rx,ry in rings:
        dist=np.hypot((x-cx)/rx,(y-cy)/ry)
        t=np.clip((dist-.89)/.32,0,1)
        free=np.minimum(free,t*t*(3-2*t))
    return free.astype('f')

def relight(z,viewfit,base,paint_delta,neural_delta,rings):
    # Sample the observed high frequencies, damp shifts only in low frequencies.
    observation,coverage=project(z,z['rgb'],.49)
    prediction,_=project(z,viewfit,.85)
    bias=cv.GaussianBlur(prediction-observation,(0,0),2.).clip(-28,28)
    light=(paint_delta*.55+neural_delta*.45).clip(-5,5)
    field=observation+.23*bias+light
    alpha=coverage**1.35
    free=wheel_mask(coverage.shape,rings)
    return compose(base,field,alpha),compose(base,field,alpha*free),dict(
        support=int((alpha>.5).sum()),wheel_core=int((free==0).sum()),
        average_bias=float(np.mean(np.abs(.23*bias[alpha>.5]))) if (alpha>.5).any() else None,
        average_r95=float(np.mean(np.abs(light[alpha>.5]))) if (alpha>.5).any() else None)
