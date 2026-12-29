"""Reconstruct a road receiver from the calibrated plate and the car silhouette."""
import cv2 as cv
import numpy as np
from camera_response import projected_shadow,smoothstep
from grounding import ground_coordinates
from measure import linear,encode

def receive(image,plate,matte,k,pose,hubs,ambient,contact,feather,protect=True):
    ground,hit=ground_coordinates(matte.shape,k,pose)
    trans,ambient_mask,contact_mask=projected_shadow(ground,hubs,ambient,contact)
    # Use a finite terrain footprint; preserve street furnishings beyond the plane.
    margin=np.maximum(np.abs(ground)-[1.05,2.38],0)
    falloff=1-smoothstep(np.linalg.norm(margin,axis=2),.08,1.32)
    yy=np.arange(matte.shape[0])[:,None]
    low=np.max(np.where(matte>.15,yy,-1),axis=0)
    known=np.nonzero(low>=0)[0]
    bottom=np.interp(np.arange(len(low)),known,low[known])
    bottom=cv.GaussianBlur(bottom.astype('f')[None,:],(0,0),2.)[0]
    footprint=(yy>bottom[None,:]-24)&hit
    falloff*=smoothstep(yy-bottom[None,:],-24,-6)
    target_ev=-np.log2(trans.clip(.001,1))
    target_ev=np.maximum(target_ev,contact*smoothstep(contact_mask,.01,.48))
    shadow=2**(-target_ev*falloff*hit)
    lit=255*encode(linear(plate.astype('f')/255)*shadow[...,None])
    # Clear stale shadows even outside the new footprint. Preserve all vehicle cores.
    edge=cv.distanceTransform((matte<.08).astype('uint8'),cv.DIST_L2,5)
    visible=smoothstep(edge,0,feather)
    visible*=smoothstep(yy-bottom[None,:],-6,-.5)
    # At X beyond the car, remove inherited shadow over the full ground plane.
    x=np.arange(matte.shape[1])
    outdist=np.maximum(known.min()-x,x-known.max())
    off=smoothstep(outdist,0,7)[None,:]
    visible=np.maximum(visible,off*smoothstep(yy-bottom.min(),-55,-28))
    visible*=hit*(matte<.08)
    # Inherited contact under the vehicle carries real visibility cues.
    # Re-solve only the outer penumbra. Do not let the silhouette evaluation
    # region change with the strength of this intervention.
    amount=visible*smoothstep(edge,4,35) if protect else visible
    result=np.rint(image+(lit-image)*amount[...,None]).clip(0,255).astype('uint8')
    assert np.array_equal(result[matte>=.08],image[matte>=.08])
    # Evaluate jumps in shadow attenuation after subtracting the real plate.
    outside=(edge>8)&(visible>.99)&footprint
    def audit(im):
        diff=(im.astype('f')-plate).mean(2)
        dx=np.abs(np.diff(diff,axis=1))[outside[:,:-1]&outside[:,1:]]
        dy=np.abs(np.diff(diff,axis=0))[outside[:-1]&outside[1:]]
        err=np.concatenate((dx,dy))
        return dict(p99=float(np.quantile(err,.99)),max=float(err.max()),over8=int((err>8).sum()),n=len(err))
    return result,dict(before=audit(image),after=audit(result),changed=int(np.any(image!=result,axis=2).sum()))
