"""Verify the six wheel composites on CPU with the archived R106f camera."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import cv2 as cv
import numpy as np

RIM = .239
SIZE = (600, 800)


def load_rgb(path):
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.shape != (*SIZE, 3) or image.dtype != np.uint8:
        raise ValueError(f"Expected 800x600 RGB8: {path}")
    return image


def project(matrix, uv):
    hom = uv @ matrix[:, :2].T + matrix[:, 2]
    return hom[..., :2] / hom[..., 2:]


def plane(view, hub):
    K = np.array(view["intrinsics"])
    V = np.array(view["world_to_camera"])
    camera = np.linalg.solve(V[:3,:3], -V[:3,3])
    side = np.sign(hub[0])
    direction = camera-hub
    if side*direction[0]/np.linalg.norm(direction) < .30:
        return None
    matrix = K @ np.column_stack((-side*RIM*V[:3,2], RIM*V[:3,1],
                                  V[:3,:3]@hub+V[:3,3]))
    angle = np.linspace(0, 2*np.pi, 128)
    ring = project(matrix, np.stack((np.cos(angle),np.sin(angle)),1))
    minor = 2*np.linalg.svd(ring-ring.mean(0),compute_uv=False)[-1] / np.sqrt(len(ring)/2)
    if minor < 16:
        return None
    return matrix


def mask(wheels):
    y,x = np.indices(SIZE)
    pixel = np.stack((x+.5, y+.5, np.ones(SIZE)),2)
    allowed = np.zeros(SIZE,dtype=bool)
    for matrix in wheels.values():
        local = pixel @ np.linalg.inv(matrix).T
        radius = np.linalg.norm(local[:,:,:2]/local[:,:,2:],axis=2)
        allowed |= radius < .99
    return allowed


def sample_local(im, matrix, radial, angle):
    uv = np.stack(np.broadcast_arrays(radial*np.cos(angle), radial*np.sin(angle)),2)
    xy = project(matrix,uv).astype(np.float32)-.5
    return cv.remap(im,xy,None,cv.INTER_LINEAR)


def highlights(im, matrix):
    """One image metric. Registered bright peaks include material and shading."""
    radial = np.linspace(.28,.82,24)[:,None]
    angle = np.linspace(0,2*np.pi,240,endpoint=False)[None,:]
    gray = cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32)
    wheel = sample_local(gray,matrix,radial,angle)
    extended = np.concatenate((wheel[:,-32:],wheel,wheel[:,:32]),axis=1)
    contrast = (extended-cv.GaussianBlur(extended,(0,0),sigmaX=9,sigmaY=2))[:,32:-32]
    return contrast > np.quantile(contrast,.80)


def jaccard(a,b):
    return float((a&b).sum()/(a|b).sum())


def verify(cameras, baseline, output, masks=None):
    calibration = json.loads(cameras.read_text())
    rows = []
    for frame in range(1,7):
        key = f"{frame:02}.png"
        base = load_rgb(baseline / f"shared-{key}")
        final = load_rgb(output / key)
        pose = calibration[str(frame)]
        wheels = {i:m for i,h in enumerate(pose["hubs"]) if (m:=plane(pose,np.asarray(h))) is not None}
        allowed = mask(wheels)
        changed = np.any(base!=final,axis=2)
        outside = int((changed&~allowed).sum())
        if outside:
            raise ValueError(f"{frame}: {outside} unrelated pixels changed")
        if masks is not None:
            observed = cv.imread(str(masks/key),cv.IMREAD_GRAYSCALE)
            if observed is None or not np.array_equal(allowed,observed>0):
                raise ValueError(f"{frame}: renderer and independent mask disagree")
        if bool(changed.any()) != bool(wheels):
            raise ValueError(f"{frame}: the edit does not match wheel visibility")
        row = dict(view=frame, wheels=list(wheels), support_px=int(allowed.sum()),
                   changed_px=int(changed.sum()), outside_changed=outside,
                   baseline_sha256=sha256((baseline/f"shared-{key}").read_bytes()).hexdigest(),
                   output_sha256=sha256((output/key).read_bytes()).hexdigest())
        if len(wheels) == 2:
            old = [highlights(base,matrix) for matrix in wheels.values()]
            new = [highlights(final,matrix) for matrix in wheels.values()]
            row["bright_peak_jaccard"] = dict(r106f=jaccard(*old),r108=jaccard(*new))
        rows.append(row)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cameras",type=Path)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--masks",type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.cameras,args.baseline,args.output,args.masks),indent=2))


if __name__ == "__main__":
    main()
