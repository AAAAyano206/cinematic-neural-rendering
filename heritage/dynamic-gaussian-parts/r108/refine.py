"""Limit the 3D render's corrections to low frequencies inside each wheel."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from verify import SIZE, load_rgb, plane, project


def support(matrix):
    angle = np.linspace(0,2*np.pi,128)
    outline = project(matrix,np.stack((np.cos(angle),np.sin(angle)),1))
    x0,y0 = (np.floor(outline.min(0))-2).astype(int)
    x1,y1 = (np.ceil(outline.max(0))+3).astype(int)
    if x0 < 0 or y0 < 0 or x1 > SIZE[1] or y1 > SIZE[0]:
        raise ValueError("Wheel crop exceeds image bounds")
    minor = 2*np.linalg.svd(outline-outline.mean(0),compute_uv=False)[-1]/np.sqrt(len(outline)/2)
    y,x = np.mgrid[y0:y1,x0:x1]
    hom = np.stack((x+.5,y+.5,np.ones_like(x)),2) @ np.linalg.inv(matrix).T
    radius = np.linalg.norm(hom[:,:,:2]/hom[:,:,2:],axis=2)
    return np.s_[y0:y1,x0:x1], radius, max(1.,.065*minor)


def blur(image, sigma):
    return cv.GaussianBlur(image,(0,0),sigma,borderType=cv.BORDER_REFLECT101)


def fade(value):
    value = np.clip(value,0,1)
    return value*value*(3-2*value)


def restore(base, rendered, radius, sigma):
    """Use the frozen RGB wheel's detail and a bounded, spatially smooth 3D residual."""
    b = base.astype(np.float32)
    delta = rendered.astype(np.float32)-b
    support = fade((.99-radius)/.10).astype(np.float32)
    # Normalize the filter by valid samples so the tire edge cannot inject
    # either black padding or unrelated RGB into the correction.
    low = blur(delta*support[...,None],sigma)/np.maximum(blur(support,sigma)[...,None],1e-4)
    high = delta-low
    correction = .84*np.clip(low,-23,23) + .08*np.clip(high,-18,18)
    rgb = np.rint(np.clip(b+correction*support[...,None],0,255)).astype(np.uint8)
    assert np.array_equal(rgb[support==0],base[support==0])
    return rgb


def detail_metrics(base, raw, final, radius, sigma):
    def highpass(im):
        value = cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32)
        return (value-blur(value,sigma))[(radius >= .24)&(radius <= .83)]
    b = highpass(base)
    output = {}
    for name,im in (("first_pass",raw),("refined",final)):
        x = highpass(im)
        output[name] = dict(correlation=float(np.corrcoef(b,x)[0,1]),
                            mean_abs_error=float(np.mean(np.abs(b-x))),
                            contrast_ratio=float(np.linalg.norm(x)/np.linalg.norm(b)))
    return output


def run(cameras, baseline, rendered, output, observed=None):
    rows = []
    cal = json.loads(cameras.read_text())
    if output is not None:
        output.mkdir(parents=True,exist_ok=False)
    for id_view in range(1,7):
        key = f"{id_view:02}.png"
        base = load_rgb(baseline/f"shared-{key}")
        raw = load_rgb(rendered/key)
        final = base.copy()
        camera = cal[str(id_view)]
        full_support = np.zeros(SIZE,dtype=bool)
        if observed is not None:
            # Score with the identical Lanczos preprocessing used for the 3D fit.
            from PIL import Image
            with Image.open(observed/key) as target:
                truth = np.array(target.convert("RGB").resize(SIZE[::-1],Image.Resampling.LANCZOS))[:,:,::-1]
        for wheel,hub in enumerate(camera["hubs"]):
            matrix = plane(camera,np.asarray(hub))
            if matrix is None:
                continue
            box,radius,sigma = support(matrix)
            full_support[box] |= radius < .99
            final[box] = restore(base[box],raw[box],radius,sigma)
            row = dict(view=id_view,wheel=wheel,sigma_px=float(sigma),
                       detail=detail_metrics(base[box],raw[box],final[box],radius,sigma))
            if observed is not None:
                roi = radius <= .84
                row["observed_mae"] = {
                    name:float(np.abs(im[box][roi].astype(np.float32)-truth[box][roi]).mean())
                    for name,im in (("r106f",base),("first_pass",raw),("refined",final))}
            rows.append(row)
        if np.any(final[~full_support]!=base[~full_support]):
            raise AssertionError(f"Unrelated pixel changed in {key}")
        if output is None:
            continue
        if not full_support.any():
            shutil.copyfile(baseline/f"shared-{key}",output/key)
        elif not cv.imwrite(str(output/key),final,[cv.IMWRITE_PNG_COMPRESSION,6]):
            raise OSError(f"Could not save {output/key}")
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("cameras","baseline","rendered","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--observed",type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.cameras,args.baseline,args.rendered,args.output,args.observed),
                     indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
