"""Build R108 research summaries from private GPU receipts and derived images."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from refine import run as refine
from refine import support
from verify import load_rgb, plane


def write_images(run, public):
    rows = []
    for frame, first in ((2,0), (3,0), (4,0), (6,2)):
        for wheel in (first,first+1):
            source = run / "main-0" / "full" / f"layers-{frame:02}-{wheel}.png"
            im = cv.imread(str(source))
            h, width = im.shape[:2]
            w = width//4
            tiles = []
            for sub in np.split(im,4,axis=1):
                zoom = min(162/w,110/h)
                crop = cv.resize(sub,(round(w*zoom),round(h*zoom)),interpolation=cv.INTER_CUBIC)
                tile = np.full((112,168,3),30,np.uint8)
                y = (112-crop.shape[0])//2
                x = (168-crop.shape[1])//2
                tile[y:y+crop.shape[0],x:x+crop.shape[1]] = crop
                tiles.append(tile)
            label = np.full((112,75,3),26,np.uint8)
            cv.putText(label,f"{frame:02} / {wheel}",(8,62),cv.FONT_HERSHEY_SIMPLEX,.5,
                       (235,235,235),1,cv.LINE_AA)
            rows.append(np.hstack((label,*tiles)))
    bar = np.full((37,747,3),24,np.uint8)
    for i,text in enumerate(("R106f","R108","Camera depth","Source / brake")):
        cv.putText(bar,text,(88+168*i,25),cv.FONT_HERSHEY_SIMPLEX,.52,(235,235,235),1,cv.LINE_AA)
    cv.imwrite(str(public/"layers.jpg"),np.vstack([bar,*rows]),[cv.IMWRITE_JPEG_QUALITY,93])
    six = []
    for i in range(1,7):
        im = cv.imread(str(public/"final"/f"{i:02}.png"))
        six.append(cv.resize(im,(400,300),interpolation=cv.INTER_AREA))
    cv.imwrite(str(public/"six.jpg"),np.vstack([np.hstack(six[i:i+2]) for i in (0,2,4)]),
               [cv.IMWRITE_JPEG_QUALITY,92])


def compare_detail(cameras, baseline, public):
    cal = json.loads(cameras.read_text())
    strips = []
    for frame, first in ((2,0), (3,0), (4,0), (6,2)):
        key = f"{frame:02}.png"
        images = [load_rgb(path) for path in (
            baseline/f"shared-{key}", public/"failures/first-pass"/key, public/"final"/key)]
        for wheel in (first,first+1):
            camera = cal[str(frame)]
            box, _, _ = support(plane(camera,np.array(camera["hubs"][wheel])))
            tiles = []
            for image in images:
                crop = image[box]
                h,w = crop.shape[:2]
                zoom = min(150/w,98/h)
                patch = cv.resize(crop,(round(w*zoom),round(h*zoom)),interpolation=cv.INTER_CUBIC)
                tile = np.full((102,158,3),28,np.uint8)
                y = (102-patch.shape[0])//2
                x = (158-patch.shape[1])//2
                tile[y:y+patch.shape[0],x:x+patch.shape[1]] = patch
                tiles.append(tile)
            label = np.full((102,63,3),24,np.uint8)
            cv.putText(label,f"{frame:02} / {wheel}",(5,57),cv.FONT_HERSHEY_SIMPLEX,.47,
                       (235,235,235),1,cv.LINE_AA)
            strips.append(np.hstack([label,*tiles]))
    header = np.full((33,537,3),24,np.uint8)
    for index,label in enumerate(("R106f","R108 first pass","R108 refined")):
        cv.putText(header,label,(72+158*index,22),cv.FONT_HERSHEY_SIMPLEX,.5,
                   (235,235,235),1,cv.LINE_AA)
    cv.imwrite(str(public/"refinement.jpg"),np.vstack([header,*strips]),[cv.IMWRITE_JPEG_QUALITY,94])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("public",type=Path)
    parser.add_argument("--cameras",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--observed",type=Path)
    args = parser.parse_args()
    run = args.work / "r108-wheel"
    logs = args.work / "log"
    receipts = {}
    for file in sorted(logs.glob("r108-wheel-*.rc")):
        code, seconds, card = map(int,file.read_text().split())
        receipts[file.stem] = dict(exit_code=code, wall_seconds=seconds, card=card)
    summary = {"jobs":receipts,"runs":{},"held_out":[]}
    names = (0,2,3,4,6)
    for fold in names:
        info = json.loads((run/f"main-{fold}"/"report.json").read_text())
        if fold == 0:
            summary["full_fit"] = info
        else:
            scores = {}
            samples = {}
            for mode, record in info["results"].items():
                samples[mode] = [row for row in record["frames"]
                                 if "wheel" in row and row["view"] == fold]
                assert fold not in {shot[0] for shot in record["shots"]}
                scores[mode] = float(np.mean([row["mae"] for row in samples[mode]]))
            scores["r106f"] = float(np.mean([row["mae_r106f"] for row in samples["full"]]))
            summary["held_out"].append(dict(view=fold, scores=scores, samples=samples))
        summary["runs"][fold] = dict(wall_inside_s=info["elapsed_s"], steps=info["steps"],
                                    seed=info["seed"], results=info["results"])
    depth = summary["full_fit"]["capture_depth"]
    summary["capture_summary"] = dict(valid=sum(row["valid"] for row in depth),
                                      common=sum(row["common"] for row in depth),
                                      wheel_shots=len(depth),
                                      means_mm={mode:float(np.average(
                                          [row[mode]["absolute_mm_mean"] for row in depth],
                                          weights=[row["common"] for row in depth]))
                                          for mode in ("full","flat")})
    (args.public/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    write_images(run,args.public)
    if args.cameras and args.baseline and args.observed:
        compare_detail(args.cameras,args.baseline,args.public)
        rows = []
        for info in summary["held_out"]:
            fold = info["view"]
            scores = {}
            for mode in ("full","static","flat"):
                items = refine(args.cameras,args.baseline,run/f"main-{fold}"/mode,
                               None,args.observed)
                scores[mode] = [row for row in items if row["view"] == fold]
            rows.append(dict(view=fold,**scores))
        (args.public/"refined-holdout.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
