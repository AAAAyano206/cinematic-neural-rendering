"""Rasterize hand-traced R115/03 material boundaries in original pixel coordinates."""

import argparse
import hashlib
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "2026-12-28-rig112/ground/final/03.png"
SOURCE_SHA256 = "37503009b3fe682429bde442981fb4f845c235339cda207edbc4b4b0c612979f"
SIZE = (1536, 1024)
SCALE = 8
CROP = (167, 450, 1390, 815)
WORK_SIZE = ((CROP[2] - CROP[0]) * SCALE, (CROP[3] - CROP[1]) * SCALE)

SILHOUETTE = """
M 178.5 770.0
C 179.1 767.4 183.3 765.5 187.2 763.4
C 183.9 753.0 180.3 745.0 180.8 729.6
L 180.3 693.2
C 180.6 687.3 180.3 682.2 185.6 679.4
L 193.0 674.2 L 193.0 669.1 L 188.2 666.8
L 192.3 662.5 L 194.3 651.6 L 198.7 647.3
C 204.5 640.1 215.0 633.7 223.2 626.6
C 239.1 615.6 258.2 606.1 284.4 598.8
C 321.2 587.2 356.6 579.1 400.2 575.0
C 442.0 570.1 482.1 565.6 543.0 560.4
C 581.6 535.4 631.8 507.2 680.6 485.0
C 715.8 469.7 754.2 466.7 805.7 463.7
C 880.6 460.0 959.0 461.5 1022.2 471.8
C 1022.5 468.8 1029.7 467.2 1034.8 465.8
C 1041.1 461.4 1049.2 459.8 1056.0 460.0
C 1057.8 460.1 1054.0 464.7 1054.8 468.0
C 1056.9 472.0 1059.0 477.0 1053.8 477.6
C 1104.3 487.3 1141.7 501.9 1180.9 520.0
C 1205.2 530.8 1227.1 542.5 1248.5 550.6
C 1272.4 555.6 1320.6 554.9 1339.3 564.5
C 1347.0 568.5 1342.5 572.9 1343.8 579.8
C 1343.8 585.5 1348.6 594.0 1350.0 597.0
C 1362.1 600.5 1354.8 621.3 1356.5 635.9
L 1357.4 655.4
C 1360.6 659.2 1366.7 662.7 1370.2 668.2
C 1379.0 673.0 1375.9 687.5 1376.1 694.7
L 1375.3 715.7
C 1379.0 721.1 1379.4 724.4 1375.6 730.1
C 1371.8 737.0 1368.2 742.4 1364.8 746.5
L 1356.2 761.8 L 1349.6 764.8
C 1309.0 774.0 1272.6 781.5 1237.8 783.8
L 1222.0 779.3
C 1225.0 765.4 1227.4 753.8 1226.1 740.3
C 1224.4 712.9 1211.4 689.0 1191.3 675.6
C 1175.3 664.8 1156.5 659.4 1135.4 660.1
C 1111.7 660.0 1090.9 668.8 1075.4 684.3
C 1061.6 697.4 1051.9 716.0 1047.6 738.4
C 1044.7 756.1 1046.6 775.4 1053.0 793.3
L 1034.0 794.5
C 995.0 796.8 936.0 795.4 886.0 796.0
L 741.0 797.3 L 611.0 798.4 L 503.5 798.0 L 503.3 792.1
L 487.0 790.0
C 490.0 777.0 492.5 762.5 491.7 749.1
C 491.6 723.4 480.6 699.2 461.4 681.2
C 443.3 665.8 421.8 658.6 397.4 659.6
C 372.1 659.1 349.0 669.8 332.8 686.9
C 317.4 702.4 309.4 724.8 308.0 745.8
C 307.0 760.9 307.9 775.2 313.1 789.4
L 301.9 792.8 L 302.2 798.9 L 295.2 800.1
C 254.2 797.5 219.5 789.3 190.8 780.2
C 185.6 778.1 178.0 774.0 178.5 770.0
Z
"""

# Each glass island ends at the visible opaque cabin feature or window seal.
GLASS = (
    # Near-side front pane. The mirror, steering wheel and driver seat break up its lower edge.
    """
    M 657.1 543.0
    C 669.1 535.4 682.8 528.8 695.1 523.0
    C 723.2 509.5 755.6 501.4 807.2 498.7
    L 805.1 506.0
    C 799.0 506.2 794.8 509.7 791.4 517.5
    C 787.5 525.3 785.6 534.7 787.0 541.4
    L 780.0 555.5
    C 751.7 558.1 713.6 558.2 681.1 559.4
    C 678.2 554.2 673.0 546.3 669.4 546.2
    C 663.9 545.4 662.9 551.8 666.1 559.2
    L 654.8 559.6
    C 658.0 557.1 662.0 554.3 661.3 550.8
    C 661.0 547.2 659.0 544.4 657.1 543.0 Z
    """,
    # Near-side rear door pane, above the far door beltline and outside the headrests.
    """
    M 864.0 556.1 L 867.3 516.8
    C 868.5 505.1 873.7 500.0 885.3 499.4
    C 916.4 499.5 948.1 501.7 971.0 505.1
    C 973.2 508.5 975.2 512.7 976.6 517.0
    C 965.6 517.0 963.4 524.0 962.1 531.4
    C 961.5 539.4 963.0 545.8 970.4 549.6
    L 964.1 553.2
    C 935.1 554.0 898.2 554.7 864.0 556.1 Z
    """,
    # Visible slit past the right-hand rear headrest.
    """
    M 995.1 508.6 C 1004.2 511.5 1008.4 514.1 1012.8 519.0
    C 1024.1 531.5 1028.2 541.6 1030.7 554.3 L 1023.8 553.5
    C 1023.4 542.8 1020.6 533.5 1014.0 529.3
    C 1010.9 526.7 1007.7 525.5 1003.6 525.7 Z
    """,
    # Fixed rear quarter pane. The black framing and sill border stay opaque.
    """
    M 1051.5 520.0
    C 1073.5 526.6 1110.9 543.6 1140.0 560.0
    C 1144.8 563.0 1143.4 564.9 1137.3 565.2
    L 1090.4 566.7
    C 1084.0 566.1 1081.8 563.3 1078.4 558.4
    C 1069.9 545.7 1059.6 531.1 1051.5 520.0 Z
    """,
)

# Paint exclusions are traced separately from the transmissive subset of the glazing.
PAINT_CUTOUTS = (
    # Side glazing, seals, bright surround, pillars and attached mirror hardware.
    """
    M 557.0 589.4
    C 600.6 553.3 646.1 521.4 693.0 501.5
    C 726.5 487.7 772.0 480.7 814.6 478.8
    C 890.4 475.2 961.6 481.9 1014.9 494.4
    C 1074.1 508.4 1134.0 536.6 1181.3 561.3
    C 1191.5 566.9 1192.1 571.1 1180.1 573.8
    C 1153.9 579.8 1083.6 577.3 1035.1 578.3
    L 836.1 582.5 L 654.4 587.3
    C 652.0 591.9 643.9 592.7 625.8 592.6
    L 624.0 596.0 L 636.0 597.3 L 644.2 609.1
    L 606.0 610.4 C 597.3 608.3 596.8 600.4 598.4 591.3
    L 557.0 589.4 Z
    """,
    # Front windscreen and wiper recess, viewed nearly edge-on.
    """
    M 506.9 568.4 C 508.5 565.5 527.3 561.4 542.7 560.6
    C 588.1 531.2 638.7 503.7 687.7 482.7 L 699.3 489.7
    C 653.9 509.9 590.9 548.6 546.4 578.8
    C 533.2 581.8 518.6 579.4 511.2 574.7 Z
    """,
    # Backlight and dark glazing seal above the rear pillar.
    """
    M 1092.0 487.2 C 1144.3 501.6 1194.3 525.8 1245.0 549.3
    C 1250.1 552.1 1250.5 555.4 1245.8 559.7
    C 1203.5 543.9 1151.1 515.9 1087.8 500.4 Z
    """,
    # Antenna.
    """
    M 1020.6 472.2 C 1024.1 468.3 1033.2 468.0 1036.3 465.6
    C 1045.6 459.8 1050.2 459.1 1057.0 459.5
    C 1058.5 460.8 1053.7 465.9 1055.3 468.6
    C 1056.9 473.6 1058.3 474.7 1055.5 478.1 Z
    """,
    # Headlamp assembly on the front corner.
    """
    M 192.1 649.3 C 194.2 645.1 202.0 643.2 210.6 641.8
    C 237.5 640.6 269.9 638.4 291.8 635.6
    C 304.2 634.1 304.8 638.6 297.7 643.8
    C 277.8 656.6 264.9 667.5 252.2 671.1
    C 238.4 674.0 213.7 672.1 201.9 670.8
    L 189.3 669.7 L 187.6 666.0 Z
    """,
    # Front air intake and grille.
    """
    M 178.4 696.8 C 195.4 697.0 215.7 697.4 225.4 703.0
    C 237.6 709.3 241.0 735.8 252.2 765.0
    C 246.1 773.3 218.7 768.3 190.0 765.5
    L 178.0 769.7 Z
    """,
    # Lower front splitter.
    """
    M 174.0 764.6 C 200.1 775.0 230.6 776.4 296.6 776.8
    L 306.1 802.0 L 173.0 802.0 Z
    """,
    # Front wheel opening including visible non-paint liner.
    """
    M 294.0 802.0
    C 296.1 774.0 293.0 749.9 302.5 713.3
    C 317.9 668.4 355.2 650.0 395.4 649.2
    C 452.7 647.9 495.2 685.8 502.2 741.0
    C 504.1 757.4 505.5 781.0 503.9 801.9 Z
    """,
    # Rear wheel opening including visible non-paint liner.
    """
    M 1029.8 804.0
    C 1030.8 781.4 1033.1 754.7 1037.6 732.7
    C 1047.5 682.5 1084.8 650.0 1136.1 649.9
    C 1190.0 648.5 1228.9 682.2 1238.8 729.2
    C 1244.1 749.2 1242.3 768.0 1241.6 789.0
    L 1243.0 804.0 Z
    """,
    # Narrow bright sill trim. The painted rocker below remains in the mask.
    """
    M 503.5 776.2 L 690.0 772.6 L 817.0 770.7
    C 892.4 769.9 955.0 768.7 996.5 768.8
    L 1018.1 770.5 L 1000.4 772.9
    C 952.5 774.6 891.7 775.3 817.0 776.6
    L 689.5 778.1 L 503.5 781.7 Z
    """,
    # Black front and rear handle assemblies.
    """
    M 746.5 621.8 C 746.7 615.4 761.6 612.1 778.4 612.5
    C 793.9 612.2 808.6 613.0 811.1 618.6
    C 814.5 625.9 803.6 632.9 782.4 633.2
    C 766.4 633.8 745.4 629.6 746.5 621.8 Z
    """,
    """
    M 998.2 617.0 C 998.2 610.5 1010.3 606.4 1028.7 606.4
    C 1044.2 606.4 1061.1 604.9 1062.2 612.4
    C 1063.6 621.1 1051.4 628.2 1032.5 628.1
    C 1019.1 628.0 997.6 624.5 998.2 617.0 Z
    """,
    # Rear tail lamp, low reflector and metallic bottom trim.
    """
    M 1295.5 603.3 C 1299.7 597.7 1328.7 599.4 1352.3 596.6
    C 1357.7 597.3 1359.0 612.8 1356.5 624.4
    L 1346.8 638.1 C 1341.3 641.9 1335.3 642.4 1330.8 639.4
    C 1317.7 631.1 1305.0 614.1 1295.5 605.4 Z
    """,
    """
    M 1364.2 720.4 C 1365.1 717.4 1368.1 713.3 1372.2 710.3
    L 1375.6 709.9 L 1374.1 717.1 C 1370.3 720.2 1366.4 721.7 1364.2 720.4 Z
    """,
    """
    M 1242.4 784.8
    C 1296.0 777.7 1326.9 770.9 1342.6 763.8
    C 1352.2 756.8 1352.5 749.5 1369.0 740.7
    L 1376.0 740.2 L 1362.3 775.9 L 1240.0 796.0 Z
    """,
)

MIRROR_CAP = """
M 601.0 573.3 C 604.2 564.6 615.0 558.6 624.6 555.7
C 637.3 551.0 650.9 556.1 655.8 566.5
L 656.1 571.2 C 643.4 572.6 620.8 573.5 601.0 573.3 Z
"""


def trace(draw, path, fill):
    """Sample the absolute cubic outlines densely enough for the raster grid."""
    points = []
    for line in path.strip().splitlines():
        tokens = iter(line.split())
        for command in tokens:
            if command in ("M", "L"):
                points.append((float(next(tokens)), float(next(tokens))))
            elif command == "C":
                start = points[-1]
                first, second, end = [
                    (float(next(tokens)), float(next(tokens))) for _ in range(3)
                ]
                span = math.dist(start, first) + math.dist(first, second) + math.dist(second, end)
                steps = max(4, math.ceil(span * 2))
                for step in range(1, steps + 1):
                    t = step / steps
                    u = 1 - t
                    points.append(tuple(
                        u**3 * a + 3 * u**2 * t * b + 3 * u * t**2 * c + t**3 * d
                        for a, b, c, d in zip(start, first, second, end)
                    ))
            elif command != "Z":
                raise ValueError(f"Unsupported path command {command}")
    draw.polygon([
        (round((x - CROP[0]) * SCALE), round((y - CROP[1]) * SCALE))
        for x, y in points
    ], fill=fill)


def downsample(work):
    width, height = CROP[2] - CROP[0], CROP[3] - CROP[1]
    mask = Image.new("L", SIZE)
    mask.paste(work.resize((width, height), Image.Resampling.BOX), CROP[:2])
    return mask


def make_masks():
    body = Image.new("L", WORK_SIZE)
    trace(ImageDraw.Draw(body), SILHOUETTE, 255)

    glass = Image.new("L", WORK_SIZE)
    for path in GLASS:
        trace(ImageDraw.Draw(glass), path, 255)

    paint = Image.new("L", WORK_SIZE, 255)
    paint_draw = ImageDraw.Draw(paint)
    for path in PAINT_CUTOUTS:
        trace(paint_draw, path, 0)
    trace(paint_draw, MIRROR_CAP, 255)
    paint = ImageChops.multiply(paint, ImageChops.invert(glass))

    return {
        "body": downsample(body),
        "glass": downsample(ImageChops.multiply(glass, body)),
        "paint": downsample(ImageChops.multiply(paint, body)),
    }


def write_audit(source, masks, directory):
    directory.mkdir(parents=True, exist_ok=True)
    colors = {"body": (42, 227, 157), "glass": (39, 193, 255), "paint": (245, 66, 164)}
    crop = (165, 448, 1390, 826)
    for name, mask in masks.items():
        tint = Image.new("RGB", SIZE, colors[name])
        alpha = mask.point(lambda value: round(value * 0.38))
        tint.paste(source, mask=ImageChops.invert(alpha))
        tint.crop(crop).save(directory / f"{name}-overlay.png")
    extracted = Image.new("RGB", SIZE, "#757575")
    extracted.paste(source, mask=masks["body"])
    extracted.crop(crop).save(directory / "body-isolated.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()

    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error("Source must be the original R115/03 with the expected SHA-256.")
    with Image.open(args.source) as source:
        if source.size != SIZE:
            parser.error(f"Expected a source image of {SIZE}.")
        masks = make_masks()
        args.output.mkdir(parents=True, exist_ok=True)
        for name, mask in masks.items():
            mask.save(args.output / f"{name}.png", optimize=True)
        if args.audit:
            write_audit(source.convert("RGB"), masks, args.audit)


if __name__ == "__main__":
    main()
