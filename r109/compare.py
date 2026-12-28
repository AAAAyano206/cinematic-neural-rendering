"""Build full-frame and native-pixel ablation boards from existing R109 renders."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROWS = {
    "six.jpg": ("final",),
    "compare.jpg": ("base", "final", "off-reflection", "off-transmission", "off-paint"),
    "failures.jpg": ("final", "rotate-reflection", "wrong-seat"),
}
TITLE = {
    "base": "R106f", "final": "R109", "off-reflection": "No glass reflection",
    "off-transmission": "No cabin transmission", "off-paint": "No paint correction",
    "rotate-reflection": "180 degree probe", "wrong-seat": "Opposite steering side",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("renders", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    regions = json.loads((HERE / "regions.json").read_text())
    font = ImageFont.load_default()
    for name, groups in ROWS.items():
        full = name == "six.jpg"
        width, height, columns = (400, 300, 3) if full else (468, 168, len(groups))
        gutter = 7
        rows = 2 if full else 6
        board = Image.new("RGB", ((width + gutter) * columns + gutter,
                                  (height + 29) * rows + gutter), "#171c22")
        draw = ImageDraw.Draw(board)
        for index, (key, spec) in enumerate(regions.items()):
            for j, group in enumerate(groups):
                col = index % columns if full else j
                row = index // columns if full else index
                x, y = (width + gutter) * col + gutter, (height + 29) * row + gutter
                path = args.baseline / f"shared-{key}.png" if group == "base" else (
                    args.renders / group / f"{key}.png")
                with Image.open(path) as frame:
                    tile = frame.resize((width, height), Image.Resampling.LANCZOS) if full else (
                        frame.crop(spec["crop"]))
                draw.text((x, y), f"{key}   {TITLE[group]}", font=font, fill="#e4edf4")
                board.paste(tile, (x, y + 19))
        board.save(args.output / name, quality=94, subsampling=0)


if __name__ == "__main__":
    main()
