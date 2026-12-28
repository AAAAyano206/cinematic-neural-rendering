"""Check the distributed Artec Car OBJ and PBR texture archive on CPU."""

import argparse
from array import array
import hashlib
import json
import warnings
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read_mesh(member):
    positions = array("f")
    counts = dict.fromkeys(("v", "vt", "vn", "f"), 0)
    index_min = np.full(3, np.iinfo(np.int64).max, dtype=np.int64)
    index_max = np.zeros(3, dtype=np.int64)
    materials = set()
    material_libraries = set()
    digest = hashlib.sha256()
    repeated_faces = 0
    for line in member:
        digest.update(line)
        kind, _, payload = line.partition(b" ")
        if kind == b"v":
            row = tuple(map(float, payload.split()))
            if len(row) != 3:
                raise ValueError("Expected exactly three position coordinates")
            positions.extend(row)
            counts["v"] += 1
        elif kind in (b"vt", b"vn"):
            counts[kind.decode()] += 1
        elif kind == b"f":
            indices = [tuple(map(int, item.split(b"/"))) for item in payload.split()]
            if len(indices) != 3 or any(len(item) != 3 for item in indices):
                raise ValueError("Expected triangular position/UV/normal indices")
            repeated_faces += len({index[0] for index in indices}) != 3
            for triple in indices:
                for column, value in enumerate(triple):
                    if value < index_min[column]:
                        index_min[column] = value
                    if value > index_max[column]:
                        index_max[column] = value
            counts["f"] += 1
        elif kind == b"usemtl":
            materials.add(payload.strip().decode("ascii"))
        elif kind == b"mtllib":
            material_libraries.add(payload.strip().decode("ascii"))

    points = np.frombuffer(positions, dtype=np.float32).reshape(-1, 3)
    if not len(points) or not counts["f"] or not np.isfinite(points).all():
        raise ValueError("Mesh lacks usable positions or faces")
    limits = np.array([counts["v"], counts["vt"], counts["vn"]])
    if np.any(index_min < 1) or np.any(index_max > limits):
        raise ValueError("OBJ indices are outside the attributes in the archive")
    return points, {
        "sha256": digest.hexdigest(),
        "counts": counts,
        "index_min": index_min.tolist(),
        "index_max": index_max.tolist(),
        "faces_with_repeated_position_index": repeated_faces,
        "materials": sorted(materials),
        "material_libraries": sorted(material_libraries),
    }


def elevation(points, edges):
    """Summarize observed vertex columns, retaining empty columns as NaN."""
    width = len(edges[1]) - 1
    depth = len(edges[0]) - 1
    bound = np.array([depth, width]) - 1
    indices = np.column_stack(
        [np.searchsorted(edge, points[:, axis], side="right") - 1
         for axis, edge in enumerate(edges)]
    )
    indices = np.minimum(np.maximum(indices, 0), bound)
    cells = indices[:, 0] * width + indices[:, 1]
    count = np.bincount(cells, minlength=depth * width)
    low = np.full(count.size, np.inf)
    high = np.full(count.size, -np.inf)
    np.minimum.at(low, cells, points[:, 2])
    np.maximum.at(high, cells, points[:, 2])
    low[count == 0] = np.nan
    high[count == 0] = np.nan
    return low.reshape(depth, width), high.reshape(depth, width)


def summarize(points, axes, signs):
    raw_min = points.min(axis=0)
    raw_max = points.max(axis=0)
    # The asset does not declare a length unit. Convert display units only.
    car = points[:, axes].astype(np.float64) * signs
    upper = car[car[:, 2] > np.quantile(car[:, 2], 0.50), :2]
    _, basis = np.linalg.eigh(np.cov(upper.T))
    major = basis[:, -1].copy()
    if major[0] < 0:
        major *= -1
    orientation = np.stack((major, [-major[1], major[0]]), axis=1)
    car[:, :2] = car[:, :2] @ orientation
    car[:, :2] -= (car[:, :2].min(axis=0) + car[:, :2].max(axis=0)) / 2
    car[:, 2] -= car[:, 2].min()
    car /= 1000
    step = 0.05
    edges = tuple(
        np.arange(np.floor(car[:, axis].min() / step),
                  np.ceil(car[:, axis].max() / step) + 1) * step
        for axis in range(2)
    )
    low, high = elevation(car, edges)
    center_x, center_y = ((edge[:-1] + edge[1:]) / 2 for edge in edges)
    middle = (abs(center_x[:, None]) < 1.0) & (abs(center_y[None, :]) < 0.45)
    median_band = car[(abs(car[:, 0]) < 1.0) & (abs(car[:, 1]) < 0.45), 2]
    bands = np.arange(0, np.ceil(car[:, 2].max() / 0.10) + 1) * 0.10
    counts, _ = np.histogram(median_band, bins=bands)
    present = np.isfinite(low[middle])
    return car, edges, low, high, {
        "obj_axes_before_horizontal_pca": [int(axis) for axis in axes],
        "horizontal_pca_columns": orientation.tolist(),
        "axis_signs": signs.tolist(),
        "extent_native_units": (raw_max - raw_min).tolist(),
        "bounds_native_units": [raw_min.tolist(), raw_max.tolist()],
        "oriented_extent_display": np.ptp(car, axis=0).tolist(),
        "display_units_per_obj_unit": 0.001,
        "display_horizontal_grid_step": step,
        "center_region_half_extent_display": [1.0, 0.45],
        "center_column_count": int(middle.sum()),
        "center_columns_with_vertices": int(present.sum()),
        "center_columns_with_lowest_vertex_below_0_30_display": int(
            np.count_nonzero(low[middle] < 0.30)),
        "center_height_bin_edges_display": bands.round(6).tolist(),
        "center_vertex_histogram": counts.tolist(),
        "center_height_gap_columns_at_least_0_45_display": int(
            np.count_nonzero((high - low)[middle] >= 0.45)),
    }


def plot_geometry(output, car, edges, low, high, spatial):
    fig, grid = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    extent = (*edges[0][[0, -1]], *edges[1][[0, -1]])
    for ax, height, title in (
        (grid[0, 0], low, "A  Lowest observed vertex"),
        (grid[0, 1], high, "B  Highest observed vertex"),
    ):
        image = ax.imshow(height.T, origin="lower", extent=extent, cmap="viridis",
                          vmin=0, vmax=car[:, 2].max(), interpolation="nearest")
        ax.add_patch(plt.Rectangle((-1, -0.45), 2, 0.9, fill=False,
                                   linestyle="--", edgecolor="#e77b54", linewidth=1.5))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Length (OBJ units × 0.001)")
        ax.set_ylabel("Width")
        fig.colorbar(image, ax=ax, shrink=0.74, label="Height")
    mid = car[np.abs(car[:, 1]) < 0.12]
    ax = grid[1, 0]
    ax.hist2d(mid[:, 0], mid[:, 2], bins=(180, 62), cmap="magma_r", cmin=1,
              norm="log")
    ax.set_title("C  Near-center longitudinal slice", loc="left")
    ax.set_xlabel("Length (OBJ units × 0.001)")
    ax.set_ylabel("Height")
    ax.set_aspect("equal")
    ax = grid[1, 1]
    ax.stairs(spatial["center_vertex_histogram"], spatial["center_height_bin_edges_display"],
              fill=True, color="#18766d")
    ax.set_title("D  Vertex heights inside the dashed rectangle", loc="left")
    ax.set_xlabel("Height (OBJ units × 0.001)")
    ax.set_ylabel("Vertices")
    fig.suptitle("Artec Car — geometry coverage from the distributed OBJ", fontsize=15,
                 fontweight="bold")
    fig.savefig(output, dpi=145)
    plt.close(fig)


def depth_view(points, azimuth, elevation_degrees):
    """Orthographic vertex depth and a slope-derived shade, with gaps preserved."""
    azimuth, tilt = np.deg2rad([azimuth, elevation_degrees])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    toward_eye = np.array([np.cos(tilt) * np.cos(azimuth),
                           np.cos(tilt) * np.sin(azimuth), np.sin(tilt)])
    up = np.cross(toward_eye, right)
    screen = points @ np.stack((right, up), axis=1)
    depth = points @ toward_eye
    screen -= screen.min(axis=0)
    pixels_per_unit = 860 / np.ptp(screen, axis=0).max()
    xy = (screen * pixels_per_unit).astype(int) + 2
    width, height = xy.max(axis=0) + 3
    visible = np.full((height, width), -np.inf)
    np.maximum.at(visible, (xy[:, 1], xy[:, 0]), depth)
    valid = np.isfinite(visible)
    samples = np.where(valid, visible, 0)

    def slope(axis):
        next_pixel = np.roll(samples, -1, axis)
        previous_pixel = np.roll(samples, 1, axis)
        upper = np.where(np.roll(valid, -1, axis), next_pixel, samples)
        lower = np.where(np.roll(valid, 1, axis), previous_pixel, samples)
        return (upper - lower) * (pixels_per_unit / 2)

    dx, dy = slope(1), slope(0)
    shade = (0.76 + dx * 0.35 - dy * 0.55) / np.sqrt(1 + dx ** 2 + dy ** 2)
    shade = np.clip(0.46 + shade * 0.50, 0.16, 0.98)
    return np.where(valid, shade, np.nan)


def plot_views(output, points):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    for ax, (azimuth, tilt, title) in zip(axes.flat, (
        (-90, 90, "Above · cockpit and surrounding body"),
        (-123, 51, "Oblique above · cockpit and running gear"),
        (-90, -90, "Below · visible underside"),
        (62, -35, "Oblique below · underside and wheels"),
    )):
        ax.set_facecolor("#edf2f5")
        ax.imshow(depth_view(points, azimuth, tilt), cmap="gray", vmin=0, vmax=1,
                  origin="lower", interpolation="nearest")
        ax.set_title(title, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("Artec Car — four orthographic views of one mesh", fontsize=15,
                 fontweight="bold")
    fig.supxlabel("Vertex depth shaded by local slope · Car by Artec 3D · CC BY 3.0 / 4.0",
                  fontsize=9)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--axes", default="0,1,2", help="OBJ axes for horizontal,horizontal,height")
    parser.add_argument("--signs", default="1,1,1", help="Signs for length,width,height")
    args = parser.parse_args()
    axes = tuple(map(int, args.axes.split(",")))
    signs = np.array(list(map(int, args.signs.split(","))))
    if sorted(axes) != [0, 1, 2] or signs.shape != (3,) or not np.isin(signs, (-1, 1)).all():
        parser.error("axes must permute 0,1,2 and signs must be three values of ±1")
    args.output.mkdir(parents=True, exist_ok=True)
    textures = []
    with args.archive.open("rb") as archive:
        archive_hash = hashlib.file_digest(archive, "sha256").hexdigest()
    with ZipFile(args.archive) as archive:
        with archive.open("car/FIN_CAR.obj") as member:
            points, mesh = read_mesh(member)
        license_hash = hashlib.sha256(archive.read("car/license.txt")).hexdigest()
        for info in archive.infolist():
            if not info.filename.endswith(".png"):
                continue
            with archive.open(info) as member:
                # These are known large publisher assets; verify PNG chunks without full pixels.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                    with Image.open(member) as image:
                        record = {"member": info.filename, "mode": image.mode,
                                  "shape_wh": list(image.size)}
                        image.verify()
                while member.read(1024 * 1024):
                    pass
            textures.append(record)
        missing_libraries = [
            lib for lib in mesh["material_libraries"] if f"car/{lib}" not in archive.namelist()
        ]
    car, edges, low, high, spatial = summarize(points, axes, signs)
    result = {
        "archive_bytes": args.archive.stat().st_size,
        "archive_sha256": archive_hash,
        "license_member_sha256": license_hash,
        "mesh": mesh,
        "missing_material_libraries": missing_libraries,
        "textures_png_and_zip_checked": textures,
        "spatial": spatial,
    }
    (args.output / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_geometry(args.output / "geometry-review.png", car, edges, low, high, spatial)
    plot_views(args.output / "geometry-views.png", car)


if __name__ == "__main__":
    main()
