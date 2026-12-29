"""Render part-local Gaussian primitives from camera and scene-state documents."""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Splat:
    world: np.ndarray
    sigma_m: float
    color: np.ndarray
    opacity: float


def _rotation(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=float)
    if not np.isclose(w * w + x * x + y * y + z * z, 1, atol=1e-5):
        raise ValueError("rotation quaternion must be unit length")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def project(points, camera):
    """Positive z is visible. Pixel y grows down from the top-left pixel center."""
    matrix = np.asarray(camera["world_to_camera"])
    local = np.asarray(points, dtype=float) @ matrix[:, :3].T + matrix[:, 3]
    depth = local[:, 2]
    uvw = local @ np.asarray(camera["intrinsics_px"]).T
    # Clip at the near plane later. The denominator guard keeps projection finite.
    pixels = uvw[:, :2] / np.maximum(depth[:, None], 0.1)
    return pixels, depth


def _vehicle_splats(instance, damage, materials, light):
    """Procedural vehicle with labelled roof, left door and four wheel supports."""
    rotation = _rotation(instance["rotation_wxyz"])
    translation = np.asarray(instance["position_m"])
    paint = np.asarray(materials[instance["id"]])
    glass = [0.15, 0.26, 0.35]
    splats = []

    def add(local, sigma, rgb, normal, opacity=0.9):
        diffuse = 0.74 + 0.26 * max(0.0, float((rotation @ normal) @ light))
        splats.append(
            Splat(
                translation + rotation @ local,
                sigma,
                np.asarray(rgb) * diffuse,
                opacity,
            )
        )

    for x in np.linspace(-1.85, 1.85, 15):
        for y in (-0.84, 0.84):
            inset = damage.get("door-left", 0.0) if y > 0 and abs(x) < 0.9 else 0.0
            add([x, y - inset, -0.04], 0.22, paint, [0, np.sign(y), 0])
        for y in np.linspace(-0.74, 0.74, 7):
            add([x, y, 0.19], 0.19, paint, [0, 0, 1])
            add([x, y, -0.24], 0.17, [0.27, 0.29, 0.31], [0, 0, -1])
    for x in np.linspace(-1.08, 0.68, 9):
        for y in np.linspace(-0.56, 0.56, 6):
            end = "front" if x > -0.2 else "rear"
            side = "left" if y > 0 else "right"
            roof_inset = damage.get(f"roof-{end}-{side}", 0.0)
            roof_height = 0.76 - roof_inset - 0.24 * (abs(x + 0.2) / 0.88) ** 3
            add([x, y, roof_height], 0.16, paint, [0, 0, 1])
        for y in (-0.57, 0.57):
            add([x, y, 0.49], 0.15, glass, [0, np.sign(y), 0])
    for wheel_x, wheel_y, angle in zip(
        [1.47, 1.47, -1.23, -1.23],
        [0.89, -0.89, 0.89, -0.89],
        instance["wheel_phase_rad"],
    ):
        for phi in np.linspace(0, 2 * np.pi, 13, endpoint=False):
            add(
                [wheel_x + 0.23 * np.cos(phi), wheel_y, -0.27 + 0.23 * np.sin(phi)],
                0.13,
                [0.055, 0.063, 0.074],
                [0, np.sign(wheel_y), 0],
            )
        for phi in angle + np.arange(5) * 2 * np.pi / 5:
            add(
                [
                    wheel_x + 0.12 * np.cos(phi),
                    wheel_y * 1.06,
                    -0.27 + 0.12 * np.sin(phi),
                ],
                0.076,
                [0.69, 0.74, 0.77],
                [0, np.sign(wheel_y), 0],
            )
    return splats


def _background(camera, center_x):
    base = Image.new("RGB", (camera["width"], camera["height"]), (31, 40, 48))
    draw = ImageDraw.Draw(base)
    x0 = int(center_x // 6) * 6
    for x in range(x0 - 6, x0 + 42, 3):
        points, z = project([[x, y, 0] for y in (-3.6, 0, 3.6, 6.9)], camera)
        for first, last in ((0, 2), (2, 3)):
            if min(z[first], z[last]) > 0.2:
                draw.line(
                    [tuple(points[first]), tuple(points[last])], fill=(50, 64, 74)
                )
    for y, color in ((-3.6, (75, 89, 99)), (0, (89, 96, 106)), (3.6, (75, 89, 99))):
        p, z = project([[x0 - 6, y, 0], [x0 + 39, y, 0]], camera)
        if min(z) > 0.2:
            draw.line([tuple(p[0]), tuple(p[1])], fill=color, width=2)
    srgb = np.asarray(base, dtype=np.float32) / 255
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def rasterize(scene, camera, materials, light):
    """Composite isotropic screen-space splats far-to-near, with a framing receipt."""
    width, height = camera["width"], camera["height"]
    light = np.asarray(light, dtype=float)
    if not np.isclose(np.linalg.norm(light), 1, atol=1e-5):
        raise ValueError("light direction must be unit length")
    canvas = _background(camera, scene["instances"][0]["position_m"][0])
    focal_x = camera["intrinsics_px"][0][0]
    focal_y = camera["intrinsics_px"][1][1]
    damage = {item["instance_id"]: item["permanent_m"] for item in scene["damage"]}
    splats, receipts = [], {}
    for car in scene["instances"]:
        grains = _vehicle_splats(car, damage.get(car["id"], {}), materials, light)
        pixels, depths = project([grain.world for grain in grains], camera)
        inside = (
            (depths > 0.1)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        receipts[car["id"]] = float(inside.mean())
        splats.extend(
            (depth, uv, grain)
            for depth, uv, grain in zip(depths, pixels, grains)
            if depth > 0.1
        )

    for depth, (u, v), grain in sorted(splats, key=lambda entry: -entry[0]):
        sigma_x = max(0.5, focal_x * grain.sigma_m / depth)
        sigma_y = max(0.5, focal_y * grain.sigma_m / depth)
        radius_x, radius_y = 2.35 * sigma_x, 2.35 * sigma_y
        x0, x1 = (
            max(0, int(np.floor(u - radius_x))),
            min(width, int(np.ceil(u + radius_x)) + 1),
        )
        y0, y1 = (
            max(0, int(np.floor(v - radius_y))),
            min(height, int(np.ceil(v + radius_y)) + 1),
        )
        if x0 >= x1 or y0 >= y1:
            continue
        dx = (np.arange(x0, x1) - u) / sigma_x
        dy = (np.arange(y0, y1) - v) / sigma_y
        alpha = grain.opacity * np.exp(-0.5 * (dy[:, None] ** 2 + dx[None, :] ** 2))
        zone = canvas[y0:y1, x0:x1]
        zone += alpha[:, :, None] * (grain.color - zone)
    srgb = np.where(
        canvas <= 0.0031308, canvas * 12.92, 1.055 * canvas ** (1 / 2.4) - 0.055
    )
    image = np.uint8(np.clip(srgb * 255 + 0.5, 0, 255))
    return image, receipts


def render_video(states, cameras, materials, light, fps, output):
    """Encode a silent H.264 proxy and retain per-frame geometric coverage."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg with libx264 is required to encode MP4")
    if not cameras or len(states) != len(cameras) or fps <= 0:
        raise ValueError("state and camera counts must match at positive fps")
    width, height = cameras[0]["width"], cameras[0]["height"]
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError("yuv420p dimensions must be positive and even")
    command = [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output / ".preview.mp4"),
    ]
    receipts = []
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for index, (state, camera) in enumerate(zip(states, cameras)):
                    if (
                        camera["frame"] != index
                        or (camera["width"], camera["height"]) != (width, height)
                        or abs(state["t_s"] - camera["t_s"]) > 1e-9
                    ):
                        raise ValueError(f"unaligned scene and camera at frame {index}")
                    image, coverage = rasterize(state, camera, materials, light)
                    encoder.stdin.write(image.tobytes())
                    receipts.append({"frame": index, "coverage": coverage})
                    if index == len(cameras) * 3 // 5:
                        Image.fromarray(image).save(output / ".still.png")
            finally:
                try:
                    encoder.stdin.close()
                except BrokenPipeError as exc:
                    raise RuntimeError("FFmpeg could not encode preview") from exc
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode preview")
        (output / ".preview.mp4").replace(output / "preview.mp4")
        (output / ".still.png").replace(output / "still.png")
    finally:
        for temp in (".preview.mp4", ".still.png"):
            (output / temp).unlink(missing_ok=True)
    return receipts


def run(data, out):
    materials = {
        item["instance_id"]: item["base_rgb_linear"] for item in data["materials"]
    }
    receipt = render_video(
        data["states"],
        data["cameras"],
        materials,
        data["lighting"]["direction_world"],
        data["fps"],
        out,
    )
    return {
        "backend": "cpu-procedural-gaussian",
        "video": "preview.mp4",
        "still": "still.png",
        "coverage": receipt,
    }
