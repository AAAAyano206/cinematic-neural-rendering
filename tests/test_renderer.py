import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from cinematic_neural_rendering import api


@pytest.fixture
def sample():
    path = Path(__file__).parents[1] / "examples/input.json"
    return json.loads(path.read_text())


def test_projection_and_raster(sample):
    camera = sample["cameras"][0]
    pixel, z = api.project([[2, 0, 0.8]], camera)
    np.testing.assert_allclose(pixel, [[159.5, 89.5]])
    np.testing.assert_allclose(z, [10])
    rgb, coverage = api.rasterize(
        sample["states"][0],
        camera,
        {"car-a": [0.6, 0.2, 0.2]},
        sample["lighting"]["direction_world"],
    )
    assert rgb.shape == (180, 320, 3) and coverage == {"car-a": 1.0}
    assert rgb[:, :, 0].max() > 90


def test_real_encode(sample, tmp_path):
    result = api.run(sample, tmp_path)
    assert len(result["coverage"]) == 12
    frame_count = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(tmp_path / result["video"]),
        ],
        text=True,
    )
    assert frame_count.strip() == "12"
    assert (tmp_path / result["still"]).stat().st_size > 1000
