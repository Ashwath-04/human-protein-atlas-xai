import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from training.constants import CHANNELS, NUM_CLASSES
from training.dataset import HPADataset, available_ids, parse_labels, read_labels, to_multi_hot
from training.preprocess import (ChannelValidationError, load_channel, load_channel_set, load_packed,
                                 load_sample, normalize, resize, rgb_to_four_channel)
from tests.conftest import png_bytes

# ------------------------------------------------------------- labels


def test_parse_labels_sorts_and_dedups():
    assert parse_labels("16 0 25 0") == [0, 16, 25]


@pytest.mark.parametrize("bad", ["", "  ", "28", "-1", None])
def test_parse_labels_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_labels(bad)


def test_multi_hot():
    y = to_multi_hot([0, 27])
    assert y.shape == (NUM_CLASSES,) and y.sum() == 2 and y[0] == 1 and y[27] == 1


def test_read_labels(tmp_path):
    p = tmp_path / "train.csv"
    pd.DataFrame({"Id": ["a", "b", "b"], "Target": ["0 5", "27", "27"]}).to_csv(p, index=False)
    df, y = read_labels(p)
    assert list(df["Id"]) == ["a", "b"]  # duplicate id dropped
    assert y.shape == (2, NUM_CLASSES)
    assert y[0, [0, 5]].tolist() == [1, 1] and y[1, 27] == 1


# ---------------------------------------------------------- 4 channels


def test_load_sample_channel_order(sample_dir, channel_arrays):
    img = load_sample(sample_dir, "abc-123")
    assert img.shape == (96, 96, 4) and img.dtype == np.uint8
    for i, c in enumerate(CHANNELS):
        np.testing.assert_array_equal(img[..., i], channel_arrays[c])


def test_available_ids_requires_all_four(sample_dir):
    (sample_dir / "abc-123_yellow.png").unlink()
    Image.new("L", (40, 40)).save(sample_dir / "full_red.png")
    for c in CHANNELS[1:]:
        Image.new("L", (40, 40)).save(sample_dir / f"full_{c}.png")
    assert available_ids(sample_dir) == {"full"}


def test_missing_channel_rejected(channel_pngs):
    del channel_pngs["yellow"]
    with pytest.raises(ChannelValidationError, match="yellow"):
        load_channel_set(channel_pngs)


def test_mismatched_sizes_rejected(channel_pngs):
    channel_pngs["blue"] = png_bytes(np.zeros((64, 64), np.uint8))
    with pytest.raises(ChannelValidationError, match="same size|one size"):
        load_channel_set(channel_pngs)


def test_corrupt_file_rejected(channel_pngs):
    channel_pngs["red"] = b"not an image"
    with pytest.raises(ChannelValidationError, match="decode"):
        load_channel_set(channel_pngs)


def test_sixteen_bit_and_rgb_channels_are_reduced_to_uint8():
    arr16 = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 10)
    assert load_channel(png_bytes(arr16)).max() == 255
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[..., 1] = 200  # green-tinted single-channel export
    assert load_channel(png_bytes(rgb)).max() == 200


def test_packed_npy_both_layouts(rng):
    hwc = rng.integers(0, 255, (50, 50, 4), dtype=np.uint8)
    import io
    for arr in (hwc, hwc.transpose(2, 0, 1)):
        buf = io.BytesIO()
        np.save(buf, arr)
        np.testing.assert_array_equal(load_packed(buf.getvalue(), "x.npy"), hwc)


def test_rgb_demo_mode_approximates_yellow():
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[..., 0], rgb[..., 1] = 200, 120
    img = rgb_to_four_channel(png_bytes(rgb))
    assert img.shape == (40, 40, 4) and int(img[0, 0, 3]) == 120


def test_resize_and_normalize_shapes(rng):
    img = rng.integers(0, 255, (512, 512, 4), dtype=np.uint8)
    small = resize(img, 224)
    assert small.shape == (224, 224, 4)
    x = normalize(small, (0.5,) * 4, (0.25,) * 4)
    assert x.shape == (4, 224, 224) and x.dtype == np.float32
    assert x.min() >= -2.0 - 1e-5 and x.max() <= 2.0 + 1e-5


def test_dataset_item(sample_dir):
    ds = HPADataset(["abc-123"], to_multi_hot([3])[None], 64, image_dir=sample_dir,
                    augment_cfg={"flips_rot90": True, "random_resized_crop": [0.8, 1.0], "intensity_jitter": 0.1})
    x, y, i = ds[0]
    assert x.shape == (4, 64, 64) and x.dtype == torch.float32
    assert y.shape == (NUM_CLASSES,) and y[3] == 1 and i == 0
