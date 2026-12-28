"""Photometric and replay contracts for RGB volume color twists."""

import json
from io import StringIO

import numpy as np
import pytest
import torch

import albumentations as A

# X-Rite ColorChecker Classic, D65 sRGB reference levels, in chart order.
# https://www.tavija.si/media/pdf/ColorData-1p_EN.pdf
_CHART = np.array(
    [
        [115, 82, 68],
        [194, 150, 130],
        [98, 122, 157],
        [87, 108, 67],
        [133, 128, 177],
        [103, 189, 170],
        [214, 126, 44],
        [80, 91, 166],
        [193, 90, 99],
        [94, 60, 108],
        [157, 188, 64],
        [224, 163, 46],
        [56, 61, 150],
        [70, 148, 73],
        [175, 54, 60],
        [231, 199, 31],
        [187, 86, 149],
        [8, 133, 161],
        [243, 243, 242],
        [200, 200, 200],
        [160, 160, 160],
        [122, 122, 121],
        [85, 85, 85],
        [52, 52, 52],
    ],
    dtype=np.uint8,
).reshape(1, 4, 6, 3)


def _fixed(hue=0, saturation=1, brightness=1, contrast=1):
    return A.RandomColorTwist3D(
        hue_range=(hue, hue),
        saturation_range=(saturation, saturation),
        brightness_range=(brightness, brightness),
        contrast_range=(contrast, contrast),
        p=1,
    )


def _reference(rgb, hue, saturation, brightness, contrast):
    """Explicit float64 component operations, without a fused RGB matrix."""
    basis = np.array([[0.299, 0.587, 0.114], [0.595716, -0.274453, -0.321263], [0.211456, -0.522591, 0.311135]])
    luma, in_phase, quadrature = basis @ rgb.reshape(-1, 3).T
    chroma = (in_phase + 1j * quadrature) * saturation * np.exp(-1j * np.deg2rad(hue))
    rotated = np.linalg.solve(basis, np.stack((luma, chroma.real, chroma.imag))).T.reshape(rgb.shape)
    return brightness * ((rotated - 0.5) * contrast + 0.5)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("hue", [0, 360, -360])
def test_identity_is_exact_on_readonly_views(dtype, hue):
    source = _CHART if dtype == np.uint8 else (_CHART / 255).astype(dtype)
    volume = source[:, ::-1, ::2]
    volume.setflags(write=False)
    result = A.Compose([_fixed(hue=hue)])(volume=volume)
    np.testing.assert_array_equal(result["volume"], volume, strict=True)


@pytest.mark.parametrize("hue", [0, 120, 240, 360])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_rotated_primaries_preserve_rgb_order(hue, dtype):
    rgb = np.eye(3).reshape(1, 1, 3, 3)
    expected = _reference(rgb, hue, 1, 1, 1).clip(0, 1)
    scale = 255 if dtype == np.uint8 else 1
    result = A.Compose([_fixed(hue=hue)])(volume=(rgb * scale).astype(dtype))["volume"]
    np.testing.assert_allclose(result, expected * scale, atol=1 if scale == 255 else 2e-7, rtol=0)
    if hue in (120, 240):
        # YIQ rotation preserves luma before gamut clipping. Pure red turns green, then blue.
        assert result[0, 0, 0].argmax() == hue // 120


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize(("hue", "saturation"), [(-71, 0), (120, 1), (240, 1.75)])
def test_hue_and_saturation_preserve_neutral_ramp(dtype, hue, saturation):
    gray = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(1, 16, 16, 3)
    volume = gray if dtype == np.uint8 else (gray / 255).astype(dtype)
    actual = A.Compose([_fixed(hue, saturation)])(volume=volume)["volume"]
    np.testing.assert_allclose(actual, volume, atol=3e-7, rtol=0)


def test_only_final_color_is_clipped():
    volume = np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3)
    raw = _reference(volume, 120, 1.5, 1, 1)
    assert raw.min() < 0 and raw.max() > 1
    actual = A.Compose([_fixed(120, 1.5, 0.8, 0.25)])(volume=volume)["volume"]
    expected = (0.8 * ((raw - 0.5) * 0.25 + 0.5)).clip(0, 1)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_same_draw_for_odd_slices_batch_and_aliases(dtype, as_tensor):
    plane = np.random.default_rng(137).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    if dtype != np.uint8:
        plane = (plane / 255).astype(dtype)
    source = np.stack([plane] * 7)
    volume = source[:, :, ::-1]
    batch = np.stack([volume, volume])
    original = batch.copy()
    mask = np.ones(source.shape[:-1], np.uint8)
    if as_tensor:
        volume = torch.from_numpy(volume.copy()).movedim(-1, 0).contiguous()
        batch = torch.from_numpy(batch).movedim(-1, 1).contiguous()
    else:
        volume.setflags(write=False)
        batch.setflags(write=False)
    pipe = A.Compose([A.RandomColorTwist3D(p=1)], additional_targets={"other": "volume"}, seed=137, strict=True)
    result = pipe(volume=volume, other=volume, volumes=batch, mask3d=mask)
    output, outputs = result["volume"], result["volumes"]
    if as_tensor:
        torch.testing.assert_close(result["other"], output, rtol=0, atol=0)
        output = output.movedim(0, -1).numpy()
        outputs = outputs.movedim(1, -1).numpy()
        batch = batch.movedim(1, -1).numpy()
    else:
        np.testing.assert_array_equal(result["other"], output)
    assert not np.array_equal(output, original[0])
    np.testing.assert_array_equal(output, np.broadcast_to(output[0], output.shape), strict=True)
    np.testing.assert_array_equal(outputs, np.broadcast_to(output, original.shape), strict=True)
    np.testing.assert_array_equal(batch, original, strict=True)
    np.testing.assert_array_equal(result["mask3d"], mask, strict=True)


@pytest.mark.parametrize("target", ["volume", "volumes"])
@pytest.mark.parametrize("channels", [None, 1, 2, 4, 5])
@pytest.mark.parametrize("direct", [True, False])
def test_rgb_is_required_even_for_identity(target, channels, direct):
    shape = (2, 4, 3) if channels is None else (2, 4, 3, channels)
    value = np.zeros(shape if target == "volume" else (2, *shape), np.uint8)
    transform = _fixed() if direct else A.Compose([_fixed()])
    with pytest.raises(ValueError, match="RGB volume with 3 channels"):
        transform(**{target: value})


@pytest.mark.parametrize("shape", [(0, 4, 6, 3), (1, 0, 6, 3), (0, 1, 4, 6, 3)])
def test_empty_rgb_targets_preserve_dtype_and_shape(shape):
    target = "volume" if len(shape) == 4 else "volumes"
    value = np.empty(shape, np.float32)
    result = A.Compose([A.RandomColorTwist3D(p=1)])(**{target: value})
    np.testing.assert_array_equal(result[target], value, strict=True)


@pytest.mark.parametrize("name", ["hue_range", "saturation_range", "brightness_range", "contrast_range"])
@pytest.mark.parametrize("bounds", [(2, 1), (0, float("inf")), (float("nan"), 1), (0, 1, 2)])
def test_rejects_invalid_ranges_at_construction(name, bounds):
    with pytest.raises(ValueError, match=name):
        A.RandomColorTwist3D(**{name: bounds})


@pytest.mark.parametrize(
    ("name", "bounds"),
    [
        ("hue_range", (-361, 0)),
        ("hue_range", (0, 361)),
        ("saturation_range", (-1, 1)),
        ("brightness_range", (-0.1, 1)),
        ("contrast_range", (-1, 0)),
        ("contrast_range", (0, 129)),
        ("p", 1.1),
    ],
)
def test_rejects_out_of_bounds_settings(name, bounds):
    with pytest.raises(ValueError, match=name):
        A.RandomColorTwist3D(**{name: bounds})


def test_replay_json_yaml_and_mixed_scales():
    pipe = A.ReplayCompose([A.RandomColorTwist3D(p=1)], seed=137, additional_targets={"unit": "volume"})
    stream = StringIO()
    A.save(pipe, stream, data_format="yaml")
    stream.seek(0)
    data = {"volume": _CHART.copy(), "unit": _CHART.astype(np.float32) / 255}
    first = pipe(**data)
    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(first["replay"]), allow_nan=False))
    for result in (
        A.ReplayCompose.replay(record, **data),
        A.from_dict(A.to_dict(pipe))(**data),
        A.load(stream, data_format="yaml")(**data),
    ):
        for key in data:
            np.testing.assert_array_equal(result[key], first[key], strict=True)
    np.testing.assert_allclose(first["unit"] * 255, first["volume"], atol=1, rtol=0)


def test_colorchecker_sampled_distribution_and_clipping():
    pipe = A.Compose([A.RandomColorTwist3D(p=1)], save_applied_params=True, seed=137)
    rgb = _CHART.astype(np.float32) / 255
    actual, expected, draws = [], [], []
    for _ in range(64):
        result = pipe(volume=rgb)
        config = result["applied_transforms"][0][1]
        params = [config[name + "_range"][0] for name in ("hue", "saturation", "brightness", "contrast")]
        draws.append(params)
        actual.append(result["volume"])
        expected.append(_reference(rgb, *params).clip(0, 1))
    means = np.mean(draws, axis=0)
    assert abs(means[0]) < 7
    np.testing.assert_allclose(means[1:], 1, atol=0.06, rtol=0)
    np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=0)
    colors = np.stack(actual)
    clipped = np.mean((colors == 0) | (colors == 1), axis=(1, 2, 3, 4))
    assert clipped.min() == 0 and 0.01 < clipped.mean() < 0.2
    assert np.std(np.mean(np.abs(colors - rgb), axis=(1, 2, 3, 4))) > 0.01
