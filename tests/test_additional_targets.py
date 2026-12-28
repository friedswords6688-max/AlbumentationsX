"""Tests for Compose additional target source requirements and routing."""

from __future__ import annotations

import json
from io import StringIO
from itertools import permutations
from typing import Any

import numpy as np
import pytest

import albumentations as A


@pytest.mark.parametrize(
    ("additional_targets", "data", "alias", "target"),
    [
        (
            {"image2": "image"},
            {"image2": np.zeros((4, 5, 3), dtype=np.uint8)},
            "image2",
            "image",
        ),
        (
            {"mask2": "mask"},
            {
                "image": np.zeros((4, 5, 3), dtype=np.uint8),
                "mask2": np.zeros((4, 5), dtype=np.uint8),
            },
            "mask2",
            "mask",
        ),
        (
            {"scan": "volume"},
            {"scan": np.zeros((3, 4, 5, 1), dtype=np.uint8)},
            "scan",
            "volume",
        ),
        (
            {"segmentation": "mask3d"},
            {"segmentation": np.zeros((3, 4, 5), dtype=np.uint8)},
            "segmentation",
            "mask3d",
        ),
    ],
)
def test_additional_target_requires_canonical_source(
    additional_targets: dict[str, str],
    data: dict[str, np.ndarray],
    alias: str,
    target: str,
) -> None:
    transform = A.Compose([A.NoOp(p=1.0)], additional_targets=additional_targets, strict=True)

    with pytest.raises(
        ValueError,
        match=rf"Additional target '{alias}' requires canonical target '{target}' to be present",
    ):
        transform(**data)


def test_unused_additional_target_does_not_require_its_source() -> None:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    transform = A.Compose([A.NoOp(p=1.0)], additional_targets={"image2": "image"}, strict=True)

    result = transform(image=image)

    assert result["image"] is image


def test_additional_image_is_transformed_with_its_canonical_source() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4, 1)
    image2 = np.arange(12, 24, dtype=np.uint8).reshape(3, 4, 1)
    transform = A.Compose([A.HorizontalFlip(p=1.0)], additional_targets={"image2": "image"})

    result = transform(image=image, image2=image2)

    np.testing.assert_array_equal(result["image"], image[:, ::-1])
    np.testing.assert_array_equal(result["image2"], image2[:, ::-1])


def test_grayscale_additional_image_restores_its_original_shape() -> None:
    image = np.zeros((3, 4, 1), dtype=np.uint8)
    image2 = np.arange(12, dtype=np.uint8).reshape(3, 4)
    transform = A.Compose([A.HorizontalFlip(p=1.0)], additional_targets={"image2": "image"})

    result = transform(image=image, image2=image2)

    assert result["image2"].shape == image2.shape
    np.testing.assert_array_equal(result["image2"], image2[:, ::-1])


def test_alias_name_can_mean_another_target_type_in_another_compose() -> None:
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    crop = A.Crop(x_min=0, y_min=0, x_max=50, y_max=20, p=1.0)
    boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
    points = np.array([[10, 5]], dtype=np.float32)
    with_boxes = A.Compose(
        [crop],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        additional_targets={"other": "bboxes"},
    )
    with_points = A.Compose(
        [A.Crop(x_min=0, y_min=0, x_max=50, y_max=20, p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xy"),
        additional_targets={"other": "keypoints"},
    )

    np.testing.assert_array_equal(with_boxes(image=image, bboxes=boxes, other=boxes)["other"], boxes)
    np.testing.assert_array_equal(with_points(image=image, keypoints=points, other=points)["other"], points)


def _target_state(node: A.BaseCompose | A.BasicTransform) -> tuple[Any, ...]:
    """Snapshot routing tables by value, including handlers and processor field order."""
    aliases = (node._target_declarations.copy(), node._additional_targets.copy())
    keys = node.available_keys.copy()
    if isinstance(node, A.BasicTransform):
        return aliases, keys, node._key2func.copy()
    processors = {
        name: (
            processor._target_declarations.copy(),
            processor._additional_targets.copy(),
            processor.data_fields.copy(),
        )
        for name, processor in node.processors.items()
    }
    return aliases, keys, processors, [_target_state(child) for child in node.transforms]


def _reject_conflict(node: A.BaseCompose | A.BasicTransform, targets: dict[str, str]) -> None:
    before = _target_state(node)
    with pytest.raises(ValueError) as exc:
        node.add_targets(targets)
    assert str(exc.value) == "Trying to overwrite existed additional targets. Key=extra Exists=image New value: mask"
    assert _target_state(node) == before


@pytest.mark.parametrize("compose", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("conflict_first", [False, True])
def test_add_targets_conflict_preserves_calls_and_replay(
    compose: type[A.Compose], strict: bool, conflict_first: bool
) -> None:
    def build() -> A.Compose:
        block = A.Compose([A.NoOp(p=1)], additional_targets={"extra": "image"})
        flip = A.HorizontalFlip(p=1)
        return compose([block, flip] if conflict_first else [flip, block], strict=strict, seed=137)

    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    extra = image.copy()
    original = image.copy()
    pipeline, control = build(), build()
    config = A.to_dict(pipeline)
    before = pipeline(image=image, extra=extra)
    _reject_conflict(pipeline, {"extra": "mask"})
    assert A.to_dict(pipeline) == config
    after = pipeline(image=image, extra=extra)
    restored = A.from_dict(A.to_dict(pipeline))
    for result in (before, after, restored(image=image, extra=extra), control(image=image, extra=extra)):
        np.testing.assert_array_equal(result["extra"], original, strict=True)
        np.testing.assert_array_equal(result["image"], original[:, ::-1], strict=True)

    if isinstance(pipeline, A.ReplayCompose):
        for record in (before["replay"], after["replay"]):
            transported = json.loads(json.dumps(A.ReplayCompose.to_json_ready(record), allow_nan=False))
            replayed = A.ReplayCompose.replay(record, image=image, extra=extra)
            traced = A.ReplayCompose.replay_with_trace(transported, image=image, extra=extra).data
            for result in (replayed, traced):
                np.testing.assert_array_equal(result["extra"], original, strict=True)
                np.testing.assert_array_equal(result["image"], original[:, ::-1], strict=True)

    for graph in (pipeline, control):
        graph.add_targets({"extra": "image"})
        np.testing.assert_array_equal(graph(image=image, extra=extra)["extra"], original[:, ::-1], strict=True)
    np.testing.assert_array_equal(image, original, strict=True)
    np.testing.assert_array_equal(extra, original, strict=True)


@pytest.mark.parametrize("owner", ["root", "nested", "leaf", "direct"])
@pytest.mark.parametrize("targets", [{"new": "image", "extra": "mask"}, {"extra": "mask", "new": "image"}])
def test_add_targets_conflict_rejects_whole_batch(owner: str, targets: dict[str, str]) -> None:
    leaf = A.HorizontalFlip(p=1)
    nested = A.Sequential([leaf], p=1)
    root = A.Compose([A.NoOp(p=1), nested])
    registered = {"root": root, "nested": nested, "leaf": leaf, "direct": leaf}[owner]
    registered.add_targets({"extra": "image"})
    caller = leaf if owner == "direct" else root
    _reject_conflict(caller, targets)
    caller.add_targets({"extra": "image", "new": "image"})
    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    result = caller(image=image, extra=image, new=image)
    for name in ("extra", "new"):
        np.testing.assert_array_equal(result[name], image[:, ::-1], strict=True)


def test_add_targets_conflict_preserves_earlier_bbox_processor() -> None:
    first = A.Compose([A.HorizontalFlip(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc"))
    last = A.Compose([A.NoOp(p=1)], additional_targets={"extra": "image"})
    root = A.Compose(
        [first, last], bbox_params=A.BboxParams(coord_format="pascal_voc"), additional_targets={"old": "bboxes"}
    )
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    boxes = np.array([[1, 1, 3, 3]], dtype=np.float32)
    _reject_conflict(root, {"other_boxes": "bboxes", "extra": "mask"})
    np.testing.assert_allclose(root(image=image, bboxes=boxes, old=boxes)["old"], [[5, 1, 7, 3]])

    for _ in range(2):
        root.add_targets({"other_boxes": "bboxes", "extra": "image"})
    for node in (root, first):
        assert node.processors["bboxes"].data_fields == ["bboxes", "old", "other_boxes"]
        assert "other_boxes" in node.available_keys
    result = root(image=image, bboxes=boxes, old=boxes, other_boxes=boxes)
    for name in ("bboxes", "old", "other_boxes"):
        np.testing.assert_allclose(result[name], [[5, 1, 7, 3]])


def test_add_targets_conflict_preserves_seeded_stream() -> None:
    def build() -> A.ReplayCompose:
        tail = A.Compose([A.NoOp(p=1)], additional_targets={"extra": "image"})
        return A.ReplayCompose([A.RandomBrightnessContrast(p=1), tail], seed=137)

    pipeline, control = build(), build()
    image = np.arange(120, dtype=np.uint8).reshape(10, 4, 3)
    for graph in (pipeline, control):
        graph(image=image)
    _reject_conflict(pipeline, {"extra": "mask"})
    actual = pipeline(image=image)
    expected = control(image=image)
    assert actual["replay"] == expected["replay"]
    np.testing.assert_array_equal(actual["image"], expected["image"], strict=True)


def test_add_targets_checks_target_kinds_before_conflicts_in_graph_order() -> None:
    first = A.Compose([], additional_targets={"extra": "image"})
    last = A.Compose([], additional_targets={"other": "image"})
    root = A.Compose([first, last])
    with pytest.raises(ValueError, match="unknown target 'missing'"):
        root.add_targets({"extra": "mask", "other": "missing"})
    _reject_conflict(root, {"other": "mask", "extra": "mask"})


def test_add_targets_preserves_copy_and_paste_on_conflict() -> None:
    paste = A.CopyAndPaste(p=1)
    paste.add_targets({"extra": "image"})
    graph = A.Compose([A.NoOp(p=1), paste])
    _reject_conflict(graph, {"new": "bboxes", "extra": "mask"})


def test_add_targets_supports_custom_target_in_one_branch_and_preserves_on_conflict() -> None:
    class HeatmapFlip(A.HorizontalFlip):
        @property
        def targets(self) -> dict[str, Any]:
            return {**super().targets, "heatmap": self.apply}

    tail = A.NoOp(p=1)
    tail.add_targets({"extra": "image"})
    graph = A.Compose([A.Sequential([A.NoOp(p=1)], p=1), HeatmapFlip(p=1), tail], strict=True, seed=137)
    _reject_conflict(graph, {"aux": "heatmap", "extra": "mask"})

    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    for _ in range(2):
        graph.add_targets({"aux": "heatmap", "extra": "image"})
    result = graph(image=image, aux=image.copy(), extra=image.copy())
    np.testing.assert_array_equal(result["aux"], image[:, ::-1], strict=True)
    np.testing.assert_array_equal(result["extra"], image[:, ::-1], strict=True)


def test_add_targets_conflict_with_existing_processor_alias_preserves_graph() -> None:
    graph = A.Compose([A.HorizontalFlip(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc"))
    graph.processors["bboxes"].add_targets({"extra": "bboxes"})
    before = _target_state(graph)
    with pytest.raises(ValueError, match="Key=extra Exists=bboxes New value: keypoints"):
        graph.add_targets({"new": "image", "extra": "keypoints"})
    assert _target_state(graph) == before


def test_add_targets_ignores_none_and_empty_mapping() -> None:
    graph = A.Compose([A.HorizontalFlip(p=1)])
    before = _target_state(graph)
    graph.add_targets(None)
    graph.add_targets({})
    assert _target_state(graph) == before


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_chained_target_validates_against_terminal_source(incremental: bool, strict: bool) -> None:
    aliases = {"right": "image", "aux": "right"}
    pipeline = A.Compose([A.HorizontalFlip(p=1)], additional_targets=None if incremental else aliases, strict=strict)
    if incremental:
        pipeline.add_targets({"right": "image"})
        pipeline.add_targets({"aux": "right"})

    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    with pytest.raises(ValueError, match=r"Height and Width of image .* and aux .* must match"):
        pipeline(image=image, right=image, aux=image[:3])
    with pytest.raises(ValueError, match="Additional target 'aux' requires canonical target 'image'"):
        pipeline(aux=image)
    np.testing.assert_array_equal(pipeline(image=image, aux=image)["aux"], image[:, ::-1])


@pytest.mark.parametrize("aliases", [{"mask": "image", "aux": "mask"}, {"aux": "mask", "mask": "image"}])
def test_canonical_override_binds_both_image_handlers(aliases: dict[str, str]) -> None:
    image = np.zeros((4, 5, 3), np.uint8)
    pipeline = A.Compose([A.InvertImg(p=1)], additional_targets=aliases, strict=True)
    result = pipeline(image=image, mask=image, aux=image)
    for name in ("mask", "aux"):
        np.testing.assert_array_equal(result[name], 255 - image)


def test_declared_edges_survive_inspection_and_late_override() -> None:
    pipeline = A.Compose([A.InvertImg(p=1)], additional_targets={"aux": "mask"})
    declarations = pipeline.additional_targets
    declarations["aux"] = "image"
    pipeline.add_targets({"mask": "image"})
    assert pipeline.additional_targets == {"aux": "mask", "mask": "image"}
    with pytest.raises(ValueError, match="Key=aux Exists=mask New value: image"):
        pipeline.add_targets({"aux": "image"})
    image = np.zeros((4, 5, 3), np.uint8)
    np.testing.assert_array_equal(pipeline(image=image, aux=image)["aux"], 255 - image)


@pytest.mark.parametrize("terminal", ["c", "mask"])
@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_three_hop_alias_order_is_immaterial(terminal: str, order: tuple[int, ...]) -> None:
    edges = [("a", "b"), ("b", terminal), (terminal, "image")]
    aliases = dict(edges[index] for index in order)
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    pipeline = A.Compose([A.Sequential([A.InvertImg(p=1)], p=1)], additional_targets=aliases, strict=True)
    result = pipeline(image=image, **dict.fromkeys(aliases, image))
    for name in aliases:
        np.testing.assert_array_equal(result[name], 255 - image)


@pytest.mark.parametrize("incremental", [False, True])
def test_direct_pad_resolves_keypoints_before_binding_handlers(incremental: bool) -> None:
    pad = A.Pad(2, p=1)
    if incremental:
        pad.add_targets({"extra": "mask"})
        pad.add_targets({"mask": "keypoints"})
    else:
        pad.add_targets({"extra": "mask", "mask": "keypoints"})
    points = np.array([[3, 4, 0, 0, 0]], np.float32)
    result = pad(image=np.zeros((10, 10, 3), np.uint8), extra=points)
    np.testing.assert_array_equal(result["extra"][0, :2], [5, 6])


@pytest.mark.parametrize("late_override", [False, True])
def test_nested_replay_and_sorted_yaml_preserve_declared_edges(late_override: bool) -> None:
    pipeline = A.ReplayCompose([A.Compose([A.InvertImg(p=1)])], strict=True, seed=137)
    pipeline.add_targets({"right": "image", "aux": "mask"})
    pipeline.add_targets({"other": "right"})
    if not late_override:
        pipeline.add_targets({"mask": "image"})
    config = A.to_dict(pipeline)
    stream = StringIO()
    A.save(pipeline, stream, data_format="yaml")
    stream.seek(0)
    restored = [A.from_dict(config), A.load(stream, data_format="yaml")]
    image = np.zeros((4, 5, 3), np.uint8)
    inputs = dict.fromkeys(("image", "mask", "aux", "other"), image)
    for graph in restored:
        assert isinstance(graph, A.ReplayCompose)
        assert graph.additional_targets == pipeline.additional_targets
        if late_override:
            graph.add_targets({"mask": "image"})
        graph.add_targets({"aux": "mask"})
        result = graph(**inputs)
        for output in (result, A.ReplayCompose.replay(result["replay"], **inputs)):
            for name in inputs:
                np.testing.assert_array_equal(output[name], 255 - image)


@pytest.mark.parametrize(
    "aliases",
    [{"a": "a"}, {"a": "b", "b": "a"}, {"mask": "aux", "aux": "mask"}],
)
def test_cycle_rejected_before_registration(aliases: dict[str, str]) -> None:
    with pytest.raises(ValueError, match=r"(?i)cycle.*" + next(iter(aliases))):
        A.Compose([A.HorizontalFlip()], additional_targets=aliases)
    leaf = A.HorizontalFlip(p=1)
    before = _target_state(leaf)
    with pytest.raises(ValueError, match=r"(?i)cycle"):
        leaf.add_targets({"valid": "image", **aliases})
    assert _target_state(leaf) == before


@pytest.mark.parametrize("owner", ["root", "nested", "leaf", "processor"])
def test_incremental_cycle_preserves_entire_graph(owner: str) -> None:
    leaf = A.HorizontalFlip(p=1)
    nested = A.Compose([leaf])
    pipeline = A.Compose([A.NoOp(p=1), nested], bbox_params=A.BboxParams("pascal_voc"))
    nodes: dict[str, Any] = {
        "root": pipeline,
        "nested": nested,
        "leaf": leaf,
        "processor": pipeline.processors["bboxes"],
    }
    alias = "a" if owner == "root" else "keypoints"
    nodes[owner].add_targets({alias: "mask"})
    before = _target_state(pipeline)
    config = A.to_dict(pipeline)
    with pytest.raises(ValueError, match=r"(?i)cycle"):
        pipeline.add_targets({"valid": "bboxes", "mask": alias})
    assert _target_state(pipeline) == before
    assert A.to_dict(pipeline) == config
    pipeline.add_targets({alias: "mask", "mask": "image"})
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    np.testing.assert_array_equal(pipeline(image=image, **{alias: image})[alias], image[:, ::-1])


@pytest.mark.parametrize(
    ("target", "shape", "axis"),
    [
        ("image", (4, 5, 3), 0),
        ("mask", (4, 5), 1),
        ("images", (2, 4, 5, 3), 1),
        ("masks", (2, 4, 5), 2),
        ("volume", (3, 4, 5, 1), 0),
        ("mask3d", (3, 4, 5), 0),
        ("volumes", (2, 3, 4, 5, 1), 1),
        ("masks3d", (2, 3, 4, 5), 1),
    ],
)
def test_chained_spatial_targets_check_plane_and_depth(target: str, shape: tuple[int, ...], axis: int) -> None:
    pipeline = A.Compose([A.HorizontalFlip(p=1)], strict=True)
    pipeline.add_targets({"middle": target})
    pipeline.add_targets({"aux": "middle"})
    primary = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    data = {"image": np.zeros((4, 5, 3), np.uint8), target: primary}
    with pytest.raises(ValueError, match=r"and aux .* must match"):
        pipeline(**data, aux=np.delete(primary, 0, axis=axis))
    result = pipeline(**data, aux=primary)
    np.testing.assert_array_equal(result["aux"], np.flip(primary, axis=shape.index(5)), strict=True)


@pytest.mark.parametrize(
    ("target", "expected", "values"),
    [("bboxes", [5, 1, 7, 3], [1, 1, 3, 3]), ("keypoints", [6, 1], [1, 1])],
)
def test_chained_coordinates_use_terminal_processor(target: str, expected: list[int], values: list[int]) -> None:
    image = np.zeros((4, 8, 3), np.uint8)
    coords = np.array([values], np.float32)
    aliases = {"aux": "middle", "middle": target}
    strict = A.Compose([A.HorizontalFlip(p=1)], additional_targets=aliases, strict=True)
    with pytest.raises(ValueError, match="params must be specified"):
        strict(image=image, aux=coords)
    pipeline = A.Compose(
        [A.HorizontalFlip(p=1)],
        bbox_params=A.BboxParams("pascal_voc"),
        keypoint_params=A.KeypointParams("xy"),
        strict=True,
    )
    pipeline.add_targets({"middle": target})
    pipeline.add_targets({"aux": "middle"})
    with pytest.raises(ValueError, match="aux needs at least"):
        pipeline(image=image, aux=coords[:, :-1])
    np.testing.assert_allclose(pipeline(image=image, aux=coords)["aux"], [expected])


def test_late_override_removes_unsupported_handlers() -> None:
    transform = A.InvertImg(p=1)
    transform.add_targets({"aux": "image"})
    image = np.zeros((4, 5, 3), np.uint8)
    np.testing.assert_array_equal(transform(image=image, aux=image)["aux"], 255 - image)
    transform.add_targets({"image": "mask"})
    result = transform(image=image, aux=image)
    for name in ("image", "aux"):
        assert name not in transform.available_keys
        np.testing.assert_array_equal(result[name], image)


def test_late_override_moves_existing_alias_between_processors() -> None:
    pipeline = A.Compose(
        [A.HorizontalFlip(p=1)],
        additional_targets={"aux": "bboxes"},
        bbox_params=A.BboxParams("pascal_voc"),
        keypoint_params=A.KeypointParams("xy"),
        strict=True,
    )
    pipeline.add_targets({"bboxes": "keypoints"})
    points = np.array([[1, 1]], np.float32)
    result = pipeline(image=np.zeros((4, 8, 3), np.uint8), bboxes=points, aux=points)
    for name in ("bboxes", "aux"):
        np.testing.assert_array_equal(result[name], [[6, 1]])


@pytest.mark.parametrize("scope", ["leaf", "sequential", "compose"])
@pytest.mark.parametrize("source", ["right", "mask"])
@pytest.mark.parametrize("incremental", [False, True])
def test_preconfigured_child_routes_are_visible_at_the_root(scope: str, source: str, incremental: bool) -> None:
    child: A.BasicTransform | A.BaseCompose = A.InvertImg(p=1)
    if scope == "sequential":
        child = A.Sequential([child], p=1)
    elif scope == "compose":
        child = A.Compose([child])
    child.add_targets({source: "image"})
    aliases = {"aux": source}
    pipeline = A.ReplayCompose(
        [child, A.Compose([A.HorizontalFlip(p=1)])], additional_targets=None if incremental else aliases, strict=True
    )
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    with pytest.raises(ValueError, match=rf"Height and Width of image .* and {source} .* must match"):
        pipeline(image=image, **{source: image[:3]})
    if incremental:
        pipeline.add_targets(aliases)
    assert pipeline.additional_targets == aliases
    inputs = {"image": image, source: image, "aux": image}
    stream = StringIO()
    A.save(pipeline, stream, data_format="yaml")
    stream.seek(0)
    for graph in (pipeline, A.from_dict(A.to_dict(pipeline)), A.load(stream, data_format="yaml")):
        with pytest.raises(ValueError, match=r"Height and Width of image .* and aux .* must match"):
            graph(image=image, aux=image[:3])
        result = graph(**inputs)
        for output in (result, A.ReplayCompose.replay(result["replay"], **inputs)):
            np.testing.assert_array_equal(output["aux"], 255 - image[:, ::-1])
            # Only the declaring child handles right. The sibling already handles canonical masks.
            expected = image if source == "right" else image[:, ::-1]
            np.testing.assert_array_equal(output[source], 255 - expected)


def test_child_aliases_use_the_root_processor_without_leaking_to_siblings() -> None:
    child = A.HorizontalFlip(p=1)
    child.add_targets({"points": "keypoints"})
    pipeline = A.Compose([child, A.VerticalFlip(p=1)], keypoint_params=A.KeypointParams("xy"), strict=True)
    pipeline.add_targets({"aux": "points"})
    points = np.array([[1, 1]], np.float32)
    result = pipeline(image=np.zeros((4, 8, 3), np.uint8), points=points, aux=points)
    np.testing.assert_array_equal(result["points"], [[6, 1]])
    np.testing.assert_array_equal(result["aux"], [[6, 2]])


def test_canonical_identities_do_not_replace_handlers_or_reorder_fields() -> None:
    identities = {"image": "image", "mask": "mask", "bboxes": "bboxes", "keypoints": "keypoints"}
    leaf = A.HorizontalFlip(p=1)
    leaf.add_targets(identities)
    assert not leaf._additional_targets
    aliases = {"other": "bboxes", "extra": "mask"}
    graph = A.Compose(
        [leaf], additional_targets={**aliases, **identities}, bbox_params=A.BboxParams("pascal_voc"), strict=True
    )
    graph.add_targets(identities)
    assert graph.additional_targets == aliases
    processor = graph.processors["bboxes"]
    processor.add_targets(identities)
    assert processor.data_fields == ["bboxes", "other"]
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    mask = image[..., 0]
    result = graph(image=image, mask=mask, extra=mask)
    np.testing.assert_array_equal(result["extra"], mask[:, ::-1])
    graph.add_targets({"mask": "image"})
    np.testing.assert_array_equal(graph(image=image, extra=image)["extra"], image[:, ::-1])


def test_primary_identity_uses_real_handlers_only() -> None:
    class HeatmapFlip(A.HorizontalFlip):
        @property
        def targets(self) -> dict[str, Any]:
            return {**super().targets, "heatmap": self.apply}

    leaf = HeatmapFlip(p=1)
    leaf.add_targets({"heatmap": "heatmap"})
    graph = A.Compose([leaf, A.NoOp()], additional_targets={"heatmap": "heatmap", "aux": "heatmap"})
    assert graph.additional_targets == {"aux": "heatmap"}
    with pytest.raises(ValueError, match="Cycle in additional_targets: other -> other"):
        graph.add_targets({"other": "other"})


@pytest.mark.parametrize("second", [{"other": "mask"}, {"image": "mask"}])
def test_ambiguous_child_terminals_are_rejected_before_propagation(second: dict[str, str]) -> None:
    left, right = A.HorizontalFlip(p=1), A.VerticalFlip(p=1)
    left.add_targets({"other": "image"})
    right.add_targets(second)
    before = _target_state(left), _target_state(right)
    with pytest.raises(ValueError, match="other"):
        A.Compose([left, right], additional_targets={"aux": "other"})
    assert (_target_state(left), _target_state(right)) == before


def test_preconfigured_leaf_cannot_hide_an_unknown_terminal() -> None:
    child = A.HorizontalFlip(p=1)
    child.add_targets({"right": "missing"})
    with pytest.raises(ValueError, match="unknown target 'missing'"):
        A.Compose([child], additional_targets={"aux": "right"})


def test_child_validation_does_not_change_a_shared_sibling() -> None:
    sibling = A.HorizontalFlip(p=1)
    original = A.Compose([sibling])
    before = _target_state(original)
    child = A.InvertImg(p=1)
    child.add_targets({"right": "image"})
    parent = A.Compose([child, sibling], strict=True)
    with pytest.raises(ValueError, match=r"and right .* must match"):
        parent(image=np.zeros((4, 5, 3), np.uint8), right=np.zeros((3, 5, 3), np.uint8))
    assert _target_state(original) == before
