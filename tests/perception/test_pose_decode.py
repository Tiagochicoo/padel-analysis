"""The decoding of a pose head, against the anchors and boxes written into its answers."""

import pytest
import torch

from padel_analysis.perception.pose_decode import (
    BINS,
    RawPose,
    anchors_of,
    best_anchors,
    decode_raw,
)

SIZE = (928, 1600)
ANCHORS = 116 * 200 + 58 * 100 + 29 * 50


def _raw(anchor, sides, joint, dtype):
    """The answers of a head sure of one person: `sides` in cells, `joint` in the raw unit."""
    boxes = torch.full((4 * BINS, ANCHORS), -20.0)
    for side, cells in enumerate(sides):
        low = int(cells)
        share = cells - low
        # two neighbouring bins whose softmax averages to the wanted distance
        boxes[side * BINS + low, anchor] = 0.0
        boxes[side * BINS + low + 1, anchor] = float(torch.logit(torch.tensor(share)))
    scores = torch.full((1, ANCHORS), -10.0)
    scores[0, anchor] = 3.0
    joints = torch.zeros(51, ANCHORS)
    joints[0::3, anchor], joints[1::3, anchor], joints[2::3, anchor] = *joint, 2.0
    return boxes.to(dtype), scores.to(dtype), joints.to(dtype)


def test_every_level_has_its_anchors_in_reading_order():
    centres, strides = anchors_of(*SIZE, torch.device("cpu"))
    assert len(centres) == ANCHORS
    assert centres[1].tolist() == [1.5, 0.5] and centres[200].tolist() == [0.5, 1.5]
    assert strides[[0, 116 * 200, ANCHORS - 1], 0].tolist() == [8.0, 16.0, 32.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_a_far_right_box_keeps_its_fraction_of_a_pixel(dtype):
    """In half precision a coordinate of 1500 would be rounded to the pixel."""
    anchor = 50 * 200 + 187  # centre (187.5, 50.5) cells of 8 pixels
    rows = decode_raw(*_raw(anchor, (2.25, 4.5, 2.25, 4.5), (0.5, -0.25), dtype), SIZE)
    row = rows[rows[:, 4] > 0.25]
    assert len(row) == 1
    assert row[0, :4].tolist() == pytest.approx([1500.0, 404.0, 36.0, 72.0], abs=0.1)
    # twice the raw value, from the corner of the cell
    assert row[0, 5:7].tolist() == pytest.approx([(1.0 + 187.0) * 8, (-0.5 + 50.0) * 8], abs=0.01)
    assert row[0, 7].item() == pytest.approx(torch.sigmoid(torch.tensor(2.0)).item(), abs=1e-3)


def test_the_best_anchors_keep_their_order():
    scores = torch.tensor([0.1, 0.9, 0.2, 0.8, 0.95])
    assert best_anchors(scores, 3).tolist() == [1, 3, 4]
    assert best_anchors(scores, 10).tolist() == [0, 1, 2, 3, 4]


def test_an_unknown_head_is_refused_rather_than_decoded_wrongly():
    class Head(torch.nn.Module):
        stride, nc, reg_max, kpt_shape = torch.tensor([8.0, 16.0, 32.0]), 1, 1, (17, 3)

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.ModuleList([Head()])

    with pytest.raises(ValueError, match="torch backend"):
        RawPose(Network())
