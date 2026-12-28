"""People on a frame that was not analysed, from the frames around it."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .pose_detector import PersonDetection

LEAST_OVERLAP = 0.2
"""Overlap of two boxes below which they are not taken for the same person."""


def overlaps(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the intersection over union of every pair of (N, 4) and (M, 4) boxes."""
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    shared = np.clip(high - low, 0.0, None).prod(-1)
    areas = [(boxes[:, 2:] - boxes[:, :2]).prod(-1) for boxes in (first, second)]
    union = areas[0][:, None] + areas[1][None] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def between(before: list[PersonDetection], after: list[PersonDetection],
            share: float) -> list[PersonDetection]:
    """Return the people `share` of the way from one analysed frame to the next.

    Someone seen on one of the two only is taken as they are from the nearer one, the
    earlier when both are as near.
    """
    pairs = []
    if before and after:
        table = overlaps(np.array([p.bbox for p in before]), np.array([p.bbox for p in after]))
        pairs = [(i, j) for i, j in zip(*linear_sum_assignment(-table), strict=True)
                 if table[i, j] >= LEAST_OVERLAP]
    nearer, side = (before, 0) if share <= 0.5 else (after, 1)
    matched = {pair[side] for pair in pairs}
    people = [_mixed(before[i], after[j], share) for i, j in pairs]
    return people + [p for i, p in enumerate(nearer) if i not in matched]


def _mixed(first: PersonDetection, second: PersonDetection, share: float) -> PersonDetection:
    joints = first.keypoints + share * (second.keypoints - first.keypoints)
    # as sure as the weaker of the two: a joint seen once was not followed
    joints[:, 2] = np.minimum(first.keypoints[:, 2], second.keypoints[:, 2])
    return PersonDetection(
        bbox=first.bbox + share * (second.bbox - first.bbox),
        confidence=min(first.confidence, second.confidence),
        keypoints=joints,
    )
