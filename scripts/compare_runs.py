"""What changed between two runs of `padel_analysis.match` on the same video.

Made to measure what a faster setting costs. The first run is the reference; it is not the
truth, so a difference is not always an error.

Usage:
    python scripts/compare_runs.py REFERENCE_DIR OTHER_DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np

REACH = 3
"""Frames within which two contacts are the same one."""
FAR = 0.5
"""Metres beyond which two positions of a player are said to differ."""
FAR_BALL = 10.0
"""Pixels beyond which two positions of the ball are said to differ."""


def load(folder: Path) -> dict:
    return json.loads((folder / "match_data.json").read_text(encoding="utf-8"))


def ball_of(folder: Path) -> dict:
    """Return the ball path of the saved slices, by frame."""
    import pickle

    path: dict = {}
    for saved in sorted((folder / "slices").glob("slice_*.pkl")):
        path.update(pickle.loads(saved.read_bytes())["analysis"]["path"])
    return path


def match_contacts(reference: list[tuple[int, str]], other: list[tuple[int, str]]):
    """Pair contacts of the same surface first, then of any; nearest first.

    Returns:
        (same surface pairs, other surface pairs, only in the reference, only in the other)
    """
    left, right = list(reference), list(other)
    pairs: dict[bool, list] = {True: [], False: []}
    for same in (True, False):
        near = sorted((abs(a[0] - b[0]), a, b) for a in left for b in right
                      if abs(a[0] - b[0]) <= REACH and (a[1] == b[1] or not same))
        for _, a, b in near:
            if a in left and b in right:
                left.remove(a)
                right.remove(b)
                pairs[same].append((a, b))
    return pairs[True], pairs[False], left, right


def position_gaps(reference: dict, other: dict) -> tuple[np.ndarray, int, int]:
    """Return the gaps in metres of each player on shared frames, and the unshared counts."""
    def table(data):
        return {(track["slot"], t): xy for track in data["tracks"]
                for t, xy in zip(track["t"], track["xy"], strict=True)}

    first, second = table(reference), table(other)
    shared = first.keys() & second.keys()
    gaps = np.array([np.hypot(*np.subtract(first[key], second[key])) for key in shared])
    return gaps, len(first) - len(shared), len(second) - len(shared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    first, second = load(args.reference), load(args.other)

    shares = [data["quality"]["four_players_share"] for data in (first, second)]
    print(f"four players: {shares[0]:.1%} -> {shares[1]:.1%} of the frames")
    gaps, lost, gained = position_gaps(first, second)
    if len(gaps):
        print(f"positions   : median gap {np.median(gaps) * 100:.1f} cm, 95 % under "
              f"{np.percentile(gaps, 95) * 100:.0f} cm, {np.mean(gaps > FAR):.2%} beyond {FAR} m; "
              f"{lost} lost, {gained} gained")
    balls = [ball_of(folder) for folder in (args.reference, args.other)]
    both = [f for f in balls[0] if balls[0][f] is not None and balls[1].get(f) is not None]
    alone = [sum(p is not None for p in ball.values()) - len(both) for ball in balls]
    if both:
        gaps = np.array([np.hypot(*np.subtract(balls[0][f][:2], balls[1][f][:2])) for f in both])
        print(f"ball path   : median gap {np.median(gaps):.1f} px, {np.sum(gaps > FAR_BALL)} of "
              f"{len(both)} frames beyond {FAR_BALL:.0f} px; {alone[0]} lost, {alone[1]} gained")
    contacts = [[(c["frame"], c["surface"]) for c in data["contacts"]] for data in (first, second)]
    same, changed, missing, added = match_contacts(*contacts)
    print(f"contacts    : {len(contacts[0])} -> {len(contacts[1])}; {len(same)} the same, "
          f"{len(changed)} on another surface, {len(missing)} lost, {len(added)} added")
    for name, rows in (("changed", changed), ("lost", missing), ("added", added)):
        if rows:
            print(f"  {name}: {rows}")


if __name__ == "__main__":
    main()
