# Changelog

## Unreleased

- `python -m padel_analysis.match`: a resumable analysis of any fixed-camera video, written
  as `match_data.json`, with rallies found from activity and a check of the calibration.
- The analysis pass decodes ahead and overlaps the networks with the rest, for the same
  results. `--backend`, `--pose-every` and `--pose-size` go faster and change them slightly.
- On cameras that show the far players small, the far half is enlarged and read a second time
  (`--far-players`).
- A calibration may describe the distortion of the lens.
- `scripts/compare_runs.py` measures what a setting changes between two runs.
- A clip whose last frames were never analysed no longer fails.

## 1.0.0

First release.

- Players: detection, pose, tracking under the court constraint, positions in metres.
- Ball: candidates, global path over the sequence, trained detection network.
- Contacts: temporal network over hand-marked minutes, glass inferred from the pace of
  the ball, surface placed in 3D by the camera ray.
- Game: rallies cut on broadcast splices, score read off the scoreboard, statistics per
  player over a rally and per pair over a match.
- Rendering: demonstration video with a statistics panel, replay on the rebuilt court,
  figures of the evaluation report.
- Evaluation: 82 to 83 % of contacts with the right surface on minutes never seen, 86 %
  on a rally from another tournament. Details in `docs/en/evaluation.md`.
