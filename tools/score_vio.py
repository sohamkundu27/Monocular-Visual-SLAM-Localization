#!/usr/bin/env python3
"""Score completed full-sequence KITTI runs. Never imported by the estimator.

Example:
    python3 tools/score_vio.py --dataset ~/datasets/kitti/dataset \
        --out outputs/vio-review runs/00-* runs/05-*

Input directories must have unique names. Frame bounds in segments.csv are
inclusive pose indices, so a segment [a,b] covers b-a transitions. 'missing'
means no VIO estimate, regardless of whether the vehicle was moving.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def steps(path):
    positions = np.loadtxt(path)[:, [3, 7, 11]]
    return np.linalg.norm(np.diff(positions, axis=0), axis=1)


def errors(reference, estimate):
    distance = reference.sum()
    absolute = np.abs(estimate - reference)
    # Near stops, report absolute errors and omit unstable percentage ratios.
    moving = reference > 0.05
    ratios = 100 * absolute[moving] / reference[moving]
    return {
        "steps": len(reference), "gt_m": distance, "estimated_m": estimate.sum(),
        "path_error_pct": 100 * (estimate.sum() / distance - 1) if distance > 0.05 else None,
        "step_mae_m": absolute.mean(),
        "moving_steps": int(moving.sum()),
        "median_ape_pct": np.median(ratios) if ratios.size else None,
        "p90_ape_pct": np.percentile(ratios, 90) if ratios.size else None,
        "within_20_pct": 100 * np.mean(ratios <= 20) if ratios.size else None,
        # Compare rates within each state: the groups differ in size, and
        # a low median can coexist with very large displacement errors.
        "over_100_count": int(np.count_nonzero(ratios > 100)),
        "over_100_pct": 100 * np.mean(ratios > 100) if ratios.size else None,
        "max_abs_error_m": absolute.max(),
    }


def scale_scores(run, dataset, seq):
    reference = steps(dataset / "poses" / f"{seq}.txt")
    with (run / "diagnostics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["frame_id"]) for r in rows] != list(range(1, len(reference) + 1)):
        raise ValueError(f"{run} needs a full, consecutive KITTI sequence")
    estimate = np.array([float(r["scale_m"]) for r in rows])
    observed = np.array([{"True": True, "False": False}[r["scale_observable"]] for r in rows])
    valid = np.isfinite(estimate)
    if np.any(observed & ~valid):
        raise ValueError(f"{run} reports observability without scale")
    state = np.where(valid, np.where(observed, "observable", "unobservable"), "missing")
    groups, segments = [], []
    for label in np.unique(state):
        mask = state == label
        stats = errors(reference[mask], estimate[mask]) if label != "missing" else {
            "steps": int(mask.sum()), "gt_m": reference[mask].sum()}
        groups.append(dict(run=run.name, state=label, **stats))
    bounds = np.r_[0, np.flatnonzero(state[1:] != state[:-1]) + 1, len(state)]
    for a, b in zip(bounds, bounds[1:]):
        stats = errors(reference[a:b], estimate[a:b]) if valid[a] else {
            "steps": b - a, "gt_m": reference[a:b].sum()}
        segments.append(dict(run=run.name, first_frame=a, last_frame=b, state=state[a], **stats))
    return groups, segments


def trajectory_score(args, run, metrics, path):
    result = {}
    for mode in ("se3", "sim3"):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "score.json"
            subprocess.run([args.evaluate, path, "--dataset-path", args.dataset,
                            "--sequence", metrics["sequence"], "--alignment", mode,
                            "--json", target, "--log-level", "ERROR"],
                           stdout=subprocess.DEVNULL, check=True)
            result[mode] = json.loads(target.read_text())[path.stem]
    drift = result["se3"]["drift"]
    strategy = metrics["odometry"]["scale_strategy"]
    return dict(run=run.name, trajectory=path.stem, source=metrics["scale_source"],
                se3_ate_m=result["se3"]["ate_aligned"]["rmse"],
                sim3_ate_m=result["sim3"]["ate_aligned"]["rmse"],
                sim3_scale=result["sim3"]["ate_aligned"]["alignment_scale"],
                drift_pct=drift["translation_pct"], deg_per_100m=drift["rotation_deg_per_100m"],
                observable_fraction=metrics.get("scale_observable_fraction"),
                initial_speed_m_s=strategy.get("initial_speed_guess_m_s"),
                loops=metrics["loop_closures_detected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluate", type=Path, default=Path("build/evaluate"))
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if len({r.name for r in args.runs}) != len(args.runs):
        parser.error("Run directory names must be unique")
    trajectories, groups, segments = [], [], []
    for run in args.runs:
        metrics = json.loads((run / "metrics.json").read_text())
        for path in [run / "trajectory_raw.txt", run / "trajectory_optimized.txt"]:
            if path.stem == "trajectory_optimized" and not metrics["optimization"]:
                continue
            trajectories.append(trajectory_score(args, run, metrics, path))
        if metrics["odometry"]["scale_strategy"]["strategy"] == "vio":
            by_state, stretches = scale_scores(run, args.dataset, metrics["sequence"])
            groups.extend(by_state)
            segments.extend(stretches)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("trajectories", trajectories), ("observability", groups), ("segments", segments)]:
        if rows:
            with (args.out / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
