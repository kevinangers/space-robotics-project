"""Validate paired pilot results and export controller and incremental summaries."""
from pathlib import Path
import csv
import json
import numpy as np
from env import TRAIN_SITES, TEST_SITES

ROOT = Path(__file__).parent / "out" / "mission_eval"


def summarize(label, data, n):
    success = data["success"][:n]
    blocked = data["blocked"][:n]
    outcomes = data["outcome"][:n]
    def pct(mask):
        return round(100 * mask.mean(), 1) if len(mask) else ""
    return dict(controller_or_stage=label, episodes=n, successes=int(success.sum()),
                success_pct=pct(success), blocked_count=int(blocked.sum()),
                blocked_success_pct=pct(success[blocked]), clear_success_pct=pct(success[~blocked]),
                deadlines=int((outcomes == "deadline").sum()), hop_limits=int((outcomes == "budget").sum()),
                other_failures=int(np.isin(outcomes, ["timeout", "left_patch"]).sum()),
                mean_minutes=round(data["sim_time"][:n].mean()/60, 2),
                mean_hops=round(data["hops"][:n].mean(), 2),
                median_first_error_m=round(np.median(data["trace"][:n, 0]), 3),
                median_final_error_m=round(np.median(data["final"][:n]), 3),
                median_drift_m=round(np.nanmedian(data["drift"][:n]), 3),
                median_bounces=np.median(data["bounces"][:n]))


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    training = ROOT / "primary" / "training"
    fraction = json.loads((training / "aim.json").read_text())["fraction"]
    for file in training.glob("aim_*.npz"):
        with np.load(file) as d:
            assert all(tuple(x) in TRAIN_SITES for x in d["site"])
    base = np.load(ROOT / "primary" / "baseline.npz")
    n = len(base["success"])
    assert base["blocked"].sum() == n // 2
    rows, episodes = [], []
    for label, path in [("Classical", "primary/baseline"), (f"Calibrated ({fraction:.0%})", "primary/tuned"),
                        ("Fixed 70%", "fixed70/primary/tuned"), ("Adaptive", "primary/adaptive"),
                        ("Terrain heuristic", "primary/terrain")]:
        with np.load(ROOT / (path + ".npz")) as d:
            for key in ("start", "goal", "site", "e", "mu", "g_scale", "blocked", "seed", "workers"):
                np.testing.assert_array_equal(d[key], base[key])
            assert all(tuple(x) in TEST_SITES for x in d["site"])
            assert np.all(d["sim_time"] <= 2700.000001)
            assert np.all(d["hops"] <= 6)
            assert np.all(d["final"][d["success"]] < 0.15)
            rows.append(summarize(label, d, n))
            for i in range(n):
                episodes.append(dict(controller=label, episode=i+1, blocked=d["blocked"][i],
                    range_m=np.linalg.norm(d["goal"][i]-d["start"][i]),
                    result="success" if d["success"][i] else d["outcome"][i],
                    hops=d["hops"][i], seconds=d["sim_time"][i], first_error_m=d["trace"][i, 0],
                    final_error_m=d["final"][i], bounces=d["bounces"][i]))
    write("controllers.csv", rows)
    write("episodes.csv", episodes)
    stages = ["original", "nominal", "timed", "accurate", "longer", "clustered", "primary"]
    data = [np.load(ROOT / stage / "baseline.npz") for stage in stages]
    size = min(len(d["success"]) for d in data)
    write("stages.csv", [summarize(stage, d, size) for stage, d in zip(stages, data)])


if __name__ == "__main__":
    main()
