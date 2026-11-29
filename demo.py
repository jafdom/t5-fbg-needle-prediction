"""Demonstrate causal data splitting and scoring on generated trials."""

import json
from dataclasses import dataclass
from statistics import fmean
from typing import Optional, Tuple


CUTOFFS_MM = (8, 13, 18)
HORIZONS_MM = (5, 10, 20)


@dataclass(frozen=True)
class Observation:
    depth_mm: int
    stations: Tuple[float, float, Optional[float]]

    def position_proxy(self):
        if None in self.stations:
            return None
        return fmean(self.stations)


def generate_trial(slope, bend, missing_depth=None):
    observations = []
    reference = {}
    for depth in range(31):
        position = slope * depth + bend * depth**2
        proxy = position + 0.006 * ((depth % 3) - 1)
        third_station = None if depth == missing_depth else proxy + 0.012
        observations.append(Observation(depth, (proxy - 0.012, proxy, third_station)))
        reference[depth] = position
    return observations, reference


def freeze(observations, origin):
    prefix = [sample for sample in observations if sample.depth_mm <= origin]
    if not prefix or prefix[-1].depth_mm != origin:
        return None

    current = prefix[-1].position_proxy()
    if current is None:
        return None

    for sample in reversed(prefix[:-1]):
        previous = sample.position_proxy()
        if previous is not None:
            slope = (current - previous) / (origin - sample.depth_mm)
            return current, slope
    return None


def evaluate(trial_id, observations, reference):
    rows = []
    for origin in CUTOFFS_MM:
        snapshot = freeze(observations, origin)
        for horizon in HORIZONS_MM:
            target = origin + horizon
            row = {
                "trial_id": trial_id,
                "origin_mm": origin,
                "horizon_mm": horizon,
                "target_mm": target,
            }
            if snapshot is None:
                row["status"] = "INCOMPLETE_PREFIX"
            else:
                current, slope = snapshot
                forecasts = {"hold": current, "linear": current + slope * horizon}
                row["forecast_mm"] = {
                    name: round(value, 6) for name, value in forecasts.items()
                }
                if target in reference:
                    truth = reference[target]
                    row["status"] = "SCORED"
                    row["reference_mm"] = round(truth, 6)
                    row["absolute_error_mm"] = {
                        name: round(abs(value - truth), 6)
                        for name, value in forecasts.items()
                    }
                else:
                    row["status"] = "TARGET_OUTSIDE_REFERENCE"
            rows.append(row)
    return rows


def summarize(rows):
    summary = []
    for horizon in HORIZONS_MM:
        matching = [row for row in rows if row["horizon_mm"] == horizon]
        scored = [row for row in matching if row["status"] == "SCORED"]
        errors = {
            name: round(fmean(row["absolute_error_mm"][name] for row in scored), 6)
            for name in ("hold", "linear")
        }
        summary.append({
            "horizon_mm": horizon,
            "planned_windows": len(matching),
            "scored_windows": len(scored),
            "mean_absolute_error_mm": errors,
        })
    return summary


def main():
    cases = (
        ("synthetic-01", 0.015, 0.0012, None),
        ("synthetic-02", 0.020, 0.0008, 13),
        ("synthetic-03", 0.028, -0.0009, None),
    )
    rows = []
    for trial_id, slope, bend, missing_depth in cases:
        observations, reference = generate_trial(slope, bend, missing_depth)
        rows.extend(evaluate(trial_id, observations, reference))
    print(json.dumps({
        "data": "generated_synthetic_trials",
        "by_horizon": summarize(rows),
        "windows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
