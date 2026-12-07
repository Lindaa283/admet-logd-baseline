"""Recompute the reported metrics from the published per-molecule table."""

import csv
import json
import math
import statistics
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    with (here / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((here / "metrics.json").read_text(encoding="utf-8"))
    assert {r["molecule_id"] for r in rows} == {f"SM{i}" for i in range(25, 47)}
    assert len(rows) == summary["external"] == 22
    assert all(r["overlaps_original"] in {"True", "False"} for r in rows)
    eligible = [r for r in rows if r["overlaps_original"] == "False"]
    assert len(eligible) == summary["scored"] == 22
    for model in ("svr_desc", "clogp_linear"):
        errors = [float(r[model]) - float(r["observed_logd74"]) for r in eligible]
        scores = {
            "rmse": math.sqrt(statistics.mean(x * x for x in errors)),
            "mae": statistics.mean(map(abs, errors)),
            "mean_signed_error": statistics.mean(errors),
        }
        for key, value in scores.items():
            if not math.isclose(value, summary["metrics"][model][key], abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"{model} {key} mismatch")
        print(f"{model}: RMSE {scores['rmse']:.6f}, MAE {scores['mae']:.6f}")


if __name__ == "__main__":
    main()
