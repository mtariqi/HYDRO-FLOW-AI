# ==============================================================================
# Project     : HYDRO-FLOW-AI
# File        : workflow/heldout_test.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""One-time held-out evaluation of the frozen residual model (test period from 2016-02-20).

Everything below was fixed BEFORE the test period was scored, from the validation
results of validate_high_flow.py, and must not be changed after seeing test results:

  * stations   25 QC-eligible gauges (same rule as validate_high_flow.py)
  * features   the 10 frozen benchmark features
  * model      HistGradientBoostingRegressor, same settings, fitted on the
               TRAINING period only (before 2011-07-11), identical to validation
  * weighting  both pre-specified variants are reported: 3x and 10x for days at or
               above the training-period 95th percentile
  * thresholds station Q95/Q99 from the training period only

The script refuses to run if the output folder already holds results, so the test
period is scored once. Use --allow-rescore only to reproduce the identical run
(for example, on a new machine), never to try alternative settings.

Outputs: metrics.csv, detection.csv, heldout_predictions.csv, run_manifest.txt
"""

import argparse
import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = sorted(
    {
        "dec_lat_va",
        "dec_long_va",
        "day_of_year",
        "forest_perc",
        "agri_perc",
        "imperv_perc",
        "basin_mean_slope",
        "basin_mean_elevation",
        "total_area",
        "NWM_flow",
    }
)
TRAIN_END, TEST_START = "2011-07-11", "2016-02-20"
WEIGHTS = (3, 10)
MODELS = ("NWM_flow", *(f"weight_{w}" for w in WEIGHTS))


def kge(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    r = np.corrcoef(obs, sim)[0, 1]
    return 1 - np.sqrt(
        (r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2
    )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("data", "stations", "features", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--allow-rescore", action="store_true", help="Reproduce an existing run exactly"
    )
    p.add_argument(
        "--expect-sizes", default="164530,41955", help="train,test rows; 'none' to skip"
    )
    a = p.parse_args()

    if (a.out / "metrics.csv").exists() and not a.allow_rescore:
        raise SystemExit(
            f"{a.out} already holds held-out results. The test period is scored once; "
            "use --allow-rescore only to reproduce the identical run."
        )

    qc = pd.read_csv(a.stations, dtype=str)
    registry = pd.read_csv(a.features, dtype=str)
    approved = set(
        registry.loc[
            registry.status.eq("include") & registry.approved.str.lower().eq("true"),
            "feature_name",
        ]
    )
    if not set(FEATURES) <= approved:
        raise ValueError("A benchmark feature is no longer approved in the registry.")
    eligible = qc.loc[
        qc.model_eligible.str.lower().eq("true")
        & qc.registry_status.eq("include")
        & qc.scale_flagged.str.lower().eq("false"),
        "station_id",
    ]
    if a.expect_sizes != "none" and (len(eligible) != 25 or qc.station_id.duplicated().any()):
        raise ValueError("Unexpected station QC cohort.")

    data = pd.read_parquet(a.data, columns=["station_id", "datetime", "flow_cms", *FEATURES])
    data = data.loc[data.station_id.isin(eligible)].sort_values(["station_id", "datetime"])
    if (
        data.datetime.isna().any()
        or data.duplicated(["station_id", "datetime"]).any()
        or not np.isfinite(data[["flow_cms", *FEATURES]]).all().all()
    ):
        raise ValueError("Invalid station-days.")
    train = data.loc[data.datetime.lt(TRAIN_END)]
    test = data.loc[data.datetime.ge(TEST_START)].copy()
    if a.expect_sizes != "none":
        expected = tuple(int(x) for x in a.expect_sizes.split(","))
        if (len(train), len(test)) != expected:
            raise ValueError(
                f"Unexpected split size {(len(train), len(test))}, expected {expected}."
            )

    for w in WEIGHTS:
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1,
            random_state=42,
            early_stopping=False,
        )
        model.fit(
            train[FEATURES],
            train.flow_cms - train.NWM_flow,
            sample_weight=np.where(train.flow_cms >= train.flow_cms.quantile(0.95), w, 1.0),
        )
        test[f"weight_{w}"] = (test.NWM_flow + model.predict(test[FEATURES])).clip(0)

    q95 = train.groupby("station_id").flow_cms.quantile(0.95)
    q99 = train.groupby("station_id").flow_cms.quantile(0.99)
    test["q95"], test["q99"] = test.station_id.map(q95), test.station_id.map(q99)

    metrics = []
    for label, col in (("all", None), ("Q95", "q95"), ("Q99", "q99")):
        subset = test if col is None else test.loc[test.flow_cms.ge(test[col])]
        for station, group in [("pooled", subset), *subset.groupby("station_id")]:
            for m in MODELS:
                err = group[m] - group.flow_cms
                row = {
                    "regime": label,
                    "station": station,
                    "model": m,
                    "days": len(group),
                    "rmse_cms": float(np.sqrt((err**2).mean())),
                    "bias_cms": float(err.mean()),
                }
                if label == "all" and station == "pooled":
                    row["kge"] = float(kge(group.flow_cms, group[m]))
                metrics.append(row)

    detection = []
    obs_hi = test.flow_cms >= test.q99
    for m in MODELS:
        pred_hi = test[m] >= test.q99
        hit, miss = int((obs_hi & pred_hi).sum()), int((obs_hi & ~pred_hi).sum())
        fa = int((~obs_hi & pred_hi).sum())
        detection.append(
            {
                "model": m,
                "hits": hit,
                "misses": miss,
                "false_alarms": fa,
                "q99_pod": hit / (hit + miss) if hit + miss else np.nan,
                "q99_far": fa / (hit + fa) if hit + fa else np.nan,
                "q99_csi": hit / (hit + miss + fa) if hit + miss + fa else np.nan,
            }
        )

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(a.out / "metrics.csv", index=False)
    pd.DataFrame(detection).to_csv(a.out / "detection.csv", index=False)
    test.rename(columns={"weight_3": "residual_w3", "weight_10": "residual_w10"})[
        [
            "station_id",
            "datetime",
            "flow_cms",
            "NWM_flow",
            "residual_w3",
            "residual_w10",
            "q95",
            "q99",
        ]
    ].to_csv(a.out / "heldout_predictions.csv", index=False)

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    manifest = [
        f"run_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"git_commit: {commit}",
        f"train_end: {TRAIN_END}  test_start: {TEST_START}",
        f"rows: train={len(train)} test={len(test)} gauges={test.station_id.nunique()}",
        f"weights: {WEIGHTS}  features: {', '.join(FEATURES)}",
        *(f"sha256 {sha256(f)}  {f}" for f in (a.data, a.stations, a.features)),
    ]
    (a.out / "run_manifest.txt").write_text("\n".join(manifest) + "\n")

    pooled = pd.DataFrame(metrics).query("station == 'pooled'")
    pd.set_option("display.width", 160)
    print("\nHELD-OUT TEST PERIOD (from 2016-02-20), scored once with the frozen models")
    print(pooled.round(4).to_string(index=False))
    print("\nQ99 DETECTION")
    print(pd.DataFrame(detection).round(4).to_string(index=False))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
