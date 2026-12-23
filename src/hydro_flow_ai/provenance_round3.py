# ==============================================================================
# Project     : Autoimmune Multi-Omics AI (autoimmune-multiomics-ai)
# File        : src/hydro_flow_ai/provenance_round3.py
# Purpose     : Round-3 provenance diagnostics (evidence only -- the registry is
#               NOT modified).
# Author      : Md Tariqul Islam
# Institution : Northeastern University | Bioinformatics Department
# License     : MIT (see LICENSE)
# ==============================================================================

"""
Round-3 provenance diagnostics (evidence only -- the registry is NOT modified).

A. s1/s2: read the per-month angle directly and test calendar encodings
   with NON-uniform month spacing (day-of-year based), plus the
   sign-flipped twin of the round-2 "best" candidate.

B. min/max/mean/median: two tests that answer the LEAKAGE question
   directly, without needing the exact derivation:
   B1  Direction test -- in mismatched station x DOY groups, is the stored
       max always >= the in-dataset max and the stored min always <= the
       in-dataset min? If so, the stats were computed over a SUPERSET of
       the rows in this parquet (e.g. the raw USGS record before merging).
   B2  Future-information test -- in groups whose in-dataset max (or min)
       occurs on/after --test-start, how often does the stored value equal
       that test-period observation? A high rate means the feature carries
       test-period information, i.e. leakage, whatever its exact formula.

Usage
-----
python provenance_round3.py --data-root data/raw/collaborator/Hydrologic-AI \
    --test-start 2015-10-01

Use your benchmark's real held-out start date for --test-start.
Outputs go to results/provenance/round3_*.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ATOL = 1e-6
STATS = ("min", "max", "mean", "median")


# ---------------------------------------------------------------------
# A. s1/s2
# ---------------------------------------------------------------------


def seasonal_angles(df: pd.DataFrame) -> pd.DataFrame:
    month = pd.to_datetime(df["datetime"]).dt.month
    by_month = df.assign(month=month).groupby("month")[["s1", "s2"]].first().reset_index()
    # Two conventions: angle with s1 = sin, s2 = cos, and the reverse
    by_month["deg_s1sin"] = np.degrees(np.arctan2(by_month["s1"], by_month["s2"])) % 360
    by_month["deg_s2sin"] = np.degrees(np.arctan2(by_month["s2"], by_month["s1"])) % 360
    by_month["step_s1sin"] = by_month["deg_s1sin"].diff() % 360
    by_month["step_s2sin"] = by_month["deg_s2sin"].diff() % 360
    return by_month


def seasonal_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Day-based monthly encodings: angle = 2*pi*d/period, where d is a
    representative day of the month. Month lengths differ, so these are
    NOT integer month shifts and were never tested in round 2."""
    dt = pd.to_datetime(df["datetime"])
    year = 2001  # non-leap reference year
    month = dt.dt.month.to_numpy()
    start = pd.to_datetime({"year": year, "month": month, "day": 1}).dt.day_of_year
    days_in = pd.to_datetime({"year": year, "month": month, "day": 1}).dt.days_in_month
    reps = {
        "month_start_doy": start.to_numpy(),
        "month_start_doy_minus1": start.to_numpy() - 1,
        "month_mid_doy": (start + (days_in - 1) / 2).to_numpy(),
        "month_end_doy": (start + days_in - 1).to_numpy(),
        "month_uniform_half": (month - 0.5) * 365 / 12,
    }
    rows = []
    for target in ("s1", "s2"):
        y = df[target].to_numpy(dtype=float)
        for rep_name, d in reps.items():
            for period in (365.0, 365.25, 366.0):
                for trig_name, trig in (("sin", np.sin), ("cos", np.cos)):
                    for sign in (1, -1):
                        cand = sign * trig(2 * np.pi * np.asarray(d, float) / period)
                        diff = np.abs(y - cand)
                        rows.append(
                            {
                                "feature_name": target,
                                "candidate": f"{'-' if sign < 0 else ''}{trig_name}"
                                f"(2pi*{rep_name}/{period:g})",
                                "correlation": float(np.corrcoef(y, cand)[0, 1]),
                                "max_abs_diff": float(diff.max()),
                                "allclose": bool(diff.max() < 1e-5),
                            }
                        )
    out = pd.DataFrame(rows).sort_values(["feature_name", "max_abs_diff"])
    return out


# ---------------------------------------------------------------------
# B. climatology leakage
# ---------------------------------------------------------------------


def climatology_groups(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["station_id", "day_of_year"])
    stored = g[list(STATS)].first().add_suffix("_stored")
    calc = g["flow_cms"].agg(list(STATS)).add_suffix("_calc")
    n_stored_unique = g[list(STATS)].nunique().max(axis=1).rename("stored_nunique")
    return pd.concat([stored, calc, n_stored_unique, g.size().rename("n_rows")], axis=1)


def direction_test(groups: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stat in STATS:
        d = groups[f"{stat}_stored"] - groups[f"{stat}_calc"]
        mism = d.abs() > ATOL
        rows.append(
            {
                "feature_name": stat,
                "groups": len(groups),
                "mismatched_groups": int(mism.sum()),
                "stored_greater": int((d[mism] > 0).sum()),
                "stored_less": int((d[mism] < 0).sum()),
                "median_rel_diff_mismatched": float(
                    (
                        d[mism].abs() / groups.loc[mism, f"{stat}_calc"].abs().clip(lower=1e-9)
                    ).median()
                )
                if mism.any()
                else 0.0,
            }
        )
    out = pd.DataFrame(rows)
    out["groups_stored_not_constant"] = int((groups["stored_nunique"] > 1).sum())
    return out


def future_information_test(df: pd.DataFrame, test_start: pd.Timestamp) -> pd.DataFrame:
    work = df.assign(_dt=pd.to_datetime(df["datetime"]))
    rows = []
    for stat, pick in (("max", "idxmax"), ("min", "idxmin")):
        idx = work.groupby(["station_id", "day_of_year"])["flow_cms"].agg(pick).dropna()
        extreme = work.loc[idx.to_numpy(), ["station_id", "day_of_year", "_dt", "flow_cms", stat]]
        in_test = extreme["_dt"] >= test_start
        # Only informative where the test-period extreme beats every training value
        train = work[work["_dt"] < test_start]
        train_ext = train.groupby(["station_id", "day_of_year"])["flow_cms"].agg(stat)
        extreme = extreme.join(train_ext.rename("train_extreme"), on=["station_id", "day_of_year"])
        strict = in_test & ~np.isclose(extreme["flow_cms"], extreme["train_extreme"], atol=ATOL)
        equals_test_value = np.isclose(extreme[stat], extreme["flow_cms"], atol=ATOL)
        equals_train_value = np.isclose(extreme[stat], extreme["train_extreme"], atol=ATOL)
        rows.append(
            {
                "feature_name": stat,
                "groups": len(extreme),
                "groups_extreme_only_in_test": int(strict.sum()),
                "stored_equals_test_period_value": int((strict & equals_test_value).sum()),
                "stored_equals_training_only_value": int((strict & equals_train_value).sum()),
                "share_carrying_test_information": float(
                    (strict & equals_test_value).sum() / max(int(strict.sum()), 1)
                ),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    env = os.environ.get("NWM_DATA_ROOT")
    p.add_argument("--data-root", type=Path, default=Path(env) if env else None)
    p.add_argument("--input-path", type=Path, default=None)
    p.add_argument(
        "--test-start", required=True, help="First date of the held-out period, YYYY-MM-DD"
    )
    p.add_argument("--output-dir", type=Path, default=Path("results/provenance"))
    a = p.parse_args()

    path = a.input_path or (a.data_root / "data_model_input.parquet" if a.data_root else None)
    if path is None or not Path(path).exists():
        raise SystemExit(f"Input not found: {path}. Use --data-root or --input-path.")
    df = pd.read_parquet(path)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    print("\n=== A1. s1/s2 angle per month (degrees) and step between months ===")
    ang = seasonal_angles(df)
    print(ang.round(3).to_string(index=False))
    print(
        "Uniform month encoding => every step exactly 30.000. "
        "Steps varying ~27.6 to ~30.6 => day-of-year-based encoding."
    )

    print("\n=== A2. Best day-based candidates ===")
    cand = seasonal_candidates(df)
    print(cand.groupby("feature_name").head(3).round(6).to_string(index=False))

    print("\n=== B1. Direction of stored-vs-recomputed differences ===")
    groups = climatology_groups(df)
    direction = direction_test(groups)
    print(direction.to_string(index=False))
    print(
        "All mismatches stored_greater for max and stored_less for min => "
        "computed over a superset of these rows."
    )

    print(f"\n=== B2. Future information (test period starts {a.test_start}) ===")
    future = future_information_test(df, pd.Timestamp(a.test_start))
    print(future.round(4).to_string(index=False))
    print(
        "share_carrying_test_information near 1 => the feature contains held-out "
        "observations: LEAKAGE for the primary experiment, regardless of exact formula."
    )

    ang.to_csv(a.output_dir / "round3_seasonal_angles.csv", index=False)
    cand.to_csv(a.output_dir / "round3_seasonal_daybased_candidates.csv", index=False)
    direction.to_csv(a.output_dir / "round3_climatology_direction.csv", index=False)
    future.to_csv(a.output_dir / "round3_climatology_future_information.csv", index=False)
    print(f"\nSaved 4 CSVs to {a.output_dir}. Registry not modified.")


if __name__ == "__main__":
    main()
