# ==============================================================================
# Project     : Autoimmune Multi-Omics AI (autoimmune-multiomics-ai)
# File        : src/hydro_flow_ai/confirm_feature_provenance.py
# Purpose     : Confirmatory provenance tests for the six computational `review`
#               features in feature_provenance_registry.csv: min, max, mean,
#               median, s1, s2.
# Author      : Md Tariqul Islam
# Institution : Northeastern University | Bioinformatics Department
# License     : MIT (see LICENSE)
# ==============================================================================

"""
Confirmatory provenance tests for the six computational `review` features
in feature_provenance_registry.csv: min, max, mean, median, s1, s2.

This script produces EVIDENCE only. It does not modify the registry --
adjudication (updating status values) is a deliberate, separate,
human-reviewed step that follows the evidence, matching the same
detection-never-implies-automatic-decision principle used everywhere
else in this pipeline (station QC, feature provenance screening).

Test 1 -- climatology reconstruction (min/max/mean/median)
-----------------------------------------------------------
Recompute station x day-of-year statistics of observed flow_cms
directly from the FULL record, and compare against the stored columns
via np.allclose at tight tolerance. A match across all four columns is
strong evidence they are a full-record climatology of the target
itself -- i.e. leakage for a primary leakage-safe experiment -- and
should become `exclude` candidates for that experiment (a
training-fold-only version remains a legitimate future ablation).

Note: day_of_year alone does not distinguish leap-year phase. If these
columns show a strong but imperfect match (high exact_fraction, nonzero
max_abs_diff), that pattern is itself informative and worth a follow-up
test grouping by (month, day) instead of raw day_of_year.

Test 2 -- calendar-encoding reconstruction (s1/s2)
-----------------------------------------------------------
Test four candidate month-based sin/cos encodings (covering the
month-vs-month-minus-1 phase ambiguity) against s1 and s2 by both
correlation AND direct np.allclose -- correlation alone cannot rule out
a systematic offset/scale difference that would still make raw
reconstruction fail even with correlation near +-1.

Usage
-----
python src/hydro_flow_ai/confirm_feature_provenance.py \
    --data-root data/raw/collaborator/Hydrologic-AI

Outputs
-------
results/provenance/climatology_reconstruction_test.csv
results/provenance/seasonal_encoding_test.csv
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT_ENV_VAR = "NWM_DATA_ROOT"
INPUT_RELATIVE = "data_model_input.parquet"

CLIMATOLOGY_COLUMNS = ("min", "max", "mean", "median")
ALLCLOSE_RTOL = 1e-5
ALLCLOSE_ATOL = 1e-6
EXACT_MATCH_THRESHOLD = 1 - 1e-6  # correlation/fraction threshold for "confirmed"


class ProvenanceConfirmationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Paths:
    input: Path
    output_dir: Path = ROOT / "results" / "provenance"


def resolve_input_path(explicit: Path | None, data_root: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    if data_root is not None:
        return (data_root.expanduser() / INPUT_RELATIVE).resolve()
    raise ProvenanceConfirmationError(
        "Could not locate the input Parquet file.\n"
        "Provide one of:\n  --input-path PATH\n  --data-root PATH\n"
        f"  export {DATA_ROOT_ENV_VAR}=PATH"
    )


# ---------------------------------------------------------------------
# Test 1: climatology reconstruction
# ---------------------------------------------------------------------


def test_climatology_reconstruction(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute station x day-of-year observed-flow climatology and
    compare against the stored min/max/mean/median columns.

    Returns one row per column with allclose result, max/mean absolute
    difference, and the fraction of rows matching within tolerance --
    NOT a registry update, just evidence.
    """
    required = {"station_id", "day_of_year", "flow_cms", *CLIMATOLOGY_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this test: {sorted(missing)}"
        )

    calc = (
        df.groupby(["station_id", "day_of_year"])["flow_cms"]
        .agg(["min", "max", "mean", "median"])
        .reset_index()
    )

    merged = df.merge(
        calc,
        on=["station_id", "day_of_year"],
        suffixes=("_stored", "_recomputed"),
        validate="many_to_one",
    )

    rows = []
    for col in CLIMATOLOGY_COLUMNS:
        stored = merged[f"{col}_stored"].astype(float)
        recomputed = merged[f"{col}_recomputed"].astype(float)
        diff = (stored - recomputed).abs()

        allclose = bool(np.allclose(stored, recomputed, rtol=ALLCLOSE_RTOL, atol=ALLCLOSE_ATOL))
        exact_fraction = float((diff < ALLCLOSE_ATOL).mean())

        recommended_status = (
            "exclude (confirmed full-record climatology of target)"
            if allclose
            else (
                "keep at review (reconstruction does not match -- hypothesis not confirmed by "
                "this test)"
            )
        )

        rows.append(
            {
                "feature_name": col,
                "n_compared": len(merged),
                "allclose": allclose,
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "exact_fraction": exact_fraction,
                "recommended_status": recommended_status,
            }
        )

        logger.info(
            "%s: allclose=%s max_abs_diff=%.6g mean_abs_diff=%.6g exact_fraction=%.4f",
            col,
            allclose,
            diff.max(),
            diff.mean(),
            exact_fraction,
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Test 2: calendar-encoding reconstruction
# ---------------------------------------------------------------------


def test_seasonal_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Test s1/s2 against four candidate month-based sin/cos encodings,
    using BOTH correlation and direct np.allclose -- correlation alone
    cannot rule out a systematic scale/offset mismatch.
    """
    required = {"datetime", "s1", "s2"}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this test: {sorted(missing)}"
        )

    month = pd.to_datetime(df["datetime"]).dt.month.to_numpy()

    candidates = {
        "sin_month": np.sin(2 * np.pi * month / 12),
        "cos_month": np.cos(2 * np.pi * month / 12),
        "sin_month_minus1": np.sin(2 * np.pi * (month - 1) / 12),
        "cos_month_minus1": np.cos(2 * np.pi * (month - 1) / 12),
    }

    rows = []
    for target_col in ("s1", "s2"):
        target = df[target_col].astype(float).to_numpy()

        best_name, best_corr, best_allclose, best_max_diff = None, 0.0, False, np.nan
        for name, candidate in candidates.items():
            corr = float(np.corrcoef(target, candidate)[0, 1])
            allclose = bool(np.allclose(target, candidate, rtol=ALLCLOSE_RTOL, atol=ALLCLOSE_ATOL))
            max_diff = float(np.abs(target - candidate).max())

            logger.info(
                "%s vs %s: correlation=%.6f allclose=%s max_abs_diff=%.6g",
                target_col,
                name,
                corr,
                allclose,
                max_diff,
            )

            if abs(corr) > abs(best_corr):
                best_name, best_corr, best_allclose, best_max_diff = name, corr, allclose, max_diff

        if best_allclose:
            recommended_status = f"include (confirmed: exact reconstruction as {best_name})"
        elif abs(best_corr) > EXACT_MATCH_THRESHOLD:
            recommended_status = (
                f"keep at review (high correlation with {best_name} but NOT an exact "
                "reconstruction -- investigate scale/offset)"
            )
        else:
            recommended_status = "keep at review (no candidate encoding matches closely)"

        rows.append(
            {
                "feature_name": target_col,
                "best_candidate": best_name,
                "best_correlation": best_corr,
                "best_candidate_allclose": best_allclose,
                "best_candidate_max_abs_diff": best_max_diff,
                "recommended_status": recommended_status,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Follow-up diagnostics (run when Tests 1/2 come back partial, not clean)
# ---------------------------------------------------------------------


def diagnose_climatology_year_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Follow-up diagnostic for Test 1: does the stored-vs-recomputed
    mismatch DECREASE as the row's own year gets later?

    This distinguishes two competing explanations for a partial (not
    total) climatology match:
      - Leap-year day-of-year misalignment: mismatch should be roughly
        CONSTANT across years (a fixed alignment artifact).
      - An expanding/prior-years-only (non-leaky) climatology: mismatch
        should DECREASE over time, since later rows' expanding windows
        have accumulated more years and converge toward the full-record
        value used in this recomputation.

    A clear decreasing trend is evidence the stored columns may be a
    legitimate historical-context feature rather than full-record
    leakage -- but this is suggestive, not definitive; report the
    pattern as evidence, do not auto-adjudicate from it alone.
    """
    required = {"station_id", "day_of_year", "flow_cms", "datetime", *CLIMATOLOGY_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this diagnostic: {sorted(missing)}"
        )

    calc = (
        df.groupby(["station_id", "day_of_year"])["flow_cms"]
        .agg(["min", "max", "mean", "median"])
        .reset_index()
    )
    merged = df.merge(
        calc,
        on=["station_id", "day_of_year"],
        suffixes=("_stored", "_recomputed"),
        validate="many_to_one",
    )
    merged["year"] = pd.to_datetime(merged["datetime"]).dt.year

    rows = []
    for col in CLIMATOLOGY_COLUMNS:
        merged[f"_diff_{col}"] = (
            merged[f"{col}_stored"].astype(float) - merged[f"{col}_recomputed"].astype(float)
        ).abs()
        by_year = merged.groupby("year")[f"_diff_{col}"].mean()
        for year, val in by_year.items():
            rows.append({"feature_name": col, "year": int(year), "mean_abs_diff": float(val)})

    result = pd.DataFrame(rows)

    for col in CLIMATOLOGY_COLUMNS:
        subset = result[result["feature_name"] == col].sort_values("year")
        if len(subset) > 2:
            correlation = float(np.corrcoef(subset["year"], subset["mean_abs_diff"])[0, 1])
            logger.info(
                "%s: correlation(year, mean_abs_diff) = %.4f (negative & strong => consistent "
                "with an "
                "expanding/non-leaky climatology; near-zero => consistent with a constant "
                "alignment artifact)",
                col,
                correlation,
            )

    return result


def search_seasonal_encoding_shifts(df: pd.DataFrame) -> pd.DataFrame:
    """Follow-up diagnostic for Test 2: exhaustive search over all 12
    integer month-shifts x {sin, cos}, since the original 4 candidates
    (shift 0 and shift 1 only) were all ruled out. This subsumes the
    original 4 (shift=0 is sin_month/cos_month, shift=1 is the "_minus1"
    variants) and covers every other possible integer-month phase
    convention, including shifts not reducible to the original 4 via
    trig identities (only shifts that are multiples of 3 months reduce
    to a sin/cos swap of an already-tested candidate -- e.g. a water-year
    Oct-Sep shift is exactly 3 months and is therefore ALREADY covered by
    the original cos_month/sin_month candidates, not a new hypothesis).
    """
    required = {"datetime", "s1", "s2"}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this diagnostic: {sorted(missing)}"
        )

    month = pd.to_datetime(df["datetime"]).dt.month.to_numpy()

    rows = []
    for target_col in ("s1", "s2"):
        target = df[target_col].astype(float).to_numpy()

        best_shift, best_trig, best_sign, best_corr, best_allclose, best_max_diff = (
            None,
            None,
            1,
            0.0,
            False,
            np.nan,
        )
        for shift in range(12):
            for trig_name, trig_fn in [("sin", np.sin), ("cos", np.cos)]:
                base_candidate = trig_fn(2 * np.pi * (month - shift) / 12)
                for sign in (1, -1):
                    candidate = sign * base_candidate
                    corr = float(np.corrcoef(target, candidate)[0, 1])
                    allclose = bool(
                        np.allclose(target, candidate, rtol=ALLCLOSE_RTOL, atol=ALLCLOSE_ATOL)
                    )
                    max_diff = float(np.abs(target - candidate).max())

                    # Prefer strictly higher |correlation|; on a TIE (sign
                    # flips leave |correlation| unchanged), prefer whichever
                    # candidate actually achieves allclose -- otherwise the
                    # first-seen tied sign can permanently block the correct
                    # one from ever being recorded.
                    is_better = abs(corr) > abs(best_corr) or (
                        np.isclose(abs(corr), abs(best_corr)) and allclose and not best_allclose
                    )
                    if is_better:
                        (
                            best_shift,
                            best_trig,
                            best_sign,
                            best_corr,
                            best_allclose,
                            best_max_diff,
                        ) = (shift, trig_name, sign, corr, allclose, max_diff)
                    if allclose:
                        break
                if best_allclose:
                    break
            if best_allclose:
                break

        sign_str = "-" if best_sign == -1 else ""
        recommended_status = (
            f"include (confirmed: exact reconstruction as {sign_str}{best_trig}(month - "
            f"{best_shift}))"
            if best_allclose
            else (
                "keep at review (no integer month-shift of +/-sin/cos matches exactly -- likely "
                "a different transformation entirely)"
            )
        )

        rows.append(
            {
                "feature_name": target_col,
                "best_shift": best_shift,
                "best_trig_function": f"{sign_str}{best_trig}",
                "best_correlation": best_corr,
                "best_allclose": best_allclose,
                "best_max_abs_diff": best_max_diff,
                "recommended_status": recommended_status,
            }
        )
        logger.info(
            "%s: best match = %s%s(month - %d), correlation=%.6f, allclose=%s",
            target_col,
            sign_str,
            best_trig,
            best_shift,
            best_corr,
            best_allclose,
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Second-round follow-up diagnostics (month/day regrouping, leap-status
# concentration, and radius/angle decomposition -- do not presuppose a
# specific candidate formula the way the shift-search does)
# ---------------------------------------------------------------------


def test_climatology_reconstruction_month_day(df: pd.DataFrame) -> pd.DataFrame:
    """Second climatology reconstruction, grouped by (station_id, month,
    day) instead of (station_id, day_of_year). day_of_year does not
    distinguish leap-year phase -- the same calendar date (e.g. March 1)
    has a DIFFERENT day_of_year number in a leap year vs a non-leap
    year, so any DOY-based grouping systematically misaligns some rows.
    Grouping by actual (month, day) does not have this problem.

    This does not replace test_climatology_reconstruction -- both are
    kept as separate evidence, since a clean match here but not there
    is itself informative about which grouping the stored values used.
    """
    required = {"station_id", "datetime", "flow_cms", *CLIMATOLOGY_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this test: {sorted(missing)}"
        )

    dates = pd.to_datetime(df["datetime"])
    work = df.assign(month=dates.dt.month, day=dates.dt.day)

    calc = (
        work.groupby(["station_id", "month", "day"])["flow_cms"]
        .agg(["min", "max", "mean", "median"])
        .reset_index()
    )
    merged = work.merge(
        calc,
        on=["station_id", "month", "day"],
        suffixes=("_stored", "_recomputed"),
        validate="many_to_one",
    )

    rows = []
    for col in CLIMATOLOGY_COLUMNS:
        stored = merged[f"{col}_stored"].astype(float)
        recomputed = merged[f"{col}_recomputed"].astype(float)
        diff = (stored - recomputed).abs()

        allclose = bool(np.allclose(stored, recomputed, rtol=ALLCLOSE_RTOL, atol=ALLCLOSE_ATOL))
        exact_fraction = float((diff < ALLCLOSE_ATOL).mean())

        rows.append(
            {
                "feature_name": col,
                "n_compared": len(merged),
                "allclose": allclose,
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "exact_fraction": exact_fraction,
            }
        )
        logger.info(
            "%s (month/day grouping): allclose=%s max_abs_diff=%.6g exact_fraction=%.4f",
            col,
            allclose,
            diff.max(),
            exact_fraction,
        )

    return pd.DataFrame(rows)


def diagnose_mismatch_by_leap_status(df: pd.DataFrame) -> pd.DataFrame:
    """Using the ORIGINAL day_of_year-based reconstruction, check whether
    mismatches concentrate in specific (is_leap_year, month) combinations.

    A signature of 0% mismatch in Jan/Feb and ~100% mismatch from March
    onward (in one or both leap statuses) is the diagnostic fingerprint
    of day_of_year leap-phase misalignment -- day_of_year values before
    the Feb/Mar boundary are unaffected by leap status, everything after
    permanently diverges.
    """
    required = {"station_id", "day_of_year", "flow_cms", "datetime", *CLIMATOLOGY_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this diagnostic: {sorted(missing)}"
        )

    dates = pd.to_datetime(df["datetime"])
    work = df.assign(month=dates.dt.month, is_leap=dates.dt.is_leap_year)

    calc = (
        work.groupby(["station_id", "day_of_year"])["flow_cms"]
        .agg(["min", "max", "mean", "median"])
        .reset_index()
    )
    merged = work.merge(
        calc,
        on=["station_id", "day_of_year"],
        suffixes=("_stored", "_recomputed"),
        validate="many_to_one",
    )

    rows = []
    for col in CLIMATOLOGY_COLUMNS:
        merged["_mismatch"] = (
            merged[f"{col}_stored"].astype(float) - merged[f"{col}_recomputed"].astype(float)
        ).abs() > ALLCLOSE_ATOL
        rate = merged.groupby(["is_leap", "month"])["_mismatch"].mean()
        for (is_leap, month), val in rate.items():
            rows.append(
                {
                    "feature_name": col,
                    "is_leap": bool(is_leap),
                    "month": int(month),
                    "mismatch_rate": float(val),
                }
            )

    return pd.DataFrame(rows)


def build_seasonal_encoding_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Direct month -> (s1, s2) lookup, checking whether s1/s2 are a PURE
    function of month alone (nunique==1 per month) before assuming any
    specific formula. If nunique > 1 for either column, that column
    depends on something beyond calendar month (station? year?) and no
    pure calendar formula will ever match it exactly -- this needs to be
    ruled out before the shift-search result is trusted either way.
    """
    required = {"datetime", "s1", "s2"}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this diagnostic: {sorted(missing)}"
        )

    tmp = df.copy()
    tmp["month"] = pd.to_datetime(tmp["datetime"]).dt.month

    rows = []
    for col in ("s1", "s2"):
        by_month = tmp.groupby("month")[col].agg(["min", "max", "mean", "nunique"])
        for month, row in by_month.iterrows():
            rows.append(
                {
                    "feature_name": col,
                    "month": int(month),
                    "min": float(row["min"]),
                    "max": float(row["max"]),
                    "mean": float(row["mean"]),
                    "nunique": int(row["nunique"]),
                    "pure_function_of_month": bool(row["nunique"] == 1),
                }
            )

    result = pd.DataFrame(rows)
    for col in ("s1", "s2"):
        subset = result[result["feature_name"] == col]
        if subset["pure_function_of_month"].all():
            logger.info("%s IS a pure function of month alone (nunique==1 for every month).", col)
        else:
            bad_months = subset.loc[~subset["pure_function_of_month"], "month"].tolist()
            logger.info(
                "%s is NOT a pure function of month alone -- depends on something else "
                "(station? year?) in month(s) %s. No calendar-only formula can match this "
                "exactly.",
                col,
                bad_months,
            )

    return result


def diagnose_seasonal_radius_and_angle(df: pd.DataFrame) -> pd.DataFrame:
    """Check whether (s1, s2) lie on the unit circle (s1^2+s2^2 ~= 1) and,
    if so, recover the actual angle per month directly via atan2 --
    rather than searching a finite list of candidate formulas, this
    reads the true phase mapping straight from the data.
    """
    required = {"datetime", "s1", "s2"}
    missing = required - set(df.columns)
    if missing:
        raise ProvenanceConfirmationError(
            f"Input is missing required column(s) for this diagnostic: {sorted(missing)}"
        )

    tmp = df.copy()
    tmp["month"] = pd.to_datetime(tmp["datetime"]).dt.month
    tmp["seasonal_radius"] = np.sqrt(tmp["s1"] ** 2 + tmp["s2"] ** 2)
    tmp["seasonal_angle"] = np.arctan2(tmp["s1"], tmp["s2"])

    radius_summary = tmp["seasonal_radius"].describe()
    on_unit_circle = bool(np.allclose(tmp["seasonal_radius"], 1.0, atol=1e-6))
    logger.info(
        "seasonal_radius: mean=%.6f std=%.2e min=%.6f max=%.6f -- on unit circle "
        "(s1^2+s2^2~=1)? %s",
        radius_summary["mean"],
        radius_summary["std"],
        radius_summary["min"],
        radius_summary["max"],
        on_unit_circle,
    )

    angle_by_month = tmp.groupby("month")["seasonal_angle"].agg(["mean", "nunique"]).reset_index()
    angle_by_month["seasonal_radius_on_unit_circle"] = on_unit_circle
    angle_by_month = angle_by_month.rename(
        columns={"mean": "mean_angle_radians", "nunique": "nunique_angle"}
    )

    clean_deterministic_angle = bool((angle_by_month["nunique_angle"] == 1).all())
    logger.info(
        "Angle is a clean, unique value per month for all 12 months? %s "
        "(if True: exact phase can be read directly from mean_angle_radians per month, no "
        "formula-guessing needed)",
        clean_deterministic_angle,
    )

    return angle_by_month


def run(
    paths: Paths,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    if not paths.input.exists():
        raise ProvenanceConfirmationError(f"Input file does not exist: {paths.input}")

    logger.info("Loading input dataset: %s", paths.input)
    df = pd.read_parquet(paths.input)

    logger.info("--- Test 1: climatology reconstruction (min/max/mean/median) ---")
    climatology_result = test_climatology_reconstruction(df)

    logger.info("--- Test 2: calendar-encoding reconstruction (s1/s2) ---")
    seasonal_result = test_seasonal_encoding(df)

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    climatology_path = paths.output_dir / "climatology_reconstruction_test.csv"
    seasonal_path = paths.output_dir / "seasonal_encoding_test.csv"
    climatology_result.to_csv(climatology_path, index=False)
    seasonal_result.to_csv(seasonal_path, index=False)

    # Follow-up diagnostics: only meaningful when the primary test was
    # inconclusive (not a clean allclose=True across the board), since a
    # clean confirmation needs no further disambiguation.
    year_trend_result = None
    shift_search_result = None

    if not climatology_result["allclose"].all():
        logger.info("--- Follow-up: does the climatology mismatch trend with year? ---")
        year_trend_result = diagnose_climatology_year_trend(df)
        year_trend_path = paths.output_dir / "climatology_year_trend.csv"
        year_trend_result.to_csv(year_trend_path, index=False)
        logger.info("Saved: %s", year_trend_path)

        logger.info(
            "--- Follow-up: climatology reconstruction grouped by (month, day) instead of "
            "day_of_year ---"
        )
        month_day_result = test_climatology_reconstruction_month_day(df)
        month_day_path = paths.output_dir / "climatology_reconstruction_month_day_test.csv"
        month_day_result.to_csv(month_day_path, index=False)
        logger.info("Saved: %s", month_day_path)

        logger.info(
            "--- Follow-up: does the DOY mismatch concentrate by leap-year status/month? ---"
        )
        leap_result = diagnose_mismatch_by_leap_status(df)
        leap_path = paths.output_dir / "climatology_leap_status_mismatch.csv"
        leap_result.to_csv(leap_path, index=False)
        logger.info("Saved: %s", leap_path)

    if not seasonal_result["best_candidate_allclose"].any():
        logger.info("--- Follow-up: exhaustive month-shift search for s1/s2 ---")
        shift_search_result = search_seasonal_encoding_shifts(df)
        shift_search_path = paths.output_dir / "seasonal_encoding_shift_search.csv"
        shift_search_result.to_csv(shift_search_path, index=False)
        logger.info("Saved: %s", shift_search_path)

        logger.info("--- Follow-up: direct month -> (s1, s2) lookup table ---")
        lookup_result = build_seasonal_encoding_lookup(df)
        lookup_path = paths.output_dir / "seasonal_encoding_month_lookup.csv"
        lookup_result.to_csv(lookup_path, index=False)
        logger.info("Saved: %s", lookup_path)

        logger.info("--- Follow-up: unit-circle radius and empirical angle-per-month ---")
        radius_angle_result = diagnose_seasonal_radius_and_angle(df)
        radius_angle_path = paths.output_dir / "seasonal_encoding_radius_angle.csv"
        radius_angle_result.to_csv(radius_angle_path, index=False)
        logger.info("Saved: %s", radius_angle_path)

    logger.info(
        "\nCLIMATOLOGY RECONSTRUCTION RESULTS\n%s", climatology_result.to_string(index=False)
    )
    logger.info("\nSEASONAL ENCODING RESULTS\n%s", seasonal_result.to_string(index=False))
    if year_trend_result is not None:
        logger.info(
            "\nCLIMATOLOGY YEAR-TREND (evidence for expanding-window vs. leap-day-artifact "
            "hypothesis)\n"
            "See saved CSV for full year-by-year table; check the logged correlation(year, "
            "mean_abs_diff) above."
        )
    if shift_search_result is not None:
        logger.info(
            "\nSEASONAL ENCODING SHIFT-SEARCH RESULTS\n%s",
            shift_search_result.to_string(index=False),
        )
    logger.info("Saved: %s", climatology_path)
    logger.info("Saved: %s", seasonal_path)
    logger.info(
        "\nThis script produced EVIDENCE only. The provenance registry has NOT been "
        "modified -- update configs/feature_provenance_registry.csv manually based "
        "on the recommended_status columns above, as a deliberate adjudication step."
    )

    return climatology_result, seasonal_result, year_trend_result, shift_search_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env_root = os.environ.get(DATA_ROOT_ENV_VAR)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=Path(env_root) if env_root else None)
    parser.add_argument("--input-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "provenance")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        input_path = resolve_input_path(args.input_path, args.data_root)
        paths = Paths(input=input_path, output_dir=args.output_dir)
        run(paths)
    except ProvenanceConfirmationError as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
