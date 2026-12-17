"""Cross-validate original_columns/ and with_flags/ against all 14 contract assertions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from split_pipeline.config import (
    EXPECTED_27_COLS,
    FLAG_11_COLS,
    MAX_CONDITION_DIFF,
    MAX_KS_STAT,
    MAX_MEDIAN_REL_DIFF,
    RAW_16_COLS,
    TEST_RATIO_BOUNDS,
    TRAIN_RATIO_BOUNDS,
    VALID_RATIO_BOUNDS,
)
from split_pipeline.export_with_flags import append_training_flags
from split_pipeline.io_check import load_verified_clean_csv


def run_all_split_assertions(
    raw_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    orig_splits: dict[str, pd.DataFrame],
    flag_splits: dict[str, pd.DataFrame],
) -> list[str]:
    """Execute all 14 mandatory split assertions dynamically matched to raw_df."""
    n_rows = len(raw_df)
    passed: list[str] = []

    # ASSERT 01: Manifest completeness, 0..N-1 index, 16-char hex SHA-1
    assert len(manifest_df) == n_rows
    assert list(manifest_df.columns) == ["orig_row_index", "spec_group_id", "split"]
    assert (manifest_df["orig_row_index"].to_numpy() == np.arange(n_rows)).all()
    assert manifest_df["spec_group_id"].astype(str).str.match(r"^[0-9a-f]{16}$").all()
    assert set(manifest_df["split"].unique()) == {"train", "valid", "test"}
    passed.append("ASSERT_01_MANIFEST_COMPLETENESS")

    # ASSERT 02: Zero spec_group_id overlap between train / valid / test
    g_tr = set(manifest_df.loc[manifest_df["split"] == "train", "spec_group_id"])
    g_va = set(manifest_df.loc[manifest_df["split"] == "valid", "spec_group_id"])
    g_te = set(manifest_df.loc[manifest_df["split"] == "test", "spec_group_id"])
    assert len(g_tr & g_va) == 0, "spec_group_id overlap between train and valid"
    assert len(g_tr & g_te) == 0, "spec_group_id overlap between train and test"
    assert len(g_va & g_te) == 0, "spec_group_id overlap between valid and test"
    passed.append("ASSERT_02_ZERO_GROUP_OVERLAP")

    # ASSERT 03: 100% row conservation across both folders
    assert sum(len(df) for df in orig_splits.values()) == n_rows
    assert sum(len(df) for df in flag_splits.values()) == n_rows
    for s in ("train", "valid", "test"):
        expected_n = int((manifest_df["split"] == s).sum())
        assert len(orig_splits[s]) == expected_n and len(flag_splits[s]) == expected_n
    passed.append("ASSERT_03_ROW_CONSERVATION")

    # ASSERT 04: Exact column schemas (16 cols vs 27 cols)
    for s in ("train", "valid", "test"):
        assert list(orig_splits[s].columns) == RAW_16_COLS
        assert list(flag_splits[s].columns) == EXPECTED_27_COLS
    passed.append("ASSERT_04_EXACT_SCHEMAS")

    # ASSERT 05: 1-1 sync on 16 original columns between Folder 1 and Folder 2
    for s in ("train", "valid", "test"):
        df_a = orig_splits[s]
        df_b = flag_splits[s][RAW_16_COLS]
        for col in RAW_16_COLS:
            assert (df_a[col].isna() == df_b[col].isna()).all(), f"NaN mismatch on {col} in {s}"
            mask = df_a[col].notna()
            if pd.api.types.is_float_dtype(df_a[col]):
                assert np.allclose(df_a.loc[mask, col], df_b.loc[mask, col], atol=1e-12)
            else:
                assert (df_a.loc[mask, col].astype(str) == df_b.loc[mask, col].astype(str)).all()
    passed.append("ASSERT_05_DUAL_FOLDER_1_TO_1_SYNC")

    # ASSERT 06: Exact NaN count preservation per original column
    orig_concat = pd.concat(
        [orig_splits["train"], orig_splits["valid"], orig_splits["test"]], ignore_index=True
    )
    for col in RAW_16_COLS:
        assert int(orig_concat[col].isna().sum()) == int(raw_df[col].isna().sum())
    passed.append("ASSERT_06_EXACT_NAN_PRESERVATION")

    # ASSERT 07: Split proportions 70 / 15 / 15 (±1.5%)
    r_tr = len(orig_splits["train"]) / n_rows
    r_va = len(orig_splits["valid"]) / n_rows
    r_te = len(orig_splits["test"]) / n_rows
    assert TRAIN_RATIO_BOUNDS[0] <= r_tr <= TRAIN_RATIO_BOUNDS[1]
    assert VALID_RATIO_BOUNDS[0] <= r_va <= VALID_RATIO_BOUNDS[1]
    assert TEST_RATIO_BOUNDS[0] <= r_te <= TEST_RATIO_BOUNDS[1]
    passed.append("ASSERT_07_SPLIT_PROPORTIONS")

    # ASSERT 08: condition_type balance (< 1.5% pairwise diff)
    p_new = {
        s: float((orig_splits[s]["condition_type"] == "new").mean())
        for s in ("train", "valid", "test")
    }
    assert abs(p_new["train"] - p_new["valid"]) < MAX_CONDITION_DIFF
    assert abs(p_new["train"] - p_new["test"]) < MAX_CONDITION_DIFF
    assert abs(p_new["valid"] - p_new["test"]) < MAX_CONDITION_DIFF
    passed.append("ASSERT_08_CONDITION_BALANCE")

    # ASSERT 09: log1p(price_vnd) KS-stat < 0.030
    lp_tr = np.log1p(orig_splits["train"]["price_vnd"].to_numpy(dtype=np.float64))
    lp_va = np.log1p(orig_splits["valid"]["price_vnd"].to_numpy(dtype=np.float64))
    lp_te = np.log1p(orig_splits["test"]["price_vnd"].to_numpy(dtype=np.float64))
    assert ks_2samp(lp_tr, lp_va).statistic < MAX_KS_STAT
    assert ks_2samp(lp_tr, lp_te).statistic < MAX_KS_STAT
    passed.append("ASSERT_09_KS_LOG_PRICE_ALIGNMENT")

    # ASSERT 10: Median price relative diff < 5.0%
    med_tr = float(orig_splits["train"]["price_vnd"].median())
    assert abs(float(orig_splits["valid"]["price_vnd"].median()) - med_tr) / med_tr < MAX_MEDIAN_REL_DIFF
    assert abs(float(orig_splits["test"]["price_vnd"].median()) - med_tr) / med_tr < MAX_MEDIAN_REL_DIFF
    passed.append("ASSERT_10_MEDIAN_PRICE_ALIGNMENT")

    # ASSERT 11: 11 flag columns have 0 NaN and values in {0, 1}
    flag_concat = pd.concat(
        [flag_splits["train"], flag_splits["valid"], flag_splits["test"]], ignore_index=True
    )
    assert int(flag_concat[FLAG_11_COLS].isna().sum().sum()) == 0
    for fcol in FLAG_11_COLS:
        assert set(flag_concat[fcol].unique()).issubset({0, 1})
    passed.append("ASSERT_11_FLAGS_NO_NAN_BINARY")

    # ASSERT 12: Exact flag totals match raw_df flag computation
    expected_flagged = append_training_flags(raw_df)
    for fcol in FLAG_11_COLS:
        assert int(flag_concat[fcol].sum()) == int(expected_flagged[fcol].sum())
    passed.append("ASSERT_12_EXACT_FLAG_TOTALS")

    # ASSERT 13: Logical consistency between *_is_missing flags and raw NaNs
    assert (flag_concat["cpu_is_missing"] == flag_concat["cpu_model_normalized"].isna().astype(int)).all()
    assert (flag_concat["ram_is_missing"] == flag_concat["ram_gb"].isna().astype(int)).all()
    assert (flag_concat["storage_is_missing"] == (flag_concat["ssd_gb"].isna() | flag_concat["hdd_gb"].isna()).astype(int)).all()
    assert (flag_concat["gpu_is_missing"] == flag_concat["gpu_model_normalized"].isna().astype(int)).all()
    assert (flag_concat["gpu_vram_is_missing"] == flag_concat["gpu_vram_gb"].isna().astype(int)).all()
    assert (flag_concat["screen_size_is_missing"] == flag_concat["screen_size_in"].isna().astype(int)).all()
    assert (flag_concat["screen_res_is_missing"] == (flag_concat["screen_width_px"].isna() | flag_concat["screen_height_px"].isna()).astype(int)).all()
    passed.append("ASSERT_13_MISSING_FLAG_CONSISTENCY")

    # ASSERT 14: New laptops must have all 4 used-only flags equal to 0
    new_flags = flag_concat[flag_concat["condition_type"] == "new"]
    for ucol in ("cosmetic_is_missing", "has_repair_note", "has_battery_note", "has_severe_defect_note"):
        assert int(new_flags[ucol].sum()) == 0
    passed.append("ASSERT_14_NEW_LAPTOP_FLAG_CONSTRAINT")

    return passed


def validate_all_outputs(input_csv: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Load all artifacts from out_dir, run 14 assertions, and write split_audit_report.json."""
    base = Path(out_dir)
    raw_df = load_verified_clean_csv(input_csv)
    n_rows = len(raw_df)

    manifest_df = pd.read_csv(
        base / "split_manifest.csv",
        dtype={"orig_row_index": "int64", "spec_group_id": "string", "split": "string"},
        encoding="utf-8-sig",
    )
    orig_splits = {
        s: pd.read_csv(base / "original_columns" / f"{s}.csv", encoding="utf-8-sig")
        for s in ("train", "valid", "test")
    }
    flag_splits = {
        s: pd.read_csv(base / "with_flags" / f"{s}.csv", encoding="utf-8-sig")
        for s in ("train", "valid", "test")
    }

    passed = run_all_split_assertions(raw_df, manifest_df, orig_splits, flag_splits)

    diag_path = base / "split_diagnostics.json"
    split_diag: dict[str, Any] | None = None
    if diag_path.exists():
        with diag_path.open("r", encoding="utf-8") as f:
            split_diag = json.load(f)

    orig_concat = pd.concat(
        [orig_splits["train"], orig_splits["valid"], orig_splits["test"]], ignore_index=True
    )
    report: dict[str, Any] = {
        "all_14_assertions_passed": len(passed) == 14,
        "assertions_passed_count": len(passed),
        "assertions_passed_list": passed,
        "total_rows": n_rows,
        "split_sizes": {s: int(len(orig_splits[s])) for s in ("train", "valid", "test")},
        "split_ratios": {s: round(len(orig_splits[s]) / n_rows, 6) for s in ("train", "valid", "test")},
        "nan_preservation_16_cols": {
            col: {
                "raw_input_nan": int(raw_df[col].isna().sum()),
                "exported_total_nan": int(orig_concat[col].isna().sum()),
            }
            for col in RAW_16_COLS
        },
        "flag_counts_by_split": {
            s: {fcol: int(flag_splits[s][fcol].sum()) for fcol in FLAG_11_COLS}
            for s in ("train", "valid", "test")
        },
        "split_diagnostics": split_diag,
    }

    audit_path = base / "split_audit_report.json"
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    assert report["all_14_assertions_passed"] is True
    return report


def main(argv: list[str] | None = None) -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Validate dual-folder splits against 14 assertions.")
    parser.add_argument("--input", type=str, default=str(base_dir / "laptops_normalized.csv"))
    parser.add_argument("--out-dir", type=str, default=str(base_dir / "splits_out"))
    args = parser.parse_args(argv)

    report = validate_all_outputs(args.input, args.out_dir)
    print(f"[VALIDATE] {report['assertions_passed_count']}/14 assertions PASSED -> {Path(args.out_dir) / 'split_audit_report.json'}")


if __name__ == "__main__":
    main()
