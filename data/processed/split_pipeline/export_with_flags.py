"""Export Folder 2 (with_flags/) with 16 original columns + 11 binary flags (27 columns)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from split_pipeline.config import (
    EXPECTED_27_COLS,
    FLAG_11_COLS,
    RAW_16_COLS,
    REGEX_BATTERY,
    REGEX_REPAIR,
    REGEX_SEVERE,
)
from split_pipeline.io_check import load_verified_clean_csv


def append_training_flags(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Append 11 deterministic int8 flags without modifying any of the 16 original columns."""
    out = df_raw[RAW_16_COLS].copy()
    is_used = out["condition_type"] == "used"
    raw_cc = out["cosmetic_condition"].fillna("").astype(str)

    out["cpu_is_missing"] = out["cpu_model_normalized"].isna().astype(np.int8)
    out["ram_is_missing"] = out["ram_gb"].isna().astype(np.int8)
    out["storage_is_missing"] = (out["ssd_gb"].isna() | out["hdd_gb"].isna()).astype(np.int8)
    out["gpu_is_missing"] = out["gpu_model_normalized"].isna().astype(np.int8)
    out["gpu_vram_is_missing"] = out["gpu_vram_gb"].isna().astype(np.int8)
    out["screen_size_is_missing"] = out["screen_size_in"].isna().astype(np.int8)
    out["screen_res_is_missing"] = (
        out["screen_width_px"].isna() | out["screen_height_px"].isna()
    ).astype(np.int8)

    out["cosmetic_is_missing"] = (is_used & out["cosmetic_condition_group"].isna()).astype(np.int8)
    out["has_repair_note"] = (is_used & raw_cc.str.contains(REGEX_REPAIR, regex=True)).astype(np.int8)
    out["has_battery_note"] = (is_used & raw_cc.str.contains(REGEX_BATTERY, regex=True)).astype(np.int8)
    out["has_severe_defect_note"] = (is_used & raw_cc.str.contains(REGEX_SEVERE, regex=True)).astype(np.int8)

    return out[EXPECTED_27_COLS]


def export_flagged_splits(
    df_flagged: pd.DataFrame,
    manifest_df: pd.DataFrame,
    out_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """Slice df_flagged using split_manifest.csv and export train/valid/test CSVs."""
    n_rows = len(df_flagged)
    assert len(manifest_df) == n_rows
    assert (manifest_df["orig_row_index"].to_numpy() == np.arange(n_rows)).all()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "valid", "test"):
        mask = (manifest_df["split"] == split_name).to_numpy()
        sub_df = df_flagged.loc[mask, EXPECTED_27_COLS].copy().reset_index(drop=True)
        sub_df.to_csv(out_path / f"{split_name}.csv", index=False, encoding="utf-8-sig")
        splits[split_name] = sub_df

    verify_flagged_exports(df_flagged, splits, out_path)
    return splits


def verify_flagged_exports(
    df_flagged: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    n_rows = len(df_flagged)
    for split_name in ("train", "valid", "test"):
        fpath = out_path / f"{split_name}.csv"
        assert fpath.exists(), f"Missing exported file: {fpath}"
        assert list(splits[split_name].columns) == EXPECTED_27_COLS

    concat_df = pd.concat([splits["train"], splits["valid"], splits["test"]], ignore_index=True)
    assert len(concat_df) == n_rows
    assert int(concat_df[FLAG_11_COLS].isna().sum().sum()) == 0

    for fcol in FLAG_11_COLS:
        assert set(concat_df[fcol].unique()).issubset({0, 1})
        assert int(concat_df[fcol].sum()) == int(df_flagged[fcol].sum())


def main(argv: list[str] | None = None) -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export 27-column (16 original + 11 flags) CSVs.")
    parser.add_argument("--input", type=str, default=str(base_dir / "laptops_normalized.csv"))
    parser.add_argument("--manifest", type=str, default=str(base_dir / "splits_out" / "split_manifest.csv"))
    parser.add_argument("--out-dir", type=str, default=str(base_dir / "splits_out" / "with_flags"))
    args = parser.parse_args(argv)

    df_raw = load_verified_clean_csv(args.input)
    manifest_df = pd.read_csv(
        args.manifest,
        dtype={"orig_row_index": "int64", "spec_group_id": "string", "split": "string"},
        encoding="utf-8-sig",
    )
    df_flagged = append_training_flags(df_raw)
    export_flagged_splits(df_flagged, manifest_df, args.out_dir)
    print(f"[WITH-FLAGS] Exported 27-col splits -> {args.out_dir}")


if __name__ == "__main__":
    main()
