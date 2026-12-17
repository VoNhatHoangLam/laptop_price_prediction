"""Export Folder 1 (original_columns/) preserving exact 16 original columns and NaNs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from split_pipeline.config import RAW_16_COLS
from split_pipeline.io_check import load_verified_clean_csv


def export_original_splits(
    df_raw: pd.DataFrame,
    manifest_df: pd.DataFrame,
    out_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """Slice df_raw using split_manifest.csv without modifying any value, NaN, or column."""
    n_rows = len(df_raw)
    assert len(manifest_df) == n_rows, f"Row count mismatch: raw={n_rows}, manifest={len(manifest_df)}"
    assert (manifest_df["orig_row_index"].to_numpy() == np.arange(n_rows)).all()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "valid", "test"):
        mask = (manifest_df["split"] == split_name).to_numpy()
        sub_df = df_raw.loc[mask, RAW_16_COLS].copy().reset_index(drop=True)
        sub_df.to_csv(out_path / f"{split_name}.csv", index=False, encoding="utf-8-sig")
        splits[split_name] = sub_df

    verify_original_exports(df_raw, splits, out_path)
    return splits


def verify_original_exports(
    df_raw: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    n_rows = len(df_raw)
    for split_name in ("train", "valid", "test"):
        fpath = out_path / f"{split_name}.csv"
        assert fpath.exists(), f"Missing exported file: {fpath}"
        assert list(splits[split_name].columns) == RAW_16_COLS

    assert sum(len(sdf) for sdf in splits.values()) == n_rows

    concat_df = pd.concat([splits["train"], splits["valid"], splits["test"]], ignore_index=True)
    for col in RAW_16_COLS:
        assert int(concat_df[col].isna().sum()) == int(df_raw[col].isna().sum())


def main(argv: list[str] | None = None) -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export 16-column train/valid/test CSVs.")
    parser.add_argument("--input", type=str, default=str(base_dir / "laptops_normalized.csv"))
    parser.add_argument("--manifest", type=str, default=str(base_dir / "splits_out" / "split_manifest.csv"))
    parser.add_argument("--out-dir", type=str, default=str(base_dir / "splits_out" / "original_columns"))
    args = parser.parse_args(argv)

    df_raw = load_verified_clean_csv(args.input)
    manifest_df = pd.read_csv(
        args.manifest,
        dtype={"orig_row_index": "int64", "spec_group_id": "string", "split": "string"},
        encoding="utf-8-sig",
    )
    export_original_splits(df_raw, manifest_df, args.out_dir)
    print(f"[ORIGINAL] Exported 16-col splits -> {args.out_dir}")


if __name__ == "__main__":
    main()
