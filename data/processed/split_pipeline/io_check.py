"""Read-only input schema verification for laptops_normalized.csv (16 columns)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from split_pipeline.config import RAW_16_COLS


def load_verified_clean_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load laptops_normalized.csv (UTF-8) and enforce 16-column input contract."""
    path = Path(csv_path)
    assert path.exists(), f"Input CSV not found: {path}"

    df = pd.read_csv(path, encoding="utf-8")

    assert len(df) > 0, "Input CSV is empty"
    assert list(df.columns) == RAW_16_COLS, (
        f"Column schema mismatch.\nExpected ({len(RAW_16_COLS)}): {RAW_16_COLS}\nGot ({len(df.columns)}): {list(df.columns)}"
    )

    for col in ("price_vnd", "brand", "condition_type"):
        null_cnt = int(df[col].isna().sum())
        assert null_cnt == 0, f"Forbidden NaN in '{col}': {null_cnt}"

    cond_values = set(df["condition_type"].astype(str).unique())
    assert cond_values == {"new", "used"}, (
        f"Unexpected condition_type values: {cond_values}"
    )

    swapped_cnt = int(
        (
            df["screen_width_px"].notna()
            & df["screen_height_px"].notna()
            & (df["screen_width_px"] < df["screen_height_px"])
        ).sum()
    )
    assert swapped_cnt == 0, f"Found {swapped_cnt} inverted screen_width_px < screen_height_px rows"

    return df


def build_input_check_report(df: pd.DataFrame) -> dict[str, Any]:
    """Build read-only summary statistics for stage0_input_check.json."""
    return {
        "row_count": int(df.shape[0]),
        "col_count": int(df.shape[1]),
        "schema_valid": True,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "condition_type_counts": {
            str(k): int(v) for k, v in df["condition_type"].value_counts().items()
        },
        "exact_duplicate_rows": int(df.duplicated(keep="first").sum()),
        "swapped_screen_rows": 0,
        "missing_counts": {col: int(df[col].isna().sum()) for col in df.columns},
        "missing_pct": {
            col: round(float(df[col].isna().mean() * 100.0), 4) for col in df.columns
        },
    }


def main(argv: list[str] | None = None) -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Verify laptops_normalized.csv schema.")
    parser.add_argument("--input", type=str, default=str(base_dir / "laptops_normalized.csv"))
    parser.add_argument("--out", type=str, default=str(base_dir / "splits_out" / "stage0_input_check.json"))
    args = parser.parse_args(argv)

    df = load_verified_clean_csv(args.input)
    report = build_input_check_report(df)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[IO-CHECK] Verified {df.shape[0]} rows x {df.shape[1]} cols -> {out_path}")


if __name__ == "__main__":
    main()
