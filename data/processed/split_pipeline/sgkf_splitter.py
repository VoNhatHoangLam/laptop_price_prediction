"""Compute 10-col hardware spec_group_id and single-pass StratifiedGroupKFold(20) split manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedGroupKFold

from split_pipeline.config import (
    GROUP_HW_10_COLS,
    MAX_CONDITION_DIFF,
    MAX_KS_STAT,
    MAX_MEDIAN_REL_DIFF,
    N_PRICE_DECILES,
    N_SPLITS_SGKF,
    RANDOM_STATE,
    TEST_FOLDS,
    TEST_RATIO_BOUNDS,
    TRAIN_RATIO_BOUNDS,
    VALID_FOLDS,
    VALID_RATIO_BOUNDS,
)
from split_pipeline.io_check import load_verified_clean_csv


def build_spec_group_id(df: pd.DataFrame) -> pd.Series:
    """Compute deterministic 16-char lowercase hex SHA-1 hardware signature over GROUP_HW_10_COLS."""
    parts: list[pd.Series] = []
    for col in GROUP_HW_10_COLS:
        if pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].map(lambda x: "__NA__" if pd.isna(x) else f"{float(x):.2f}")
        else:
            s = df[col].fillna("__NA__").astype(str).str.strip().str.lower()
        parts.append(s)

    joined = parts[0]
    for p in parts[1:]:
        joined = joined + "|" + p

    return joined.map(lambda sig: hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16])


def create_split_manifest(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run single-pass StratifiedGroupKFold(20) and build split_manifest + diagnostics."""
    work = df.copy().reset_index(drop=True)
    n_total = len(work)

    spec_group_id = build_spec_group_id(work)

    price_decile = work.groupby("condition_type")["price_vnd"].transform(
        lambda s: pd.qcut(np.log1p(s), q=N_PRICE_DECILES, labels=False, duplicates="drop")
    )
    strat_key = work["condition_type"].astype(str) + "_" + price_decile.astype(int).astype(str)

    sgkf = StratifiedGroupKFold(
        n_splits=N_SPLITS_SGKF,
        shuffle=True,
        random_state=random_state,
    )
    fold_ids = np.full(n_total, -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(work, y=strat_key, groups=spec_group_id)):
        fold_ids[val_idx] = fold_idx

    assert (fold_ids >= 0).all(), "Unassigned fold_id detected"

    split_labels = np.where(
        np.isin(fold_ids, TEST_FOLDS),
        "test",
        np.where(np.isin(fold_ids, VALID_FOLDS), "valid", "train"),
    )

    manifest_df = pd.DataFrame(
        {
            "orig_row_index": np.arange(n_total, dtype=np.int64),
            "spec_group_id": spec_group_id.astype("string"),
            "split": pd.Series(split_labels, dtype="string"),
        }
    )

    tr_mask = manifest_df["split"] == "train"
    va_mask = manifest_df["split"] == "valid"
    te_mask = manifest_df["split"] == "test"

    g_tr = set(manifest_df.loc[tr_mask, "spec_group_id"])
    g_va = set(manifest_df.loc[va_mask, "spec_group_id"])
    g_te = set(manifest_df.loc[te_mask, "spec_group_id"])

    p_new = {
        "full": float((work["condition_type"] == "new").mean()),
        "train": float((work.loc[tr_mask, "condition_type"] == "new").mean()),
        "valid": float((work.loc[va_mask, "condition_type"] == "new").mean()),
        "test": float((work.loc[te_mask, "condition_type"] == "new").mean()),
    }
    max_cond_diff = max(
        abs(p_new["train"] - p_new["valid"]),
        abs(p_new["train"] - p_new["test"]),
        abs(p_new["valid"] - p_new["test"]),
    )

    lp_tr = np.log1p(work.loc[tr_mask, "price_vnd"].to_numpy(dtype=np.float64))
    lp_va = np.log1p(work.loc[va_mask, "price_vnd"].to_numpy(dtype=np.float64))
    lp_te = np.log1p(work.loc[te_mask, "price_vnd"].to_numpy(dtype=np.float64))
    ks_tv = ks_2samp(lp_tr, lp_va)
    ks_tt = ks_2samp(lp_tr, lp_te)

    med_tr = float(work.loc[tr_mask, "price_vnd"].median())
    med_va = float(work.loc[va_mask, "price_vnd"].median())
    med_te = float(work.loc[te_mask, "price_vnd"].median())

    diagnostics: dict[str, Any] = {
        "random_state": int(random_state),
        "n_splits_sgkf": int(N_SPLITS_SGKF),
        "total_rows": int(n_total),
        "total_unique_spec_groups": int(spec_group_id.nunique()),
        "max_group_size": int(spec_group_id.value_counts().iloc[0]),
        "split_sizes": {
            "train": int(tr_mask.sum()),
            "valid": int(va_mask.sum()),
            "test": int(te_mask.sum()),
        },
        "split_ratios": {
            "train": round(float(tr_mask.mean()), 6),
            "valid": round(float(va_mask.mean()), 6),
            "test": round(float(te_mask.mean()), 6),
        },
        "unique_spec_groups": {
            "train": int(len(g_tr)),
            "valid": int(len(g_va)),
            "test": int(len(g_te)),
        },
        "spec_group_overlap": {
            "train_valid": int(len(g_tr & g_va)),
            "train_test": int(len(g_tr & g_te)),
            "valid_test": int(len(g_va & g_te)),
        },
        "condition_new_share": {
            **{k: round(v, 6) for k, v in p_new.items()},
            "max_pairwise_diff": round(float(max_cond_diff), 6),
        },
        "ks_log_price": {
            "train_vs_valid_stat": round(float(ks_tv.statistic), 6),
            "train_vs_valid_pvalue": round(float(ks_tv.pvalue), 6),
            "train_vs_test_stat": round(float(ks_tt.statistic), 6),
            "train_vs_test_pvalue": round(float(ks_tt.pvalue), 6),
        },
        "median_price_vnd": {
            "train": med_tr,
            "valid": med_va,
            "test": med_te,
        },
        "median_rel_diff_vs_train": {
            "valid": round(abs(med_va - med_tr) / med_tr, 6),
            "test": round(abs(med_te - med_tr) / med_tr, 6),
        },
    }

    verify_manifest_assertions(manifest_df, diagnostics, expected_rows=n_total)
    return manifest_df, diagnostics


def verify_manifest_assertions(
    manifest_df: pd.DataFrame,
    diagnostics: dict[str, Any],
    expected_rows: int,
) -> None:
    """Enforce ratio-based split quality gates."""
    assert len(manifest_df) == expected_rows
    assert list(manifest_df.columns) == ["orig_row_index", "spec_group_id", "split"]
    assert (manifest_df["orig_row_index"].to_numpy() == np.arange(expected_rows)).all()
    assert manifest_df["spec_group_id"].astype(str).str.match(r"^[0-9a-f]{16}$").all()
    assert set(manifest_df["split"].unique()) == {"train", "valid", "test"}

    ratios = diagnostics["split_ratios"]
    assert TRAIN_RATIO_BOUNDS[0] <= ratios["train"] <= TRAIN_RATIO_BOUNDS[1], f"Train ratio out of bounds: {ratios}"
    assert VALID_RATIO_BOUNDS[0] <= ratios["valid"] <= VALID_RATIO_BOUNDS[1], f"Valid ratio out of bounds: {ratios}"
    assert TEST_RATIO_BOUNDS[0] <= ratios["test"] <= TEST_RATIO_BOUNDS[1], f"Test ratio out of bounds: {ratios}"

    ov = diagnostics["spec_group_overlap"]
    assert ov["train_valid"] == 0 and ov["train_test"] == 0 and ov["valid_test"] == 0, (
        f"spec_group_id overlap detected: {ov}"
    )

    max_diff = diagnostics["condition_new_share"]["max_pairwise_diff"]
    assert max_diff < MAX_CONDITION_DIFF, f"condition_type pairwise diff {max_diff:.4f} >= {MAX_CONDITION_DIFF}"

    ks = diagnostics["ks_log_price"]
    assert ks["train_vs_valid_stat"] < MAX_KS_STAT and ks["train_vs_test_stat"] < MAX_KS_STAT, (
        f"KS-statistic >= {MAX_KS_STAT}: {ks}"
    )

    med_diff = diagnostics["median_rel_diff_vs_train"]
    assert med_diff["valid"] < MAX_MEDIAN_REL_DIFF and med_diff["test"] < MAX_MEDIAN_REL_DIFF, (
        f"Median relative diff >= {MAX_MEDIAN_REL_DIFF}: {med_diff}"
    )


def main(argv: list[str] | None = None) -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build StratifiedGroupKFold split manifest.")
    parser.add_argument("--input", type=str, default=str(base_dir / "laptops_normalized.csv"))
    parser.add_argument("--out-manifest", type=str, default=str(base_dir / "splits_out" / "split_manifest.csv"))
    parser.add_argument("--out-diag", type=str, default=str(base_dir / "splits_out" / "split_diagnostics.json"))
    args = parser.parse_args(argv)

    df = load_verified_clean_csv(args.input)
    manifest_df, diagnostics = create_split_manifest(df, random_state=RANDOM_STATE)

    manifest_path = Path(args.out_manifest)
    diag_path = Path(args.out_diag)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    with diag_path.open("w", encoding="utf-8") as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    print(f"[SGKF] Manifest saved -> {manifest_path} ({diagnostics['split_sizes']})")


if __name__ == "__main__":
    main()
