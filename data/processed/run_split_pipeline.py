"""Single-command dual-folder StratifiedGroupKFold split pipeline for laptop_price_prediction.

Can be executed from ANY working directory:
    python data/processed/run_split_pipeline.py --verify-reproducibility
or from inside data/processed/:
    python run_split_pipeline.py --verify-reproducibility

By default reads `laptops_normalized.csv` next to this script and writes into
`splits_out/` (so existing `original_columns/` and `with_flags/` are never overwritten).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure local `split_pipeline` package is importable regardless of current working directory
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from split_pipeline.config import RANDOM_STATE
from split_pipeline.export_original import export_original_splits
from split_pipeline.export_with_flags import append_training_flags, export_flagged_splits
from split_pipeline.io_check import build_input_check_report, load_verified_clean_csv
from split_pipeline.sgkf_splitter import create_split_manifest
from split_pipeline.validate_splits import validate_all_outputs

BYTE_IDENTICAL_TARGETS: tuple[str, ...] = (
    "split_manifest.csv",
    "original_columns/train.csv",
    "original_columns/valid.csv",
    "original_columns/test.csv",
    "with_flags/train.csv",
    "with_flags/valid.csv",
    "with_flags/test.csv",
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute_split_pipeline(
    input_csv: str | Path,
    output_dir: str | Path,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute full 5-stage dual-folder StratifiedGroupKFold split pipeline."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Stage 1: Read-only input schema check
    s = time.perf_counter()
    df_raw = load_verified_clean_csv(input_csv)
    input_report = build_input_check_report(df_raw)
    with (out_path / "stage0_input_check.json").open("w", encoding="utf-8") as f:
        json.dump(input_report, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[STAGE-01] Input verified ({df_raw.shape[0]}x{df_raw.shape[1]}) in {time.perf_counter() - s:.2f}s")

    # Stage 2: spec_group_id + StratifiedGroupKFold(20) manifest
    s = time.perf_counter()
    manifest_df, split_diag = create_split_manifest(df_raw, random_state=RANDOM_STATE)
    manifest_df.to_csv(out_path / "split_manifest.csv", index=False, encoding="utf-8-sig")
    with (out_path / "split_diagnostics.json").open("w", encoding="utf-8") as f:
        json.dump(split_diag, f, ensure_ascii=False, indent=2)
    if verbose:
        sz = split_diag["split_sizes"]
        print(
            f"[STAGE-02] StratifiedGroupKFold manifest (train={sz['train']}, valid={sz['valid']}, "
            f"test={sz['test']}, overlap=0) in {time.perf_counter() - s:.2f}s"
        )

    # Stage 3: Export Folder 1 (16 original columns)
    s = time.perf_counter()
    export_original_splits(df_raw, manifest_df, out_path / "original_columns")
    if verbose:
        print(f"[STAGE-03] Exported Folder 1 (original_columns/, 16 cols) in {time.perf_counter() - s:.2f}s")

    # Stage 4: Export Folder 2 (16 original columns + 11 flags = 27 cols)
    s = time.perf_counter()
    df_flagged = append_training_flags(df_raw)
    export_flagged_splits(df_flagged, manifest_df, out_path / "with_flags")
    if verbose:
        print(f"[STAGE-04] Exported Folder 2 (with_flags/, 27 cols) in {time.perf_counter() - s:.2f}s")

    # Stage 5: Cross-validate both folders against all 14 contract assertions
    s = time.perf_counter()
    audit_report = validate_all_outputs(input_csv, out_path)
    if verbose:
        print(
            f"[STAGE-05] Validated {audit_report['assertions_passed_count']}/14 assertions "
            f"in {time.perf_counter() - s:.2f}s"
        )
        print(f"[DONE]     Total runtime: {time.perf_counter() - t0:.2f}s")

    return audit_report


def verify_byte_reproducibility(input_csv: str | Path, primary_out_dir: str | Path) -> None:
    """Re-run pipeline into a temp dir and assert 100% byte-identical SHA-256 across all 7 CSVs."""
    primary = Path(primary_out_dir)
    with tempfile.TemporaryDirectory(prefix="sgkf_repro_") as tmp_dir_str:
        tmp_out = Path(tmp_dir_str)
        execute_split_pipeline(input_csv, tmp_out, verbose=False)

        for rel_path in BYTE_IDENTICAL_TARGETS:
            hash_a = _file_sha256(primary / rel_path)
            hash_b = _file_sha256(tmp_out / rel_path)
            assert hash_a == hash_b, (
                f"Byte-level reproducibility failed for {rel_path}: {hash_a} != {hash_b}"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Single-command dual-folder StratifiedGroupKFold split pipeline."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(BASE_DIR / "laptops_normalized.csv"),
        help="Path to clean 16-column laptops_normalized.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR / "splits_out"),
        help="Output directory (defaults to data/processed/splits_out to avoid overwriting existing folders).",
    )
    parser.add_argument(
        "--verify-reproducibility",
        action="store_true",
        help="Run pipeline a second time in a temp directory and verify 100% byte-identical SHA-256.",
    )
    args = parser.parse_args(argv)

    report = execute_split_pipeline(args.input, args.output_dir, verbose=True)

    if args.verify_reproducibility:
        s = time.perf_counter()
        verify_byte_reproducibility(args.input, args.output_dir)
        print(f"[REPRO]    Byte-level SHA-256 check passed in {time.perf_counter() - s:.2f}s")
        print("REPRODUCIBILITY VERIFIED (100% BYTE-IDENTICAL)")

    out_path = Path(args.output_dir)
    print("=== FINAL DUAL-FOLDER SPLIT SUMMARY ===")
    print(f"Input file        : {Path(args.input)}")
    print(f"Split sizes       : {report['split_sizes']} (total={report['total_rows']})")
    print(f"Folder 1 (16 cols): {out_path / 'original_columns'}")
    print(f"Folder 2 (27 cols): {out_path / 'with_flags'}")
    print(f"Audit report      : {out_path / 'split_audit_report.json'}")


if __name__ == "__main__":
    main()
