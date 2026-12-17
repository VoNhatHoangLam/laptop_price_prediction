"""Centralized constants for the StratifiedGroupKFold dual-folder split pipeline.

Adapted for laptop_price_prediction/data/processed:
- Uses relative package namespace `split_pipeline` to avoid conflicts.
- Defaults output directory to `splits_out/` so existing `original_columns/` and `with_flags/` are untouched.
- Uses ratio-based quality gates so the pipeline keeps working if laptops_normalized.csv is updated.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. StratifiedGroupKFold Split Constants
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
N_SPLITS_SGKF: int = 20
N_PRICE_DECILES: int = 10

TEST_FOLDS: tuple[int, ...] = (0, 1, 2)
VALID_FOLDS: tuple[int, ...] = (3, 4, 5)
TRAIN_FOLDS: tuple[int, ...] = tuple(range(6, 20))

# Quality Gate Bounds (ratio-based, works for any dataset size)
TRAIN_RATIO_BOUNDS: tuple[float, float] = (0.685, 0.715)
VALID_RATIO_BOUNDS: tuple[float, float] = (0.140, 0.160)
TEST_RATIO_BOUNDS: tuple[float, float] = (0.140, 0.160)
MAX_CONDITION_DIFF: float = 0.015
MAX_KS_STAT: float = 0.030
MAX_MEDIAN_REL_DIFF: float = 0.050

# ---------------------------------------------------------------------------
# 2. Schemas (16 Original Columns + 11 Binary Flags = 27 Columns)
# ---------------------------------------------------------------------------
RAW_16_COLS: list[str] = [
    "price_vnd",
    "brand",
    "cpu_model",
    "cpu_model_normalized",
    "ram_gb",
    "ssd_gb",
    "hdd_gb",
    "gpu_model",
    "gpu_model_normalized",
    "gpu_vram_gb",
    "screen_size_in",
    "screen_width_px",
    "screen_height_px",
    "condition_type",
    "cosmetic_condition",
    "cosmetic_condition_group",
]

GROUP_HW_10_COLS: list[str] = [
    "brand",
    "cpu_model_normalized",
    "ram_gb",
    "ssd_gb",
    "hdd_gb",
    "gpu_model_normalized",
    "gpu_vram_gb",
    "screen_size_in",
    "screen_width_px",
    "screen_height_px",
]

FLAG_11_COLS: list[str] = [
    "cpu_is_missing",
    "ram_is_missing",
    "storage_is_missing",
    "gpu_is_missing",
    "gpu_vram_is_missing",
    "screen_size_is_missing",
    "screen_res_is_missing",
    "cosmetic_is_missing",
    "has_repair_note",
    "has_battery_note",
    "has_severe_defect_note",
]

EXPECTED_27_COLS: list[str] = RAW_16_COLS + FLAG_11_COLS

# ---------------------------------------------------------------------------
# 3. Deterministic Non-Capturing Regexes for Used-Laptop Condition Flags
# ---------------------------------------------------------------------------
REGEX_REPAIR: str = (
    r"(?i)(?:sửa chữa|thay thế linh kiện|thay linh kiện|thay main|đã được bảo hành)"
)
REGEX_BATTERY: str = (
    r"(?i)(?:hiệu suất pin không bằng|chai pin|pin kém|pin yếu)"
)
REGEX_SEVERE: str = (
    r"(?i)(?:hở màn hình|mẻ cạnh|nổ sơn|bở nát|cấn móp nhiều)"
)
