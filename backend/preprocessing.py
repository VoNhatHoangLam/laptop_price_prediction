from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Constants & Schema Definitions

ORIGINAL_COLUMNS: list[str] = [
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

CORE_SPEC_COLUMNS: list[str] = [
    "cpu_model_normalized",
    "ram_gb",
    "ssd_gb",
    "gpu_model_normalized",
    "screen_size_in",
    "screen_width_px",
]

RAW_TEXT_COLUMNS_TO_DROP: list[str] = [
    "cpu_model",
    "cpu_model_normalized",
    "gpu_model",
    "gpu_model_normalized",
    "cosmetic_condition",
]

CATEGORICAL_COLUMNS: list[str] = [
    "brand",
    "condition_type",
    "cosmetic_condition_group",
    "brand_condition",
    "cpu_brand",
    "cpu_line",
    "cpu_line_tier",
    "cpu_power_class",
    "cpu_line_gen",
    "cpu_parse_quality",
    "gpu_type",
    "gpu_series",
    "gpu_model_clean",
]

NUMERIC_COLUMNS: list[str] = [
    "ram_gb",
    "ssd_gb",
    "hdd_gb",
    "gpu_vram_gb",
    "screen_size_in",
    "screen_width_px",
    "screen_height_px",
    "is_new",
    "cpu_gen",
    "is_discrete_gpu",
    "apple_gpu_cores",
    "screen_megapixels",
    "screen_aspect_ratio",
    "screen_ppi",
    "has_hdd",
    "total_storage_gb",
    "cpu_is_missing",
    "ram_is_missing",
    "ssd_is_missing",
    "gpu_is_missing",
    "gpu_vram_is_missing",
    "screen_size_is_missing",
    "screen_res_is_missing",
    "cosmetic_is_missing",
    "n_missing_core_specs",
]

FEATURE_COLUMNS: list[str] = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
TARGET_COLUMNS: list[str] = ["price_vnd", "log_price_vnd"]

SEVERITY_PRIORITY: dict[str, int] = {"error": 3, "mild": 2, "watch": 1}

COMMON_SSD_SIZES: list[int] = [
    0, 32, 64, 120, 128, 240, 250, 256, 480, 500, 512,
    750, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192,
]

UNKNOWN_LABEL = "Không rõ"

INTEL_ARCHITECTURES: dict[str, str] = {
    "arrow lake": "Core Ultra",
    "meteor lake": "Core Ultra",
    "lunar lake": "Core Ultra",
    "panther lake": "Core Ultra",
    "wildcat lake": "Core (series)",
}


# Formatting Helpers (for anomaly notes matching EDA)

def _format_vnd(value: Any) -> str:
    return f"{value:,.0f}đ".replace(",", ".")


def _format_num(value: Any) -> str:
    return "thiếu" if pd.isna(value) else f"{value:g}"


# Anomaly Detection Helpers (exact 22 rules ported from eda_train.ipynb)

def _extract_cpu_tier_for_anomaly(s: Any) -> str | None:
    sl = str(s).strip().lower()
    if not sl or sl == "nan" or "đề xuất" in sl:
        return None
    m = re.search(r"\bapple\s+m([1-6])(?:\s+(pro|max|ultra))?\b", sl) or re.search(
        r"^m([1-6])(?:\s+(pro|max|ultra))?\b", sl
    )
    if m and not re.search(r"intel|amd|ryzen|core", sl):
        return f"Apple M{m.group(1)}" + ((" " + m.group(2).capitalize()) if m.group(2) else "")
    m = re.search(r"ultra\s*(?:processor\s*)?-?\s*x?\s*([579])\b", sl)
    if m:
        return f"Core Ultra {m.group(1)}"
    m = re.search(r"(?<![a-z])i([3579])(?![0-9a-z])", sl)
    if m:
        return f"Core i{m.group(1)}"
    m = re.search(r"\bcore\s*-?\s*([3579])(?![0-9a-z])", sl)
    if m and "ryzen" not in sl:
        return f"Core {m.group(1)}"
    m = re.search(r"ryzen(?:\s+ai)?\s*-?\s*([3579])\b", sl)
    if m:
        return f"Ryzen {m.group(1)}"
    if "celeron" in sl or "pentium" in sl:
        return "Celeron/Pentium"
    if "snapdragon" in sl:
        return "Snapdragon"
    return None


def _extract_intel_gen_for_anomaly(s: Any) -> float:
    m = re.search(r"i[3579][-\s]*(\d{4,5})", str(s), re.I)
    if not m:
        return np.nan
    num = m.group(1)
    g = int(num[:2]) if len(num) == 5 or num[0] == "1" else int(num[0])
    return float(g) if 1 <= g <= 14 else np.nan


def _ram_bucket_for_anomaly(r: Any) -> str | None:
    if pd.isna(r):
        return None
    if r <= 8:
        return "<=8GB"
    if r <= 16:
        return "16GB"
    if r <= 32:
        return "24-32GB"
    return ">=48GB"


def _suggest_cpu_with_brand(c: str) -> str:
    if c.startswith("Ryzen"):
        return "AMD " + c
    if c.startswith("Core"):
        return "Intel " + c
    if c.startswith("Ultra"):
        return "Intel Core " + c
    return "Intel Core " + c


def _explain_nonstandard_ssd(v: Any) -> str:
    for a in (128, 256, 512, 1024, 2048, 4096):
        for b in (8, 16, 32, 64, 128, 256, 512):
            if a + b == v:
                return f"có thể là tổng {a}GB + {b}GB (ổ chính cộng ổ phụ hoặc bộ nhớ đệm)"
    return "không khớp tổ hợp ổ thường gặp nào"


class AnomalyDetector:

    def __init__(self) -> None:
        self.high_price_thresholds_: dict[str, float] = {}
        self.tier_fences_: dict[tuple[str, str], tuple[int, float, float, float]] = {}
        self.ram_fences_: dict[tuple[str, str, str], tuple[int, float, float, float]] = {}
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "AnomalyDetector":
        df = train_df.copy()
        log_price = np.log1p(df["price_vnd"])

        # 1. High price thresholds per condition_type (Q3 + 2 * IQR on log1p(price))
        self.high_price_thresholds_ = {}
        for cond in ("new", "used"):
            g = log_price.loc[df["condition_type"] == cond]
            if len(g) > 0:
                q1, q3 = g.quantile(0.25), g.quantile(0.75)
                self.high_price_thresholds_[cond] = float(np.expm1(q3 + 2.0 * (q3 - q1)))

        # 2. CPU-tier & CPU-tier x RAM Tukey fences (1.5 * IQR on log1p(price))
        cpu_tier = df["cpu_model_normalized"].fillna("").apply(_extract_cpu_tier_for_anomaly)
        ram_bucket = df["ram_gb"].apply(_ram_bucket_for_anomaly)
        work = pd.DataFrame(
            {
                "condition_type": df["condition_type"],
                "cpu_tier_cp": cpu_tier,
                "ram_bucket_cp": ram_bucket,
                "price_vnd": df["price_vnd"],
                "log_price": log_price,
            }
        )

        self.tier_fences_ = {}
        for (cond, tier), g in work.dropna(subset=["cpu_tier_cp"]).groupby(
            ["condition_type", "cpu_tier_cp"]
        ):
            if len(g) < 8:
                continue
            q1, q3 = g["log_price"].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.tier_fences_[(str(cond), str(tier))] = (
                int(len(g)),
                float(g["price_vnd"].median()),
                float(q1 - 1.5 * iqr),
                float(q3 + 1.5 * iqr),
            )

        self.ram_fences_ = {}
        for (cond, tier, rb), g in work.dropna(
            subset=["cpu_tier_cp", "ram_bucket_cp"]
        ).groupby(["condition_type", "cpu_tier_cp", "ram_bucket_cp"]):
            if len(g) < 5:
                continue
            q1, q3 = g["log_price"].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.ram_fences_[(str(cond), str(tier), str(rb))] = (
                int(len(g)),
                float(g["price_vnd"].median()),
                float(q1 - 1.5 * iqr),
                float(q3 + 1.5 * iqr),
            )

        self.is_fitted_ = True
        return self

    def detect(self, df: pd.DataFrame, split_name: str = "train") -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("AnomalyDetector must be fitted on train before calling detect().")

        work = df.reset_index(drop=True).copy()
        ket_qua: dict[int, dict[str, list[str]]] = {}

        def add_rule(mask: pd.Series, rule_name: str, severity: str, note_fn, action: str) -> None:
            for i in work.index[mask.fillna(False)]:
                r = work.loc[i]
                entry = ket_qua.setdefault(
                    int(i), {"loai": [], "muc": [], "ghi_chu": [], "xu_ly": []}
                )
                entry["loai"].append(rule_name)
                entry["muc"].append(severity)
                entry["ghi_chu"].append(note_fn(r))
                entry["xu_ly"].append(action)

        cpu = work["cpu_model_normalized"].fillna("")
        gpu = work["gpu_model_normalized"].fillna("")

        # ---- 1. Exact duplicate rows (within this split) ----
        key_series = (
            work[ORIGINAL_COLUMNS].astype(object).fillna("NA").astype(str).apply("|".join, axis=1)
        )
        first_seen: dict[str, int] = {}
        first_idx_list: list[int] = []
        for i, k in zip(work.index, key_series):
            if k not in first_seen:
                first_seen[k] = int(i)
            first_idx_list.append(first_seen[k])
        first_idx_series = pd.Series(first_idx_list, index=work.index)
        is_dup = first_idx_series != work.index

        add_rule(
            is_dup,
            "duplicate_row",
            "error",
            lambda r: (
                f"Trùng 100% cả 16 cột với dòng {first_idx_series[r.name]} "
                f"(cùng giá {_format_vnd(r['price_vnd'])}, cùng cấu hình). "
                "Không có id/link nên có thể là 2 tin đăng khác nhau, nhưng nếu giữ cả hai "
                "thì cùng một mẫu có thể rơi vào cả fold train lẫn fold validation khi cross-validation."
            ),
            "khử trùng: giữ 1 bản (hoặc dùng GroupKFold)",
        )

        # ---- 2. Price placeholder (exact 1,000,000 VND) ----
        add_rule(
            work["price_vnd"] == 1_000_000,
            "price_placeholder",
            "error",
            lambda r: (
                f"Giá đúng 1.000.000đ (mức thấp nhất toàn bộ dữ liệu) cho máy {r['condition_type']}, "
                f"RAM {_format_num(r['ram_gb'])}GB, SSD {_format_num(r['ssd_gb'])}GB: "
                "gần như chắc chắn là giá đặt cọc/giữ chỗ, không phải giá bán."
            ),
            "loại khỏi train hoặc kiểm tra lại nguồn",
        )

        # ---- 3. New laptop under 5M ----
        is_entry_cpu = cpu.str.contains(r"Celeron|Pentium|Atom|Athlon|\bN\d{3,4}\b", regex=True)
        is_new_cheap = (work["condition_type"] == "new") & (work["price_vnd"] < 5_000_000)
        add_rule(
            is_new_cheap & ~is_entry_cpu,
            "new_price_too_low",
            "error",
            lambda r: (
                f"Máy mới giá {_format_vnd(r['price_vnd'])} nhưng CPU '{r['cpu_model_normalized']}', "
                f"RAM {_format_num(r['ram_gb'])}GB, SSD {_format_num(r['ssd_gb'])}GB: "
                "giá quá thấp so với cấu hình, nhiều khả năng là giá trả góp/trả trước chứ không phải giá bán."
            ),
            "kiểm tra thủ công; nhiều khả năng loại",
        )
        add_rule(
            is_new_cheap & is_entry_cpu,
            "new_price_low_entry_cpu",
            "watch",
            lambda r: (
                f"Máy mới giá {_format_vnd(r['price_vnd'])}; CPU '{r['cpu_model_normalized']}' "
                "thuộc dòng phổ thông giá rẻ nên mức giá này có thể hợp lệ."
            ),
            "giữ; theo dõi",
        )

        # ---- 4. High RAM (>= 32GB) with low price (< 8M) ----
        add_rule(
            (work["ram_gb"] >= 32) & (work["price_vnd"] < 8_000_000),
            "high_ram_low_price",
            "error",
            lambda r: (
                f"RAM {_format_num(r['ram_gb'])}GB nhưng giá chỉ {_format_vnd(r['price_vnd'])}: "
                "RAM từ 32GB thường đi kèm giá cao hơn nhiều, cấu hình và giá mâu thuẫn nhau."
            ),
            "kiểm tra thủ công; nhiều khả năng loại",
        )

        # ---- 5. CPU starts with ':' ----
        def note_cpu_colon(r: pd.Series) -> str:
            c = str(r["cpu_model_normalized"]).strip()
            if "Lake" in c and "Core" not in c and "Ryzen" not in c:
                content = "chỉ là tên kiến trúc/thế hệ chip của Intel"
            else:
                content = "chỉ ghi dòng chip"
            return (
                f"cpu_model = '{r['cpu_model']}': bắt đầu bằng dấu ':' (crawl lấy dư ký tự) và {content}, "
                "thiếu mã model cụ thể (vd 225H, 13420H) nên không xác định được CPU."
            )

        add_rule(
            cpu.str.match(r"^\s*:"),
            "cpu_colon_codename",
            "error",
            note_cpu_colon,
            "crawl lại cột CPU hoặc để NaN",
        )

        # ---- 6. CPU UI label ('AI Đề xuất') ----
        add_rule(
            cpu.str.contains("Đề xuất"),
            "cpu_ui_label",
            "error",
            lambda r: (
                f"cpu_model = '{r['cpu_model']}': đây có vẻ là chữ trên giao diện trang bán hàng "
                "(mục đề xuất) bị crawl nhầm vào cột CPU, không phải tên CPU."
            ),
            "đổi thành NaN hoặc crawl lại",
        )

        # ---- 7. cpu_model present but cpu_model_normalized missing ----
        add_rule(
            work["cpu_model"].notna() & work["cpu_model_normalized"].isna(),
            "cpu_norm_lost",
            "error",
            lambda r: (
                f"cpu_model = '{r['cpu_model']}' còn nguyên nhưng cpu_model_normalized bị trống: "
                "bước chuẩn hóa không nhận ra mã này nên làm mất giá trị."
            ),
            "bổ sung quy tắc chuẩn hóa cho mã này",
        )

        # ---- 8. Invalid GPU name ----
        def note_gpu_invalid(r: pd.Series) -> str:
            g = str(r["gpu_model_normalized"])
            if "RTX 6144" in g:
                hint = "6144 nhiều khả năng là VRAM (6144MB = 6GB) bị nhầm thành số hiệu GPU"
            elif "RTX 1650" in g:
                hint = "dòng RTX 1650 không tồn tại, nhiều khả năng là GTX 1650"
            else:
                hint = "dòng GTX 30xx không tồn tại, nhiều khả năng là RTX 30xx"
            return f"gpu_model_normalized = '{g}' không phải tên GPU hợp lệ: {hint}."

        add_rule(
            gpu.str.contains(r"RTX 6144|GTX 30\d0|RTX 1650", regex=True),
            "gpu_invalid_name",
            "error",
            note_gpu_invalid,
            "sửa tên GPU theo cpu/gpu_model gốc hoặc để NaN",
        )

        # ---- 9. HDD 512GB / 1280GB likely SSD ----
        add_rule(
            work["hdd_gb"].isin([512, 1280]),
            "hdd_likely_ssd",
            "error",
            lambda r: (
                f"hdd_gb = {_format_num(r['hdd_gb'])}GB (ssd_gb = {_format_num(r['ssd_gb'])}): "
                "ổ HDD 512GB/1280GB gần như không tồn tại, nhiều khả năng đây là ổ SSD bị ghi nhầm vào cột HDD."
            ),
            "kiểm tra; cân nhắc chuyển sang ssd_gb",
        )

        # ---- 10. Sparse rows ----
        missing_core_count = work[CORE_SPEC_COLUMNS].isna().sum(axis=1)

        def note_sparse(r: pd.Series) -> str:
            missing_cols = [c for c in CORE_SPEC_COLUMNS if pd.isna(r[c])]
            return (
                f"Thiếu {len(missing_cols)}/6 trường cấu hình chính ({', '.join(missing_cols)}): "
                f"quá ít thông tin để dùng, giá {_format_vnd(r['price_vnd'])}."
            )

        add_rule(missing_core_count >= 5, "sparse_row_severe", "error", note_sparse, "loại, hoặc điền lại từ nguồn")
        add_rule(missing_core_count == 4, "sparse_row", "mild", note_sparse, "giữ, thêm cờ *_is_missing")

        # ---- 11. Mild rules ----
        missing_cpu_brand = cpu.str.match(r"^i\d") | cpu.str.match(r"^(Ryzen|Ultra|Core)\b")
        add_rule(
            missing_cpu_brand,
            "cpu_missing_brand",
            "mild",
            lambda r: (
                f"cpu_model_normalized = '{r['cpu_model_normalized']}' thiếu tên hãng "
                f"(nên viết '{_suggest_cpu_with_brand(str(r['cpu_model_normalized']))}'). "
                "Ý nghĩa vẫn rõ nhưng nếu không chuẩn hóa thì cùng một CPU bị mã hóa thành hai giá trị khác nhau."
            ),
            "chuẩn hóa: thêm tên hãng",
        )

        add_rule(
            gpu.str.contains(r"nhân|nhận|lõi|Lõi|Neural", regex=True),
            "gpu_apple_core_text",
            "mild",
            lambda r: (
                f"gpu_model_normalized = '{r['gpu_model_normalized']}': ghi số nhân GPU của chip Apple "
                "chứ không phải tên GPU, nên cột này không phân biệt được GPU. "
                "Số nhân vẫn là thông tin hữu ích nếu tách ra cột riêng."
            ),
            "tách số nhân ra cột riêng, đặt loại GPU = 'Apple'",
        )

        add_rule(
            work["ssd_gb"].notna() & ~work["ssd_gb"].isin(COMMON_SSD_SIZES),
            "ssd_nonstandard",
            "mild",
            lambda r: (
                f"ssd_gb = {_format_num(r['ssd_gb'])}GB không phải mức dung lượng phổ biến: "
                f"{_explain_nonstandard_ssd(r['ssd_gb'])}."
            ),
            "chuẩn hóa về mức gần nhất hoặc để NaN",
        )

        def note_brand_issue(r: pd.Series) -> str:
            if r["brand"] == "intel":
                return "brand = 'intel': đây là hãng CPU chứ không phải hãng laptop, nên không biết hãng laptop thật."
            return (
                f"brand = 'Hãng khác': nhóm gộp các hãng nhỏ (CPU: {r['cpu_model_normalized']}), "
                "không phải tên hãng cụ thể."
            )

        add_rule(
            work["brand"].isin(["intel", "Hãng khác"]),
            "brand_label_issue",
            "mild",
            note_brand_issue,
            "chuẩn hóa: gộp thành 'Other'",
        )

        # ---- 12. Watch rules (using train-fitted thresholds) ----
        high_price_mask = work["price_vnd"] > work["condition_type"].map(self.high_price_thresholds_)
        add_rule(
            high_price_mask,
            "price_extreme_high",
            "watch",
            lambda r: (
                f"Giá {_format_vnd(r['price_vnd'])} vượt ngưỡng "
                f"{_format_vnd(self.high_price_thresholds_[r['condition_type']])} "
                f"của nhóm {r['condition_type']} (Q3 + 2×IQR trên log giá); "
                f"cấu hình RAM {_format_num(r['ram_gb'])}GB, SSD {_format_num(r['ssd_gb'])}GB, "
                f"hãng {r['brand']} nên mức giá này có thể hợp lệ."
            ),
            "giữ; theo dõi (dùng log giá / mô hình ít nhạy với outlier)",
        )

        def note_hw_extreme(r: pd.Series) -> str:
            parts: list[str] = []
            if pd.notna(r["ram_gb"]) and r["ram_gb"] >= 128:
                parts.append(f"RAM {_format_num(r['ram_gb'])}GB")
            if pd.notna(r["ssd_gb"]) and r["ssd_gb"] >= 4096:
                parts.append(f"SSD {_format_num(r['ssd_gb'])}GB")
            if pd.notna(r["gpu_vram_gb"]) and r["gpu_vram_gb"] >= 24:
                parts.append(f"VRAM {_format_num(r['gpu_vram_gb'])}GB")
            return (
                f"{', '.join(parts)}: cấu hình workstation/flagship rất hiếm; "
                f"giá {_format_vnd(r['price_vnd'])} tương xứng nên có thể hợp lệ."
            )

        add_rule(
            (work["ram_gb"] >= 128) | (work["ssd_gb"] >= 4096) | (work["gpu_vram_gb"] >= 24),
            "hardware_extreme",
            "watch",
            note_hw_extreme,
            "giữ; theo dõi",
        )

        add_rule(
            work["ram_gb"].isin([2, 6, 20]),
            "ram_rare_value",
            "watch",
            lambda r: (
                f"RAM {_format_num(r['ram_gb'])}GB hiếm gặp ở laptop (giá {_format_vnd(r['price_vnd'])}); "
                "có thể là máy rất cũ (2GB) hoặc RAM cộng gộp onboard + khe rời (vd 4+2, 8+12)."
            ),
            "giữ; kiểm tra",
        )

        add_rule(
            work["screen_size_in"].isin([10.0, 20.0]),
            "screen_size_odd",
            "watch",
            lambda r: (
                f"Màn hình {_format_num(r['screen_size_in'])} inch ít gặp ở laptop "
                f"(giá {_format_vnd(r['price_vnd'])}); có thể không phải laptop thông thường hoặc nhập sai."
            ),
            "kiểm tra",
        )

        # ---- 13. Price vs CPU tier (using train-fitted fences, only on rows not already flagged) ----
        log_price = np.log1p(work["price_vnd"])
        cpu_tier_cp = cpu.apply(_extract_cpu_tier_for_anomaly)
        cpu_gen_cp = cpu.apply(_extract_intel_gen_for_anomaly)
        ram_bucket_cp = work["ram_gb"].apply(_ram_bucket_for_anomaly)

        already_flagged = set(ket_qua.keys())
        for i in work.index:
            idx = int(i)
            if idx in already_flagged:
                continue
            r = work.loc[idx]
            tier = cpu_tier_cp.loc[idx]
            key = (str(r["condition_type"]), str(tier)) if tier is not None else None
            if key is None or key not in self.tier_fences_:
                continue
            n_t, med_t, lo_t, hi_t = self.tier_fences_[key]
            lp = float(log_price.loc[idx])
            if lo_t <= lp <= hi_t:
                continue

            is_low = lp < lo_t
            loai = "price_low_vs_cpu_tier" if is_low else "price_high_vs_cpu_tier"
            ratio = float(r["price_vnd"]) / med_t
            gen = cpu_gen_cp.loc[idx]
            rb = ram_bucket_cp.loc[idx]
            rkey = (str(r["condition_type"]), str(tier), str(rb)) if rb is not None else None

            ok_by_ram = False
            med_r: float | None = None
            if rkey is not None and rkey in self.ram_fences_:
                _, med_r, lo_r, hi_r = self.ram_fences_[rkey]
                if (is_low and lp >= lo_r and ratio >= 0.45) or ((not is_low) and lp <= hi_r):
                    ok_by_ram = True

            prefix = (
                f"Giá {_format_vnd(r['price_vnd'])} = {ratio:.2f}× trung vị {_format_vnd(med_t)} "
                f"của nhóm {r['condition_type']} / {tier} (n={n_t}); "
                f"lệch {'thấp' if is_low else 'cao'} ngoài rào 1.5×IQR."
            )
            if is_low and pd.notna(gen) and gen <= 8:
                muc = "watch"
                gc = f"{prefix} CPU thuộc thế hệ {int(gen)} (đời cũ), tier gộp nhiều đời nên giá thấp có thể hợp lệ."
                xl = "giữ; theo dõi (CPU đời cũ)"
            elif is_low and round(ratio, 2) < 0.40 and (
                r["condition_type"] == "new" or (pd.notna(gen) and gen >= 9)
            ):
                muc = "error"
                gc = (
                    f"{prefix} Giá dưới 40% trung vị và là máy mới hoặc CPU đời mới (thế hệ >= 9), "
                    "nhiều khả năng là giá trả góp/đặt cọc hoặc sai giá."
                )
                xl = "kiểm tra thủ công; nhiều khả năng loại hoặc sửa giá"
            elif is_low and r["condition_type"] == "used" and round(ratio, 2) < 0.40 and pd.isna(gen):
                muc = "mild"
                gc = (
                    f"{prefix} Không xác định được đời CPU (tên CPU thiếu mã model) nên chưa loại trừ được "
                    "máy đời cũ giá rẻ; cần đối chiếu cpu_model gốc."
                )
                xl = "kiểm tra lại cpu_model gốc hoặc giá"
            elif ok_by_ram:
                muc = "watch"
                gc = (
                    f"{prefix} Khi so trong cùng nhóm RAM ({rb}, trung vị {_format_vnd(med_r)}) "
                    "thì mức giá nằm trong khoảng bình thường, nên có thể hợp lệ do cấu hình."
                )
                xl = "giữ; theo dõi"
            else:
                muc = "mild"
                ram_txt = (
                    f" Với cùng RAM ({rb}) trung vị {_format_vnd(med_r)} vẫn lệch."
                    if med_r is not None
                    else " Nhóm RAM quá ít mẫu để đối chiếu thêm."
                )
                gc = f"{prefix}{ram_txt} Cần kiểm tra lại giá hoặc tên CPU."
                xl = "kiểm tra giá hoặc CPU gốc"

            ket_qua[idx] = {"muc": [muc], "loai": [loai], "ghi_chu": [gc], "xu_ly": [xl]}

        # Build output DataFrame with identical 21-column schema as train_anomalies.csv
        sorted_indices = sorted(ket_qua.keys())
        out = work.loc[sorted_indices, ORIGINAL_COLUMNS].copy()
        out.insert(0, f"{split_name}_row_index", sorted_indices)
        out.insert(
            1,
            "severity",
            [max(ket_qua[i]["muc"], key=lambda m: SEVERITY_PRIORITY[m]) for i in sorted_indices],
        )
        out.insert(2, "anomaly_types", [";".join(ket_qua[i]["loai"]) for i in sorted_indices])
        out.insert(3, "note", [" | ".join(ket_qua[i]["ghi_chu"]) for i in sorted_indices])
        out.insert(
            4,
            "suggested_action",
            [" | ".join(dict.fromkeys(ket_qua[i]["xu_ly"])) for i in sorted_indices],
        )
        return out.reset_index(drop=True)


# ==============================================================================
# Stateless Deterministic Cleaning & Feature Extraction
# ==============================================================================

def _normalize_cpu_text(s: Any) -> str:
    text = str(s).strip().lower()
    text = text.lstrip(":").strip()
    text = text.replace("®", " ").replace("™", " ")
    text = re.sub(r"(core|ryzen|intel)tm\b", r"\1 ", text)
    text = re.sub(r"\bi(intel)\b", r"\1", text)
    text = re.sub(r"\badm\b", "amd", text)
    text = re.sub(r"\bryze\b", "ryzen", text)
    text = re.sub(r"\bryzen al\b", "ryzen ai", text)
    text = re.sub(r"\bcoreultra\b", "core ultra", text)
    text = re.sub(r"\bcore-i(\d)", r"core i\1", text)
    text = re.sub(r"intel, celeron", "intel celeron", text)
    return re.sub(r"\s+", " ", text)


def parse_cpu_string(raw: Any, laptop_brand: Any = None) -> dict[str, Any]:
    """Parse a raw CPU string into structured attributes using deterministic regex rules."""
    out: dict[str, Any] = {
        "cpu_brand": UNKNOWN_LABEL,
        "cpu_line": UNKNOWN_LABEL,
        "cpu_tier": UNKNOWN_LABEL,
        "cpu_power": UNKNOWN_LABEL,
        "cpu_gen": np.nan,
        "cpu_parse_quality": "missing",
    }
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return out
    t = _normalize_cpu_text(raw)
    if not t or t == "nan":
        return out
    out["cpu_parse_quality"] = "partial"

    # 1. Junk strings
    if t in {"ai đề xuất", "dòng cpu", "bộ vi xử lý", "công nghệ"}:
        out["cpu_parse_quality"] = "junk"
        return out
    if re.search(r"\b(arc|iris|adreno)\b", t) or (
        re.match(r"^(gpu|cpu) \d+ (lõi|nhân)", t) and "hiệu năng" not in t
    ):
        out["cpu_parse_quality"] = "junk"
        if "intel" in t:
            out["cpu_brand"] = "Intel"
        elif "qualcomm" in t:
            out["cpu_brand"] = "Qualcomm"
        return out

    # 2a. Bare 'm3/m5/m7' on non-Apple laptop -> Intel Core m
    if re.fullmatch(r"m[1-9]", t) and laptop_brand not in (None, "Apple"):
        if t in {"m3", "m5", "m7"}:
            out.update(cpu_brand="Intel", cpu_line="Core m", cpu_tier=t, cpu_parse_quality="inferred")
        return out

    # 2. Apple M-series and A-series
    m = re.search(r"\bm([1-9])\b(?:\s*(pro|max|ultra))?", t)
    a_pro = re.search(r"\ba(1\d)\s*pro\b", t)
    if (
        (m and not re.search(r"intel|amd|ryzen|core|snapdragon|celeron|pentium", t))
        or a_pro
        or "apple" in t
    ):
        out["cpu_brand"] = "Apple"
        if a_pro:
            out.update(cpu_line="Apple A", cpu_tier="Pro", cpu_gen=float(a_pro.group(1)), cpu_parse_quality="ok")
        elif m:
            out.update(
                cpu_line="Apple M",
                cpu_tier=m.group(2).capitalize() if m.group(2) else "Base",
                cpu_gen=float(m.group(1)),
                cpu_parse_quality="ok",
            )
        return out
    if re.match(r"^(cpu )?\d+ (lõi|nhân)", t) and "hiệu năng" in t:
        if laptop_brand == "Apple":
            out.update(cpu_brand="Apple", cpu_line="Apple M", cpu_parse_quality="inferred")
        else:
            out["cpu_parse_quality"] = "junk"
        return out

    # 3. Non-Apple ARM
    if "rtx spark" in t or re.search(r"\bn1x\b", t):
        out.update(cpu_brand="NVIDIA", cpu_line="RTX Spark (N1X)")
        return out
    if re.search(r"microsoft|\bsq[123]\b", t):
        out.update(cpu_brand="Qualcomm", cpu_line="Microsoft SQ")
        return out
    if re.search(r"snapdragon|qualcomm|oryon|\bx[12][ep]?[- ]?\d|\bx2e|\bx1e|\bx1p", t) and not re.search(
        r"intel|ryzen|amd", t
    ):
        out.update(cpu_brand="Qualcomm", cpu_line="Snapdragon X")
        if "elite" in t or "extreme" in t or re.search(r"\bx[12]e", t):
            tier = "Elite"
        elif "plus" in t or "xplus" in t or "x-plus" in t or re.search(r"\bx[12]p", t):
            tier = "Plus"
        elif "lite" in t:
            tier = "Lite"
        else:
            tier = "Base"
        out["cpu_tier"], out["cpu_parse_quality"] = tier, "ok"
        if t in {"snapdragon"} or "oryon gen" in t:
            out["cpu_tier"], out["cpu_parse_quality"] = UNKNOWN_LABEL, "partial"
        else:
            out["cpu_gen"] = 2.0 if re.search(r"snapdragon x2|\bx2", t) else 1.0
        return out

    # 4. AMD
    if re.search(r"ryzen|\bamd\b|\br[3579][- ]\d|\br[3579] ", t) and not re.search(r"\bintel\b", t):
        out["cpu_brand"] = "AMD"
        if re.search(r"\bpro a\d+|\ba\d+-\d+", t):
            out.update(cpu_line="AMD A-series (cũ)", cpu_tier="n/a", cpu_parse_quality="ok")
            return out
        if "ai max" in t:
            out.update(cpu_line="Ryzen AI Max", cpu_tier="Max", cpu_parse_quality="ok", cpu_gen=3.0)
            return out
        if "ryzen ai" in t and not re.search(r"ryzen\s*[3579]\s*\d{4}", t):
            out["cpu_line"] = "Ryzen AI"
            if re.search(r"\bhx\b", t):
                out["cpu_power"] = "HX"
            k = re.search(r"ryzen ai\s*([3579])\b", t)
            if k:
                out.update(cpu_tier=k.group(1), cpu_parse_quality="ok")
            n = re.search(r"\b(\d{3})\b", t[t.find("ai") :])
            out["cpu_gen"] = float(n.group(1)[0]) if k and n else np.nan
            return out
        out["cpu_line"] = "Ryzen"
        k = (
            re.search(r"ryzen\s*-?\s*([3579])\b", t)
            or re.search(r"\br([3579])\b", t)
            or re.search(r"ryzen\s*([3579])", t)
        )
        if k:
            out.update(cpu_tier=k.group(1), cpu_parse_quality="ok")
        mm = re.search(r"\b(\d{4})\s*([a-z]{1,2})?\b", re.sub(r"\d+\.\d+\s*ghz|\d+\s*mb", "", t))
        if mm and not re.search(r"\d{4}\s*gb", t):
            out["cpu_gen"] = float(mm.group(1)[0])
            if mm.group(2) in {"u", "h", "hs", "hx", "b"}:
                out["cpu_power"] = mm.group(2).upper()
        return out

    # 5. Intel
    out["cpu_brand"] = "Intel"
    if re.search(r"\bultra(?![a-z])", t):
        out["cpu_line"] = "Core Ultra"
        k = re.search(r"ultra\s*(?:processor\s*)?-?\s*([uxh]?)\s*([3579])\b", t)
        if k:
            out["cpu_tier"] = ("X" + k.group(2)) if k.group(1) == "x" else k.group(2)
            out["cpu_parse_quality"] = "ok"
        mm = re.search(r"(?<![\d.])(\d{3})\s*(hx|h|u|v)?\b", re.sub(r"\d+\.\d+\s*ghz", "", t))
        if mm:
            out["cpu_gen"] = float(mm.group(1)[0])
            if mm.group(2):
                out["cpu_power"] = mm.group(2).upper()
        else:
            for arch, series_num in (("meteor", 1.0), ("arrow", 2.0), ("lunar", 2.0), ("panther", 3.0)):
                if arch in t:
                    out["cpu_gen"] = series_num
        return out

    k_i = re.search(r"(?<![a-z])i([3579])(?![0-9a-z])", t)
    k_m = re.search(r"core\s*m([3579])\b", t)
    k_new = re.search(r"\bcore\s*-?\s*([3579])(?![0-9a-z])", t)
    if k_i:
        out.update(cpu_line="Core i", cpu_tier="i" + k_i.group(1), cpu_parse_quality="ok")
    elif k_m:
        out.update(cpu_line="Core m", cpu_tier="m" + k_m.group(1), cpu_parse_quality="ok")
    elif re.search(r"core\s*2\s*(duo|quad)", t):
        out.update(cpu_line="Core 2 (cũ)", cpu_tier="n/a", cpu_parse_quality="ok")
        return out
    elif k_new:
        out.update(cpu_line="Core (series)", cpu_tier=k_new.group(1), cpu_parse_quality="ok")
    elif "celeron" in t:
        out.update(cpu_line="Celeron", cpu_tier="n/a", cpu_parse_quality="ok")
        return out
    elif "pentium" in t:
        out.update(cpu_line="Pentium", cpu_tier="n/a", cpu_parse_quality="ok")
        return out
    elif "xeon" in t:
        out.update(cpu_line="Xeon", cpu_tier="n/a", cpu_parse_quality="ok")
        return out
    else:
        for arch, line in INTEL_ARCHITECTURES.items():
            if arch in t:
                out.update(cpu_line=line, cpu_parse_quality="inferred")
        if re.fullmatch(r"(\d{4}[a-z]\d?|\d{4}[a-z]{1,2}|n\d{4}|\d+ - n\d{4})", t):
            out["cpu_brand"] = UNKNOWN_LABEL
        return out

    # 6. Generation & power suffix for Core i / Core (series)
    tt = re.sub(
        r"\d+[.,]\d+\s*ghz|\d+\s*ghz|\d+\s*mb|\d+\s*(nhân|luồng|cores|threads)|\bgen\s*\d+|\d+th\b",
        " ",
        t,
    )
    if out["cpu_line"] == "Core i":
        tt2 = re.sub(r"i[3579]", " ", tt, count=1)
        mm = re.search(r"(?<![\d.])(\d{4,5})\s*(hx|hk|hq|mq|qm|h|u|p|g\d|y\d*|m)?(?![a-z0-9])", tt2)
        mn = re.search(r"(?<![a-z0-9])(n\d{3})(?![a-z0-9])", tt2)
        if mm:
            code = mm.group(1)
            gen = int(code[:2]) if len(code) == 5 or code[0] == "1" else int(code[0])
            out["cpu_gen"] = float(gen)
            if mm.group(2):
                out["cpu_power"] = mm.group(2).upper()
        elif mn:
            out["cpu_power"], out["cpu_gen"] = "N", 12.0
        else:
            tg = (
                re.search(r"(\d{1,2})(?:th| gen|st|nd|rd)", t)
                or re.search(r"thế hệ(?: thứ)? (\d{1,2})", t)
                or re.search(r"\bgen (\d{1,2})", t)
            )
            if tg:
                out["cpu_gen"] = float(tg.group(1))
    elif out["cpu_line"] == "Core (series)":
        mm = re.search(r"(?<![\d.])(\d{3})\s*(hx|h|u|v)?\b", tt)
        mn = re.search(r"\b(n\d{3})\b", tt)
        if mm:
            out["cpu_gen"] = float(mm.group(1)[0])
            if mm.group(2):
                out["cpu_power"] = mm.group(2).upper()
        elif mn:
            out["cpu_power"] = "N"
        if "raptor lake" in t and not mm:
            out["cpu_gen"] = 1.0
    return out


def _map_cpu_power_class(s: Any) -> str:
    if not isinstance(s, str) or s == UNKNOWN_LABEL:
        return "Missing"
    su = s.upper()
    if su == "HX":
        return "HX"
    if su in {"H", "HS", "HQ", "HK", "MQ", "QM"}:
        return "H"
    if su == "P":
        return "P"
    if su.startswith("G") or su in {"U", "Y", "N", "V", "M", "B"}:
        return "U"
    return "Missing"


def _build_cpu_line_tier(brand: str, line: str, tier: str) -> str:
    if brand == UNKNOWN_LABEL or line == UNKNOWN_LABEL:
        return "Missing"
    if tier in ("n/a", UNKNOWN_LABEL):
        return line
    if line == "Core i":
        return "Core " + tier
    if line == "Core (series)":
        return "Core " + tier + " (series)"
    if line == "Core m":
        return "Core " + tier
    if line == "Apple M":
        return "Apple M " + tier
    return line + " " + tier


def parse_gpu_string(raw: Any) -> dict[str, Any]:
    """Parse a cleaned GPU string into gpu_type, gpu_series, gpu_model_clean, is_discrete_gpu, apple_gpu_cores."""
    out: dict[str, Any] = {
        "gpu_type": "Missing",
        "gpu_series": "Missing",
        "gpu_model_clean": "Missing",
        "is_discrete_gpu": 0,
        "apple_gpu_cores": np.nan,
    }
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return out
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return out
    sl = s.lower()

    # 1. Apple GPU / core count text
    if re.search(r"nhân|nhận|lõi|neural", sl) or sl.startswith("apple"):
        out["gpu_type"] = "Apple"
        out["gpu_series"] = "Apple GPU"
        out["gpu_model_clean"] = "Apple GPU"
        m_cores = re.search(r"(\d+)\s*(?:nhân|nhận|lõi|core)", sl) or re.search(
            r"(?:gpu|lõi|nhân)\s*(\d+)", sl
        )
        if m_cores:
            cores = int(m_cores.group(1))
            if 4 <= cores <= 128:
                out["apple_gpu_cores"] = float(cores)
        return out

    # 2. NVIDIA discrete GPUs
    m_rtx = re.search(r"\brtx\s*(?:pro\s*)?(\d{4})\s*(ti|super|ada)?\b", sl)
    if m_rtx:
        code = m_rtx.group(1)
        suffix = (" " + m_rtx.group(2).upper()) if m_rtx.group(2) else ""
        prefix_digit = code[0]
        if prefix_digit in {"2", "3", "4", "5"}:
            series = f"RTX {prefix_digit}0xx"
        else:
            series = "NVIDIA Workstation"
        out.update(
            gpu_type="NVIDIA_discrete",
            gpu_series=series,
            gpu_model_clean=f"RTX {code}{suffix}",
            is_discrete_gpu=1,
        )
        return out

    m_rtx_ws = re.search(r"\brtx\s*(a\d{3,4}|[t]\d{3,4})\b", sl)
    if m_rtx_ws or "quadro" in sl or re.search(r"\bnvidia\s*t\d{3,4}\b", sl):
        code = m_rtx_ws.group(1).upper() if m_rtx_ws else "Quadro/RTX Pro"
        out.update(
            gpu_type="NVIDIA_discrete",
            gpu_series="NVIDIA Workstation",
            gpu_model_clean=f"NVIDIA {code}",
            is_discrete_gpu=1,
        )
        return out

    m_gtx = re.search(r"\bgtx\s*(\d{3,4})\s*(ti|max-q)?\b", sl)
    if m_gtx:
        code = m_gtx.group(1)
        suffix = " Ti" if m_gtx.group(2) == "ti" else ""
        series = "GTX 16xx" if code.startswith("16") else "GTX 10xx/9xx"
        out.update(
            gpu_type="NVIDIA_discrete",
            gpu_series=series,
            gpu_model_clean=f"GTX {code}{suffix}",
            is_discrete_gpu=1,
        )
        return out

    m_mx = re.search(r"\bmx\s*(\d{3})\b", sl)
    if m_mx or ("geforce" in sl and not re.search(r"intel|radeon", sl)):
        model = f"MX{m_mx.group(1)}" if m_mx else "NVIDIA GeForce Other"
        out.update(
            gpu_type="NVIDIA_discrete",
            gpu_series="NVIDIA MX",
            gpu_model_clean=model,
            is_discrete_gpu=1,
        )
        return out

    # 3. AMD discrete GPUs
    m_rx = re.search(r"\bradeon\s*rx\s*(\d{3,4}[a-z]*)\b", sl)
    if m_rx or "radeon pro" in sl:
        if m_rx:
            out.update(
                gpu_type="AMD_discrete",
                gpu_series="AMD Radeon RX",
                gpu_model_clean=f"Radeon RX {m_rx.group(1).upper()}",
                is_discrete_gpu=1,
            )
        else:
            out.update(
                gpu_type="AMD_discrete",
                gpu_series="AMD Radeon Pro",
                gpu_model_clean="AMD Radeon Pro",
                is_discrete_gpu=1,
            )
        return out

    # 4. Integrated GPUs
    if "arc" in sl and ("intel" in sl or sl.startswith("arc")):
        out.update(gpu_type="Integrated", gpu_series="Intel Arc", gpu_model_clean="Intel Arc")
        return out
    if "iris" in sl:
        out.update(gpu_type="Integrated", gpu_series="Intel Iris Xe", gpu_model_clean="Intel Iris Xe")
        return out
    if "uhd" in sl or "hd graphics" in sl or ("intel" in sl and "graphics" in sl):
        out.update(gpu_type="Integrated", gpu_series="Intel UHD/HD", gpu_model_clean="Intel UHD/HD")
        return out
    if "radeon" in sl or "amd" in sl or "vega" in sl:
        m_rm = re.search(r"\b(6[68]0m|7[468]0m|8[689]0m)\b", sl)
        model = f"Radeon {m_rm.group(1).upper()}" if m_rm else "AMD Radeon Integrated"
        out.update(gpu_type="Integrated", gpu_series="AMD Radeon Integrated", gpu_model_clean=model)
        return out
    if "adreno" in sl or "qualcomm" in sl:
        out.update(gpu_type="Integrated", gpu_series="Qualcomm Adreno", gpu_model_clean="Qualcomm Adreno")
        return out
    if "integrated" in sl or "onboard" in sl or "tích hợp" in sl:
        out.update(gpu_type="Integrated", gpu_series="Integrated Other", gpu_model_clean="Integrated Other")
        return out

    out.update(gpu_type="Other", gpu_series="Other", gpu_model_clean="Other")
    return out


def fix_known_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leak-free fixes for confirmed data quality errors."""
    out = df.copy()

    # Ensure optional raw columns exist (helpful for single-row inference dicts)
    for col in ORIGINAL_COLUMNS:
        if col != "price_vnd" and col not in out.columns:
            out[col] = np.nan

    # Cast text columns to object to avoid Pandas 3/4 FutureWarning on string assignments
    text_cols = [
        "brand",
        "cpu_model",
        "cpu_model_normalized",
        "gpu_model",
        "gpu_model_normalized",
        "condition_type",
        "cosmetic_condition",
        "cosmetic_condition_group",
    ]
    for col in text_cols:
        out[col] = out[col].astype(object)

    # 1. Brand label cleanup
    out.loc[out["brand"].isin(["intel", "Hãng khác"]), "brand"] = "Other"

    # 2. CPU UI label ('AI Đề xuất') -> NaN
    for col in ("cpu_model_normalized", "cpu_model"):
        mask_ui = out[col].fillna("").astype(str).str.contains("Đề xuất", case=False, regex=False)
        out.loc[mask_ui, col] = np.nan

    # 3. Invalid GPU names
    gpu_norm = out["gpu_model_normalized"].fillna("").astype(str)

    # RTX 6144 -> NaN GPU name, recover VRAM = 6.0 GB if currently missing
    mask_6144 = gpu_norm.str.contains(r"RTX\s*6144", case=False, regex=True)
    out.loc[mask_6144 & out["gpu_vram_gb"].isna(), "gpu_vram_gb"] = 6.0
    out.loc[mask_6144, "gpu_model_normalized"] = np.nan

    # RTX 1650 -> NVIDIA GeForce GTX 1650
    mask_rtx1650 = gpu_norm.str.contains(r"RTX\s*1650", case=False, regex=True)
    out.loc[mask_rtx1650, "gpu_model_normalized"] = (
        out.loc[mask_rtx1650, "gpu_model_normalized"]
        .astype(str)
        .str.replace(r"RTX\s*1650", "GTX 1650", case=False, regex=True)
    )

    # GTX 3050 / 3060 / 3000 -> RTX 3050 / 3060 / 3000
    mask_gtx30 = gpu_norm.str.contains(r"GTX\s*30\d0", case=False, regex=True)
    out.loc[mask_gtx30, "gpu_model_normalized"] = (
        out.loc[mask_gtx30, "gpu_model_normalized"]
        .astype(str)
        .str.replace(r"GTX\s*(30\d0)", r"RTX \1", case=False, regex=True)
    )

    # 4. HDD 512 / 1280 likely SSD (when SSD is missing or 0)
    mask_hdd_ssd = out["hdd_gb"].isin([512, 1280]) & (out["ssd_gb"].isna() | (out["ssd_gb"] == 0))
    out.loc[mask_hdd_ssd, "ssd_gb"] = out.loc[mask_hdd_ssd, "hdd_gb"]
    out.loc[mask_hdd_ssd, "hdd_gb"] = 0.0

    # Ensure numeric columns are float64 (preserving NaN)
    for num_col in (
        "ram_gb",
        "ssd_gb",
        "hdd_gb",
        "gpu_vram_gb",
        "screen_size_in",
        "screen_width_px",
        "screen_height_px",
    ):
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce").astype("float64")

    return out


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create all engineered features and missingness flags without fitting any statistics."""
    work = fix_known_errors(df)

    # Core missingness count (before filling categoricals)
    n_missing_core = work[CORE_SPEC_COLUMNS].isna().sum(axis=1).astype("int64")

    # CPU parsing (prefers cpu_model_normalized, falls back to cpu_model for cpu_norm_lost)
    cpu_input = work["cpu_model_normalized"].where(
        work["cpu_model_normalized"].notna(), work["cpu_model"]
    )
    cpu_parsed = pd.DataFrame(
        [parse_cpu_string(c, b) for c, b in zip(cpu_input, work["brand"])],
        index=work.index,
    )
    cpu_power_class = cpu_parsed["cpu_power"].map(_map_cpu_power_class)
    cpu_line_tier = [
        _build_cpu_line_tier(b, l, t)
        for b, l, t in zip(cpu_parsed["cpu_brand"], cpu_parsed["cpu_line"], cpu_parsed["cpu_tier"])
    ]
    cpu_brand_clean = cpu_parsed["cpu_brand"].replace(UNKNOWN_LABEL, "Missing")
    cpu_line_clean = cpu_parsed["cpu_line"].replace(UNKNOWN_LABEL, "Missing")
    cpu_line_gen = [
        "Missing"
        if line == "Missing"
        else f"{line} | gen {int(gen) if pd.notna(gen) else '?'}"
        for line, gen in zip(cpu_line_clean, cpu_parsed["cpu_gen"])
    ]

    # GPU parsing (prefers gpu_model_normalized, falls back to gpu_model)
    gpu_input = work["gpu_model_normalized"].where(
        work["gpu_model_normalized"].notna(), work["gpu_model"]
    )
    gpu_parsed = pd.DataFrame([parse_gpu_string(g) for g in gpu_input], index=work.index)

    # Condition & Brand interaction
    brand_clean = work["brand"].fillna("Missing").astype(str).str.strip()
    brand_clean = brand_clean.replace({"": "Missing", "nan": "Missing"})
    cond_clean = work["condition_type"].fillna("Missing").astype(str).str.strip().str.lower()
    cond_clean = cond_clean.replace({"": "Missing", "nan": "Missing"})
    cosmetic_missing = work["cosmetic_condition_group"].isna().astype("int64")
    cosmetic_clean = work["cosmetic_condition_group"].fillna("Missing").astype(str).str.strip()
    cosmetic_clean = cosmetic_clean.replace({"": "Missing", "nan": "Missing"})

    # Screen engineered features (preserving NaN, avoiding inf)
    w = work["screen_width_px"]
    h = work["screen_height_px"]
    sz = work["screen_size_in"]
    screen_megapixels = (w * h) / 1e6
    screen_aspect_ratio = np.where((h > 0) & w.notna() & h.notna(), w / h, np.nan)
    screen_ppi = np.where((sz > 0) & w.notna() & h.notna() & sz.notna(), np.sqrt(w**2 + h**2) / sz, np.nan)

    # Storage engineered features
    ssd = work["ssd_gb"]
    hdd = work["hdd_gb"]
    has_hdd = (hdd.fillna(0.0) > 0.0).astype("int64")
    both_storage_missing = ssd.isna() & hdd.isna()
    total_storage_gb = np.where(both_storage_missing, np.nan, ssd.fillna(0.0) + hdd.fillna(0.0))

    # Assemble clean feature DataFrame
    feat = pd.DataFrame(index=work.index)

    # Categorical columns
    feat["brand"] = brand_clean
    feat["condition_type"] = cond_clean
    feat["cosmetic_condition_group"] = cosmetic_clean
    feat["brand_condition"] = brand_clean + "_" + cond_clean
    feat["cpu_brand"] = cpu_brand_clean
    feat["cpu_line"] = cpu_line_clean
    feat["cpu_line_tier"] = cpu_line_tier
    feat["cpu_power_class"] = cpu_power_class
    feat["cpu_line_gen"] = cpu_line_gen
    feat["cpu_parse_quality"] = cpu_parsed["cpu_parse_quality"].astype(str)
    feat["gpu_type"] = gpu_parsed["gpu_type"].astype(str)
    feat["gpu_series"] = gpu_parsed["gpu_series"].astype(str)
    feat["gpu_model_clean"] = gpu_parsed["gpu_model_clean"].astype(str)

    # Numeric columns (NaN preserved natively for LightGBM)
    feat["ram_gb"] = work["ram_gb"]
    feat["ssd_gb"] = ssd
    feat["hdd_gb"] = hdd
    feat["gpu_vram_gb"] = work["gpu_vram_gb"]
    feat["screen_size_in"] = sz
    feat["screen_width_px"] = w
    feat["screen_height_px"] = h
    feat["is_new"] = (cond_clean == "new").astype("int64")
    feat["cpu_gen"] = cpu_parsed["cpu_gen"].astype("float64")
    feat["is_discrete_gpu"] = gpu_parsed["is_discrete_gpu"].astype("int64")
    feat["apple_gpu_cores"] = gpu_parsed["apple_gpu_cores"].astype("float64")
    feat["screen_megapixels"] = screen_megapixels.astype("float64")
    feat["screen_aspect_ratio"] = pd.Series(screen_aspect_ratio, index=work.index, dtype="float64")
    feat["screen_ppi"] = pd.Series(screen_ppi, index=work.index, dtype="float64")
    feat["has_hdd"] = has_hdd
    feat["total_storage_gb"] = pd.Series(total_storage_gb, index=work.index, dtype="float64")

    # Missingness flags
    feat["cpu_is_missing"] = cpu_parsed["cpu_parse_quality"].isin(["missing", "junk"]).astype("int64")
    feat["ram_is_missing"] = work["ram_gb"].isna().astype("int64")
    feat["ssd_is_missing"] = ssd.isna().astype("int64")
    feat["gpu_is_missing"] = (gpu_parsed["gpu_type"] == "Missing").astype("int64")
    feat["gpu_vram_is_missing"] = work["gpu_vram_gb"].isna().astype("int64")
    feat["screen_size_is_missing"] = sz.isna().astype("int64")
    feat["screen_res_is_missing"] = (w.isna() | h.isna()).astype("int64")
    feat["cosmetic_is_missing"] = cosmetic_missing
    feat["n_missing_core_specs"] = n_missing_core

    # Append target columns if price_vnd exists (skipped cleanly during inference)
    if "price_vnd" in work.columns:
        price = pd.to_numeric(work["price_vnd"], errors="coerce")
        feat["price_vnd"] = price
        feat["log_price_vnd"] = np.log1p(price)

    return feat


# ==============================================================================
# Stateful Reproducible Preprocessor (fit on train, transform on valid/test/new)
# ==============================================================================

class LaptopPreprocessor:
    """End-to-end reproducible preprocessor for LightGBM Regressor.

    - `fit(train_df)`: learns anomaly thresholds and valid categorical vocabularies from `train_df`.
    - `transform(df, is_train=False)`:
        - If `is_train=True`: filters train-only error rows (`duplicate_row`, `sparse_row_severe`,
          `price_placeholder`, `new_price_too_low`, `high_ram_low_price`, and 3 confirmed
          `price_low_vs_cpu_tier` error rows).
        - If `is_train=False`: preserves 100% of rows (supports inference without `price_vnd`).
    """

    def __init__(self, min_category_freq: int = 5) -> None:
        self.min_category_freq = min_category_freq
        self.anomaly_detector = AnomalyDetector()
        self.valid_categories_: dict[str, set[str]] = {}
        self.train_filter_summary_: dict[str, int] = {}
        self.is_fitted_: bool = False

    def _compute_train_drop_mask(self, train_df: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
        """Identify train rows to drop using content-based rules (order-independent)."""
        work = train_df.reset_index(drop=True)
        anomalies = self.anomaly_detector.detect(work, split_name="train")

        drop_rules_always = {
            "duplicate_row",
            "sparse_row_severe",
            "price_placeholder",
            "new_price_too_low",
            "high_ram_low_price",
        }

        drop_indices: set[int] = set()
        rule_counts: dict[str, int] = {r: 0 for r in sorted(drop_rules_always)}
        rule_counts["price_low_vs_cpu_tier_error_dropped"] = 0
        rule_counts["price_low_vs_cpu_tier_error_kept"] = 0

        for _, row in anomalies.iterrows():
            idx = int(row["train_row_index"])
            rules = set(str(row["anomaly_types"]).split(";"))
            matched_always = rules & drop_rules_always
            if matched_always:
                drop_indices.add(idx)
                for r in matched_always:
                    rule_counts[r] += 1

            # Handle reviewed price_low_vs_cpu_tier error rows via content-based criteria
            if row["severity"] == "error" and "price_low_vs_cpu_tier" in rules:
                cpu_str = str(row["cpu_model_normalized"]) if pd.notna(row["cpu_model_normalized"]) else ""
                price = float(row["price_vnd"])
                is_valid_ryzen_5700u = "5700U" in cpu_str and price >= 10_000_000
                is_valid_i9_13900h = "i9-13900H" in cpu_str and price >= 19_000_000
                if is_valid_ryzen_5700u or is_valid_i9_13900h:
                    rule_counts["price_low_vs_cpu_tier_error_kept"] += 1
                else:
                    drop_indices.add(idx)
                    rule_counts["price_low_vs_cpu_tier_error_dropped"] += 1

        drop_mask = pd.Series(work.index.isin(drop_indices), index=work.index)
        rule_counts["total_dropped_unique"] = int(drop_mask.sum())
        rule_counts["total_input"] = int(len(work))
        rule_counts["total_kept"] = int(len(work) - drop_mask.sum())
        return drop_mask, rule_counts

    def fit(self, train_df: pd.DataFrame) -> "LaptopPreprocessor":
        work = train_df.reset_index(drop=True)
        self.anomaly_detector.fit(work)

        drop_mask, summary = self._compute_train_drop_mask(work)
        self.train_filter_summary_ = summary
        filtered_train = work.loc[~drop_mask].reset_index(drop=True)

        feat = extract_features(filtered_train)

        # Learn valid categorical vocabularies strictly from filtered train
        self.valid_categories_ = {}
        for col in CATEGORICAL_COLUMNS:
            counts = feat[col].value_counts()
            valid = set(counts[counts >= self.min_category_freq].index.astype(str))
            valid.add("Missing")
            self.valid_categories_[col] = valid

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("LaptopPreprocessor must be fitted on train before calling transform().")

        work = df.reset_index(drop=True)
        if is_train:
            drop_mask, _ = self._compute_train_drop_mask(work)
            work = work.loc[~drop_mask].reset_index(drop=True)

        feat = extract_features(work)

        # Map rare / unseen categories to "Other"
        for col in CATEGORICAL_COLUMNS:
            valid = self.valid_categories_[col]
            feat[col] = feat[col].astype(str).where(feat[col].astype(str).isin(valid), "Other")

        # Enforce exact deterministic column order
        ordered_cols = list(FEATURE_COLUMNS)
        if "price_vnd" in feat.columns:
            ordered_cols = ordered_cols + TARGET_COLUMNS
        return feat[ordered_cols].copy()

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        self.fit(train_df)
        return self.transform(train_df, is_train=True)


# ==============================================================================
# End-to-End Pipeline Runner (CLI)
# ==============================================================================

def run_pipeline(project_root: Path | str | None = None) -> dict[str, Any]:
    """Run the full preprocessing pipeline and export all 5 required CSV outputs."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    dataset_dir = root / "data" / "processed" / "dataset"
    processed_dir = root / "data" / "processed"
    output_dir = processed_dir / "preprocessed_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(dataset_dir / "train.csv", encoding="utf-8-sig")
    valid_raw = pd.read_csv(dataset_dir / "valid.csv", encoding="utf-8-sig")
    test_raw = pd.read_csv(dataset_dir / "test.csv", encoding="utf-8-sig")

    preprocessor = LaptopPreprocessor(min_category_freq=5)
    train_proc = preprocessor.fit_transform(train_raw)
    valid_proc = preprocessor.transform(valid_raw, is_train=False)
    test_proc = preprocessor.transform(test_raw, is_train=False)

    # Export anomalies for valid and test (using train-fitted thresholds)
    valid_anomalies = preprocessor.anomaly_detector.detect(valid_raw, split_name="valid")
    test_anomalies = preprocessor.anomaly_detector.detect(test_raw, split_name="test")

    valid_anom_path = processed_dir / "valid_anomalies.csv"
    test_anom_path = processed_dir / "test_anomalies.csv"
    valid_anomalies.to_csv(valid_anom_path, index=False, encoding="utf-8-sig")
    test_anomalies.to_csv(test_anom_path, index=False, encoding="utf-8-sig")

    # Export preprocessed train / valid / test
    train_out_path = output_dir / "train.csv"
    valid_out_path = output_dir / "valid.csv"
    test_out_path = output_dir / "test.csv"
    train_proc.to_csv(train_out_path, index=False, encoding="utf-8-sig")
    valid_proc.to_csv(valid_out_path, index=False, encoding="utf-8-sig")
    test_proc.to_csv(test_out_path, index=False, encoding="utf-8-sig")

    return {
        "preprocessor": preprocessor,
        "train_shape": train_proc.shape,
        "valid_shape": valid_proc.shape,
        "test_shape": test_proc.shape,
        "valid_anomalies_count": len(valid_anomalies),
        "test_anomalies_count": len(test_anomalies),
        "train_filter_summary": preprocessor.train_filter_summary_,
        "paths": {
            "valid_anomalies": valid_anom_path,
            "test_anomalies": test_anom_path,
            "train": train_out_path,
            "valid": valid_out_path,
            "test": test_out_path,
        },
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("=== Pipeline finished successfully ===")
    print(f"Train : {result['train_shape']} (filter: {result['train_filter_summary']})")
    print(f"Valid : {result['valid_shape']} | anomalies: {result['valid_anomalies_count']}")
    print(f"Test  : {result['test_shape']} | anomalies: {result['test_anomalies_count']}")
    for k, p in result["paths"].items():
        print(f"  [{k}] -> {p}")
