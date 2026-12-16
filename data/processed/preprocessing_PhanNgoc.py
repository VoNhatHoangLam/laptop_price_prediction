import os
import re
import json
import numpy as np
import pandas as pd

class LaptopPreprocessor:
    """
    Pipeline tiền xử lý dữ liệu tái lập (reproducible) cho bài toán dự đoán giá laptop
    sử dụng mô hình XGBoost Regressor.
    Nguyên tắc: fit() chỉ học tham số trên tập train, transform() áp dụng lên train/valid/test
    nhằm ngăn chặn tuyệt đối rò rỉ dữ liệu (data leakage).
    """

    def __init__(self, clean_train_outliers: bool = True):
        self.clean_train_outliers = clean_train_outliers
        self.num_medians_ = {}
        self.brand_freq_ = {}
        self.feature_columns_ = []
        self.p01_train_ = None
        self.p99_train_ = None
        self.num_cols = [
            "ram_gb",
            "ssd_gb",
            "hdd_gb",
            "gpu_vram_gb",
            "screen_size_in",
            "screen_width_px",
            "screen_height_px",
        ]

    @staticmethod
    def _parse_cpu(cpu_val):
        if pd.isna(cpu_val):
            return pd.Series(["Unknown", 0, np.nan, "Other"])
        s = str(cpu_val).strip()
        sl = s.lower()

        # 1. Hãng sản xuất (cpu_brand)
        if any(k in sl for k in ["intel", "core", "celeron", "pentium", "xeon"]):
            brand = "Intel"
        elif any(k in sl for k in ["amd", "ryzen", "athlon"]):
            brand = "AMD"
        elif any(k in sl for k in ["apple", "m1", "m2", "m3", "m4"]):
            brand = "Apple"
        else:
            brand = "Other"

        # 2. Thang điểm phân hạng hiệu năng (cpu_tier_score: 1 -> 12)
        tier_score = 3
        if any(k in sl for k in ["celeron", "pentium", "athlon"]):
            tier_score = 1
        elif "i3" in sl or "ryzen 3" in sl or "core 3" in sl:
            tier_score = 3
        elif "m1" in sl:
            tier_score = 5
        elif "i5" in sl or "ryzen 5" in sl or "core 5" in sl:
            tier_score = 6
        elif "ultra 5" in sl or "m2" in sl:
            tier_score = 7
        elif "i7" in sl or "ryzen 7" in sl or "core 7" in sl:
            tier_score = 8
        elif "ultra 7" in sl or "m3" in sl:
            tier_score = 9
        elif "i9" in sl or "ryzen 9" in sl or "core 9" in sl:
            tier_score = 10
        elif "ultra 9" in sl or "m4" in sl or "xeon" in sl:
            tier_score = 11
        if "pro" in sl and brand == "Apple":
            tier_score += 1
        elif "max" in sl and brand == "Apple":
            tier_score += 2

        # 3. Thế hệ chip đại diện tuổi đời máy (cpu_gen)
        gen = np.nan
        m_intel = re.search(r"i[3579][-\s]?(\d{4,5})", sl)
        if m_intel:
            num = m_intel.group(1)
            gen = int(num[:2]) if len(num) == 5 else int(num[0])
        elif "ultra" in sl:
            m_ultra = re.search(r"ultra\s*[579][-\s]?(\d{3})", sl)
            if m_ultra:
                series = int(m_ultra.group(1)[0])
                gen = 13 + series  # 1xx -> 14, 2xx -> 15, 3xx -> 16
        elif brand == "Intel" and re.search(r"core\s*[3579][-\s]?(\d{3})", sl):
            m_core = re.search(r"core\s*[3579][-\s]?(\d{3})", sl)
            series = int(m_core.group(1)[0])
            gen = 13 + series
        elif "ryzen" in sl:
            m_amd = re.search(r"ryzen\s*[3579][-\s]?(\d{4})", sl)
            if m_amd:
                # Quy đổi tương đương thang đời Intel (Ryzen 3000 -> ~9, 5000 -> ~11, 7000 -> ~13, 8000 -> ~14)
                gen = int(m_amd.group(1)[0]) + 6
        elif brand == "Apple":
            m_apple = re.search(r"\bm([1-4])\b", sl)
            if m_apple:
                # Quy đổi tương đương năm ra mắt (M1: 2020 -> 11, M2: 2022 -> 13, M3: 2023 -> 14, M4: 2024 -> 15)
                gen = 10 + int(m_apple.group(1))

        # 4. Hậu tố hiệu năng (cpu_suffix_group)
        suffix = "Other"
        m_suf = re.search(r"\d{3,5}([a-z]{1,2})\b", sl)
        if m_suf:
            suf_raw = m_suf.group(1).upper()
            if suf_raw in ["HX", "H", "HS", "HK"]:
                suffix = "HighPerf_H"
            elif suf_raw in ["P", "V"]:
                suffix = "Balanced_PV"
            elif suf_raw in ["U", "G1", "G4", "G7", "Y"]:
                suffix = "ThinLight_UG"
        elif brand == "Apple":
            if "max" in sl:
                suffix = "Apple_Max"
            elif "pro" in sl:
                suffix = "Apple_Pro"
            else:
                suffix = "Apple_Base"

        return pd.Series([brand, tier_score, gen, suffix])

    @staticmethod
    def _parse_gpu(gpu_val):
        if pd.isna(gpu_val):
            return pd.Series(["Unknown", 0, 0])
        sl = str(gpu_val).strip().lower()

        is_onboard = any(
            k in sl
            for k in [
                "uhd",
                "hd graphics",
                "iris",
                "vega",
                "radeon graphics",
                "intel graphics",
                "intel arc",
                "onboard",
                "integrated",
            ]
        )
        if is_onboard:
            return pd.Series(["Intel_or_AMD_Onboard", 0, 1])

        if any(k in sl for k in ["apple", "m1", "m2", "m3", "m4", "core gpu"]):
            return pd.Series(["Apple_Integrated", 0, 2])

        if any(k in sl for k in ["rtx", "gtx", "quadro", "mx", "nvidia", "geforce"]):
            brand = "NVIDIA"
        elif any(k in sl for k in ["radeon rx", "radeon pro", "amd"]):
            brand = "AMD_Discrete"
        else:
            brand = "Other"

        # Phân hạng sức mạnh GPU (gpu_tier_score)
        if any(k in sl for k in ["4080", "4090", "3080", "3090", "5080", "5090"]):
            tier = 6
        elif any(k in sl for k in ["4060", "4070", "3070", "5060", "5070", "a3000", "a4000", "a5000"]):
            tier = 5
        elif any(k in sl for k in ["4050", "3050", "3060", "5050", "2060", "2070", "2080", "a1000", "a2000", "rx 6", "rx 7"]):
            tier = 4
        elif any(k in sl for k in ["1650", "1660", "1050", "1060", "1070", "t500", "t600", "t1000", "t1200", "p1000", "p2000", "rx 5"]):
            tier = 3
        elif "mx" in sl:
            tier = 2
        else:
            tier = 2

        return pd.Series([brand, 1, tier])

    def _fix_hardware_contradictions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        gpu_str = df["gpu_model_normalized"].fillna("").astype(str).str.lower()
        onboard_mask = gpu_str.str.contains(
            r"uhd|hd graphics|iris|vega|radeon graphics|intel graphics|intel arc|onboard|integrated",
            regex=True,
        )
        # Sửa lỗi card tích hợp bị ghi nhầm VRAM > 0 về 0.0
        df.loc[onboard_mask & (df["gpu_vram_gb"] > 0), "gpu_vram_gb"] = 0.0
        return df

    def fit(self, train_df: pd.DataFrame):
        df = train_df.copy()
        self.p01_train_ = df["price_vnd"].quantile(0.01)
        self.p99_train_ = df["price_vnd"].quantile(0.99)

        if self.clean_train_outliers:
            df = self._filter_train_anomalies(df)

        df = self._fix_hardware_contradictions(df)

        # Học trung vị (median) các biến số từ tập train
        for col in self.num_cols:
            if col == "gpu_vram_gb":
                self.num_medians_[col] = 0.0
            else:
                self.num_medians_[col] = float(df[col].median())

        # Học tần suất thương hiệu (Frequency Encoding) từ tập train
        brand_clean = df["brand"].fillna("Unknown").astype(str).str.strip()
        self.brand_freq_ = (brand_clean.value_counts(normalize=True)).to_dict()

        # Fit biến đổi một lần trên train để chốt danh sách cột đặc trưng chuẩn
        transformed_train = self._build_features(df, is_train=True)
        drop_targets = ["price_vnd", "log_price_vnd"]
        self.feature_columns_ = [c for c in transformed_train.columns if c not in drop_targets]
        return self

    def _filter_train_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        cond = df["condition_type"].fillna("").astype(str).str.lower()
        price = df["price_vnd"]
        cpu_str = df["cpu_model_normalized"].fillna("").astype(str).str.lower()
        gpu_str = df["gpu_model_normalized"].fillna("").astype(str).str.lower()

        mask_valid = pd.Series(True, index=df.index)
        # Loại bỏ giá lỗi nhập thiếu/dư số 0 hoặc xác máy trên tập train
        mask_valid &= price >= 2_000_000
        mask_valid &= ~((cond == "new") & (price < 5_000_000))
        mask_valid &= price <= 200_000_000
        mask_valid &= ~((cpu_str.str.contains(r"i9|ryzen 9|ultra 9|m3|m4", regex=True)) & (price < 12_000_000))
        mask_valid &= ~((cpu_str.str.contains(r"celeron|pentium|athlon|i3", regex=True)) & (price > 30_000_000))
        mask_valid &= ~((gpu_str.str.contains(r"4060|4070|4080|4090|3080|3090", regex=True)) & (price < 14_000_000))
        return df[mask_valid].reset_index(drop=True)

    def _build_features(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        df = df.copy()
        df = self._fix_hardware_contradictions(df)

        # 1. Điền giá trị khuyết thiếu (Imputation) bằng tham số đã fit trên train
        for col in self.num_cols:
            df[col] = df[col].fillna(self.num_medians_[col])

        df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip()
        df["condition_type"] = df["condition_type"].fillna("unknown").astype(str).str.lower().str.strip()

        # Điền cosmetic_condition_group có cấu trúc
        df["cosmetic_condition_group"] = df["cosmetic_condition_group"].astype("object")
        mask_new_missing = (df["condition_type"] == "new") & (df["cosmetic_condition_group"].isna())
        df.loc[mask_new_missing, "cosmetic_condition_group"] = "new"
        df["cosmetic_condition_group"] = df["cosmetic_condition_group"].fillna("unknown").astype(str).str.lower().str.strip()

        # 2. Trích xuất đặc trưng CPU & GPU
        df[["cpu_brand", "cpu_tier_score", "cpu_gen", "cpu_suffix_group"]] = df["cpu_model_normalized"].apply(self._parse_cpu)
        df[["gpu_brand", "is_discrete_gpu", "gpu_tier_score"]] = df["gpu_model_normalized"].apply(self._parse_gpu)

        # Điền khuyết thế hệ CPU theo trung vị của từng hãng CPU (fallback về global median nếu nhóm toàn NaN)
        if is_train:
            self.cpu_gen_global_median_ = float(df["cpu_gen"].median())
            raw_medians = df.groupby("cpu_brand")["cpu_gen"].median().to_dict()
            self.cpu_gen_medians_ = {
                k: (float(v) if pd.notna(v) else self.cpu_gen_global_median_)
                for k, v in raw_medians.items()
            }
        df["cpu_gen"] = df.apply(
            lambda r: self.cpu_gen_medians_.get(r["cpu_brand"], self.cpu_gen_global_median_)
            if pd.isna(r["cpu_gen"])
            else r["cpu_gen"],
            axis=1,
        )

        # 3. Đặc trưng bộ nhớ & màn hình
        df["total_storage_gb"] = df["ssd_gb"] + df["hdd_gb"]
        df["has_hdd"] = (df["hdd_gb"] > 0).astype(int)
        df["total_pixels"] = df["screen_width_px"] * df["screen_height_px"]
        df["aspect_ratio"] = np.where(df["screen_height_px"] > 0, df["screen_width_px"] / df["screen_height_px"], 16 / 9)

        # 4. Frequency Encoding cho brand (nhãn lạ trên valid/test nhận giá trị 0.0)
        df["brand_freq"] = df["brand"].map(self.brand_freq_).fillna(0.0)

        # 5. One-Hot Encoding cho các biến phân loại ít nhãn
        cat_cols = ["condition_type", "cosmetic_condition_group", "cpu_brand", "cpu_suffix_group", "gpu_brand"]
        df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)

        # Loại bỏ các cột chuỗi thô đã được trích xuất thông tin
        raw_text_cols = [
            "brand",
            "cpu_model",
            "cpu_model_normalized",
            "gpu_model",
            "gpu_model_normalized",
            "cosmetic_condition",
        ]
        df_encoded = df_encoded.drop(columns=[c for c in raw_text_cols if c in df_encoded.columns])

        if "price_vnd" in df_encoded.columns:
            df_encoded["log_price_vnd"] = np.log1p(df_encoded["price_vnd"])

        return df_encoded

    def transform(self, df: pd.DataFrame, is_train_set: bool = False) -> pd.DataFrame:
        data = df.copy()
        if is_train_set and self.clean_train_outliers:
            data = self._filter_train_anomalies(data)

        processed = self._build_features(data, is_train=False)

        # Đồng bộ hóa chính xác thứ tự và danh sách cột với tập train
        target_cols = [c for c in ["price_vnd", "log_price_vnd"] if c in processed.columns]
        X_part = processed.drop(columns=target_cols)
        X_aligned = X_part.reindex(columns=self.feature_columns_, fill_value=0)

        result = pd.concat([processed[target_cols], X_aligned], axis=1)
        return result


def run_preprocessing_pipeline(
    raw_dir: str = r"data\processed\dataset",
    output_dir: str = r"data\processed\preprocessed_dataset",
):
    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.read_csv(os.path.join(raw_dir, "train.csv"))
    valid_df = pd.read_csv(os.path.join(raw_dir, "valid.csv"))
    test_df = pd.read_csv(os.path.join(raw_dir, "test.csv"))

    preprocessor = LaptopPreprocessor(clean_train_outliers=True)
    preprocessor.fit(train_df)

    train_clean = preprocessor.transform(train_df, is_train_set=True)
    valid_clean = preprocessor.transform(valid_df, is_train_set=False)
    test_clean = preprocessor.transform(test_df, is_train_set=False)

    train_clean.to_csv(os.path.join(output_dir, "train_preprocessed.csv"), index=False)
    valid_clean.to_csv(os.path.join(output_dir, "valid_preprocessed.csv"), index=False)
    test_clean.to_csv(os.path.join(output_dir, "test_preprocessed.csv"), index=False)

    return train_clean, valid_clean, test_clean, preprocessor


if __name__ == "__main__":
    tr, va, te, prep = run_preprocessing_pipeline()
    print("Hoàn tất chạy pipeline tái lập!")
    print(f"Train shape: {tr.shape} | Valid shape: {va.shape} | Test shape: {te.shape}")