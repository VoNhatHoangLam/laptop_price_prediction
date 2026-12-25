"""
PIPELINE TIỀN XỬ LÝ DỮ LIỆU LAPTOP
Mô hình dự kiến: Decision Tree Regressor

Đầu vào:
    dataset/train.csv
    dataset/valid.csv
    dataset/test.csv

Đầu ra:
    preprocessed_dataset/train.csv
    preprocessed_dataset/valid.csv
    preprocessed_dataset/test.csv
    valid_anomalies.csv
    test_anomalies.csv

QUY TẮC QUAN TRỌNG:
    Mọi tham số học từ dữ liệu như ngưỡng giá, trung vị
    và bảng mã đều chỉ được tính từ tập TRAIN.

    Sau đó, sử dụng lại các tham số này cho VALID và TEST
    để tránh rò rỉ dữ liệu (Data Leakage).

CÁC BƯỚC:
    1. Phát hiện dòng bất thường.
    2. Loại bỏ dòng lỗi khỏi TRAIN.
    3. Sửa các giá trị không hợp lý.
    4. Tách thông tin CPU.
    5. Tách thông tin GPU.
    6. Đánh dấu các giá trị bị thiếu.
    7. Học tham số từ TRAIN.
    8. Điền giá trị thiếu.
    9. Tạo đặc trưng mới.
    10. Mã hóa dữ liệu và chọn các cột đầu vào.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd


# 1. CẤU HÌNH

# Xác định thư mục chứa file pipeline
MODULE_DIR = Path(__file__).resolve().parent

# Các loại lỗi khiến một dòng trong TRAIN bị loại bỏ
ANOMALY_RULES_TO_REMOVE = [
    "duplicate_row",        # Dòng bị trùng hoàn toàn
    "price_placeholder",    # Giá giữ chỗ: 1.000.000đ
    "new_price_too_low",     # Laptop mới nhưng giá quá thấp
    "high_ram_low_price"     # RAM >= 32GB nhưng giá < 8 triệu
]

# Các cột phân loại cần được chuyển thành số
CATEGORICAL_COLUMNS = [
    "brand",
    "cosmetic_condition_group",
    "cpu_line_tier",
    "cpu_power_class",
    "gpu_type"
]

# Các cột số có thể bị thiếu giá trị
NUMERIC_COLUMNS = [
    "ram_gb",
    "ssd_gb",
    "hdd_gb",
    "gpu_vram_gb",
    "screen_size_in",
    "screen_width_px",
    "screen_height_px",
    "cpu_gen",
    "apple_gpu_cores"
]

# Các cột cần đánh dấu tình trạng thiếu trước khi điền giá trị
MISSING_FLAG_COLUMNS = [
    "ram_gb",
    "ssd_gb",
    "gpu_vram_gb",
    "screen_size_in",
    "screen_width_px",
    "cpu_gen"
]


# 2. CÁC HÀM HỖ TRỢ

# Thứ tự mức độ nghiêm trọng của các dòng bất thường
SEVERITY_ORDER = {
    "error": 3,
    "mild": 2,
    "watch": 1
}

# Nhận diện các dòng CPU phổ thông giá rẻ
LOW_END_CPU_PATTERN = (
    r"Celeron|Pentium|Atom|Athlon|\bN\d{3,4}\b"
)

# Các mức dung lượng SSD thường gặp
COMMON_SSD_SIZES = [
    0, 32, 64, 120, 128, 240, 250, 256,
    480, 500, 512, 750, 1024, 1536, 2048,
    2560, 3072, 4096, 5120, 6144, 8192
]

# Các cột cấu hình chính dùng để kiểm tra dữ liệu thiếu
KEY_CONFIG_COLUMNS = [
    "cpu_model_normalized",
    "ram_gb",
    "ssd_gb",
    "gpu_model_normalized",
    "screen_size_in",
    "screen_width_px"
]


def format_currency(value):
    """Chuyển số tiền thành dạng có dấu phân cách hàng nghìn."""
    return f"{value:,.0f}đ".replace(",", ".")


def format_number_or_missing(value):
    """Hiển thị số hoặc thông báo nếu giá trị bị thiếu."""
    if pd.isna(value):
        return "thiếu"

    return f"{value:g}"


def extract_cpu_tier(name):
    """Lấy phân khúc CPU từ tên, ví dụ Intel Core i5-13420H -> Core i5."""

    text = str(name).strip().lower()

    if not text or text == "nan" or "đề xuất" in text:
        return None

    match = (
        re.search(r"\bapple\s+m([1-6])(?:\s+(pro|max|ultra))?\b", text)
        or re.search(r"^m([1-6])(?:\s+(pro|max|ultra))?\b", text)
    )

    if match and not re.search(r"intel|amd|ryzen|core", text):
        return f"Apple M{match.group(1)}" + (
            f" {match.group(2).capitalize()}"
            if match.group(2) else ""
        )

    match = re.search(
        r"ultra\s*(?:processor\s*)?-?\s*x?\s*([579])\b",
        text
    )

    if match:
        return f"Core Ultra {match.group(1)}"

    match = re.search(
        r"(?<![a-z])i([3579])(?![0-9a-z])",
        text
    )

    if match:
        return f"Core i{match.group(1)}"

    match = re.search(
        r"\bcore\s*-?\s*([3579])(?![0-9a-z])",
        text
    )

    if match and "ryzen" not in text:
        return f"Core {match.group(1)}"

    match = re.search(
        r"ryzen(?:\s+ai)?\s*-?\s*([3579])\b",
        text
    )

    if match:
        return f"Ryzen {match.group(1)}"

    if "celeron" in text or "pentium" in text:
        return "Celeron/Pentium"

    if "snapdragon" in text:
        return "Snapdragon"

    return None


def extract_intel_generation(name):
    """Lấy thế hệ CPU Intel từ mã chip, ví dụ i5-13420H -> 13."""

    match = re.search(
        r"i[3579][-\s]*(\d{4,5})",
        str(name),
        re.I
    )

    if not match:
        return np.nan

    code = match.group(1)

    if len(code) == 5 or code[0] == "1":
        generation = int(code[:2])
    else:
        generation = int(code[0])

    if 1 <= generation <= 14:
        return float(generation)

    return np.nan


def get_ram_group(ram_value):
    """Chia dung lượng RAM thành các nhóm."""

    if pd.isna(ram_value):
        return None

    if ram_value <= 8:
        return "<=8GB"

    if ram_value <= 16:
        return "16GB"

    if ram_value <= 32:
        return "24-32GB"

    return ">=48GB"


def add_temporary_columns(dataframe):
    """Tạo các cột tạm phục vụ việc phát hiện giá bất thường."""

    dataframe = dataframe.copy()

    cpu_name = dataframe["cpu_model_normalized"].fillna("")

    dataframe["log_price"] = np.log1p(dataframe["price_vnd"])

    dataframe["cpu_tier"] = cpu_name.apply(
        extract_cpu_tier
    )

    dataframe["cpu_generation"] = cpu_name.apply(
        extract_intel_generation
    )

    dataframe["ram_group"] = dataframe["ram_gb"].apply(
        get_ram_group
    )

    return dataframe


# 3. HỌC NGƯỠNG PHÁT HIỆN BẤT THƯỜNG TỪ TRAIN

def learn_anomaly_thresholds(train):

    dataframe = add_temporary_columns(train)

    # 1. Tính ngưỡng giá cao cho máy mới và máy đã qua sử dụng
    # Công thức: Q3 + 2 * IQR trên log giá

    high_price_thresholds = {}

    for group_name, group in dataframe.groupby(
        "condition_type"
    )["log_price"]:

        first_quartile = group.quantile(0.25)
        third_quartile = group.quantile(0.75)

        high_price = np.expm1(
            third_quartile
            + 2 * (third_quartile - first_quartile)
        )

        high_price_thresholds[group_name] = high_price

    # 2. Tính khoảng giá thông thường theo nhóm CPU
    # Sử dụng khoảng 1.5 * IQR

    def calculate_price_ranges(columns, min_samples):

        result = {}

        grouped_data = dataframe.dropna(
            subset=columns
        ).groupby(columns)

        for group_key, group in grouped_data:

            if len(group) >= min_samples:

                quartiles = group["log_price"].quantile(
                    [0.25, 0.75]
                )

                first_quartile = quartiles.loc[0.25]
                third_quartile = quartiles.loc[0.75]

                interquartile_range = (
                    third_quartile - first_quartile
                )

                sample_count = len(group)
                median_price = group["price_vnd"].median()

                lower_bound = (
                    first_quartile
                    - 1.5 * interquartile_range
                )

                upper_bound = (
                    third_quartile
                    + 1.5 * interquartile_range
                )

                result[group_key] = (
                    sample_count,
                    median_price,
                    lower_bound,
                    upper_bound
                )

        return result

    thresholds = {
        "high_price": high_price_thresholds,

        "cpu_tier": calculate_price_ranges(
            ["condition_type", "cpu_tier"], 8
        ),

        "cpu_tier_ram": calculate_price_ranges(
            ["condition_type", "cpu_tier", "ram_group"], 5
        )
    }

    return thresholds



# 4. PHÁT HIỆN CÁC DÒNG BẤT THƯỜNG

def detect_anomalies(
    dataframe,
    thresholds,
    index_column_name="row_index"
):
    """Tìm các dòng bất thường mà không thay đổi dữ liệu gốc."""

    dataframe = dataframe.reset_index(drop=True)

    working_data = add_temporary_columns(dataframe)

    # Lưu các lỗi tìm được theo từng dòng
    anomalies_by_row = {}

    # Hàm thêm thông tin bất thường vào danh sách
    def add_anomaly(
        condition,
        name,
        severity,
        note_func,
        suggested_action
    ):

        for row_index in working_data.index[condition]:

            if row_index not in anomalies_by_row:
                anomalies_by_row[row_index] = []

            note = note_func(working_data.loc[row_index])

            anomaly_info = (
                name,
                severity,
                note,
                suggested_action
            )

            anomalies_by_row[row_index].append(anomaly_info)

    cpu = working_data["cpu_model_normalized"].fillna("")
    gpu = working_data["gpu_model_normalized"].fillna("")

    # ===== NHÓM ERROR =====

    # Kiểm tra các dòng bị trùng hoàn toàn
    group_key = (
        working_data.fillna("NA")
        .astype(str)
        .apply("|".join, axis=1)
    )

    first_duplicate_index = (
        group_key.index.to_series()
        .groupby(group_key)
        .transform("first")
    )

    add_anomaly(
        group_key.duplicated(),
        "duplicate_row",
        "error",
        lambda row: (
            f"Trùng 100% cả 16 cột với dòng "
            f"{first_duplicate_index[row.name]} "
            f"(cùng giá {format_currency(row['price_vnd'])}, "
            "cùng cấu hình). "
            "Không có id/link nên có thể là 2 tin đăng khác nhau, "
            "nhưng nếu giữ cả hai thì cùng một mẫu có thể rơi vào "
            "cả fold train lẫn fold validation khi cross-validation."
        ),
        "khử trùng: giữ 1 bản (hoặc dùng GroupKFold)"
    )

    # Kiểm tra giá giữ chỗ
    add_anomaly(
        working_data["price_vnd"] == 1_000_000,
        "price_placeholder",
        "error",
        lambda row: (
            f"Giá đúng 1.000.000đ (mức thấp nhất toàn bộ dữ liệu) "
            f"cho máy {row['condition_type']}, "
            f"RAM {format_number_or_missing(row['ram_gb'])}GB, "
            f"SSD {format_number_or_missing(row['ssd_gb'])}GB: "
            "gần như chắc chắn là giá đặt cọc/giữ chỗ, không phải giá bán."
        ),
        "loại khỏi train hoặc kiểm tra lại nguồn"
    )

    # Kiểm tra laptop mới nhưng có giá quá thấp
    low_end_cpu_mask = cpu.str.contains(
        LOW_END_CPU_PATTERN,
        regex=True
    )

    new_low_price_mask = (
        (working_data["condition_type"] == "new")
        & (working_data["price_vnd"] < 5_000_000)
    )

    add_anomaly(
        new_low_price_mask & ~low_end_cpu_mask,
        "new_price_too_low",
        "error",
        lambda row: (
            f"Máy mới giá {format_currency(row['price_vnd'])} "
            f"nhưng CPU '{row['cpu_model_normalized']}', "
            f"RAM {format_number_or_missing(row['ram_gb'])}GB, "
            f"SSD {format_number_or_missing(row['ssd_gb'])}GB: "
            "giá quá thấp so với cấu hình, nhiều khả năng là giá "
            "trả góp/trả trước chứ không phải giá bán."
        ),
        "kiểm tra thủ công; nhiều khả năng loại"
    )

    # CPU phổ thông giá rẻ được đưa vào nhóm theo dõi
    add_anomaly(
        new_low_price_mask & low_end_cpu_mask,
        "new_price_low_entry_cpu",
        "watch",
        lambda row: (
            f"Máy mới giá {format_currency(row['price_vnd'])}; "
            f"CPU '{row['cpu_model_normalized']}' thuộc dòng "
            "phổ thông giá rẻ nên mức giá này có thể hợp lệ."
        ),
        "giữ; theo dõi"
    )

    # RAM cao nhưng giá bán quá thấp
    add_anomaly(
        (working_data["ram_gb"] >= 32)
        & (working_data["price_vnd"] < 8_000_000),
        "high_ram_low_price",
        "error",
        lambda row: (
            f"RAM {format_number_or_missing(row['ram_gb'])}GB "
            f"nhưng giá chỉ {format_currency(row['price_vnd'])}: "
            "RAM từ 32GB thường đi kèm giá cao hơn nhiều, "
            "cấu hình và giá mâu thuẫn nhau."
        ),
        "kiểm tra thủ công; nhiều khả năng loại"
    )

    # Kiểm tra tên CPU bắt đầu bằng dấu hai chấm
    def make_cpu_colon_note(row):

        cpu_text_value = row["cpu_model_normalized"].strip()

        architecture_only = (
            "Lake" in cpu_text_value
            and "Core" not in cpu_text_value
            and "Ryzen" not in cpu_text_value
        )

        if architecture_only:
            description = "chỉ là tên kiến trúc/thế hệ chip của Intel"
        else:
            description = "chỉ ghi dòng chip"

        return (
            f"cpu_model = '{row['cpu_model']}': "
            f"bắt đầu bằng dấu ':' (crawl lấy dư ký tự) "
            f"và {description}, thiếu mã model cụ thể "
            "(vd 225H, 13420H) nên không xác định được CPU."
        )

    add_anomaly(
        cpu.str.match(r"^\s*:"),
        "cpu_colon_codename",
        "error",
        make_cpu_colon_note,
        "crawl lại cột CPU hoặc để NaN"
    )

    # Kiểm tra nhãn giao diện bị crawl nhầm vào cột CPU
    add_anomaly(
        cpu.str.contains("Đề xuất"),
        "cpu_ui_label",
        "error",
        lambda row: (
            f"cpu_model = '{row['cpu_model']}': đây có vẻ là chữ "
            "trên giao diện trang bán hàng (mục đề xuất) bị crawl "
            "nhầm vào cột CPU, không phải tên CPU."
        ),
        "đổi thành NaN hoặc crawl lại"
    )

    # Kiểm tra trường hợp CPU gốc có dữ liệu nhưng CPU chuẩn hóa bị trống
    add_anomaly(
        working_data["cpu_model"].notna()
        & working_data["cpu_model_normalized"].isna(),
        "cpu_norm_lost",
        "error",
        lambda row: (
            f"cpu_model = '{row['cpu_model']}' còn nguyên nhưng "
            "cpu_model_normalized bị trống: bước chuẩn hóa không "
            "nhận ra mã này nên làm mất giá trị."
        ),
        "bổ sung quy tắc chuẩn hóa cho mã này"
    )

    # Kiểm tra tên GPU không hợp lệ
    def make_invalid_gpu_note(row):

        gpu_name = row["gpu_model_normalized"]

        if "RTX 6144" in gpu_name:
            suggestion = (
                "6144 nhiều khả năng là VRAM (6144MB = 6GB) "
                "bị nhầm thành số hiệu GPU"
            )

        elif "RTX 1650" in gpu_name:
            suggestion = (
                "dòng RTX 1650 không tồn tại, "
                "nhiều khả năng là GTX 1650"
            )

        else:
            suggestion = (
                "dòng GTX 30xx không tồn tại, "
                "nhiều khả năng là RTX 30xx"
            )

        return (
            f"gpu_model_normalized = '{gpu_name}' "
            f"không phải tên GPU hợp lệ: {suggestion}."
        )

    add_anomaly(
        gpu.str.contains(
            r"RTX 6144|GTX 30\d0|RTX 1650",
            regex=True
        ),
        "gpu_invalid_name",
        "error",
        make_invalid_gpu_note,
        "sửa tên GPU theo cpu/gpu_model gốc hoặc để NaN"
    )

    # Kiểm tra dung lượng HDD có khả năng bị ghi nhầm từ SSD
    add_anomaly(
        working_data["hdd_gb"].isin([512, 1280]),
        "hdd_likely_ssd",
        "error",
        lambda row: (
            f"hdd_gb = {format_number_or_missing(row['hdd_gb'])}GB "
            f"(ssd_gb = {format_number_or_missing(row['ssd_gb'])}): "
            "ổ HDD 512GB/1280GB gần như không tồn tại, "
            "nhiều khả năng đây là ổ SSD bị ghi nhầm vào cột HDD."
        ),
        "kiểm tra; cân nhắc chuyển sang ssd_gb"
    )

    # Đếm số trường cấu hình bị thiếu trong mỗi dòng
    missing_count = working_data[KEY_CONFIG_COLUMNS].isna().sum(axis=1)

    def make_missing_config_note(row):

        missing_columns = []

        for column_name in KEY_CONFIG_COLUMNS:
            if pd.isna(row[column_name]):
                missing_columns.append(column_name)

        return (
            f"Thiếu {len(missing_columns)}/6 trường cấu hình chính "
            f"({', '.join(missing_columns)}): "
            f"quá ít thông tin để dùng, giá {format_currency(row['price_vnd'])}."
        )

    add_anomaly(
        missing_count >= 5,
        "sparse_row_severe",
        "error",
        make_missing_config_note,
        "loại, hoặc điền lại từ nguồn"
    )

    add_anomaly(
        missing_count == 4,
        "sparse_row",
        "mild",
        make_missing_config_note,
        "giữ, thêm cờ *_is_missing"
    )

    # ===== NHÓM MILD =====

    # Kiểm tra CPU thiếu tên hãng
    def add_cpu_brand(cpu_text_value):

        if cpu_text_value.startswith("Ryzen"):
            return "AMD " + cpu_text_value

        if cpu_text_value.startswith("Core"):
            return "Intel " + cpu_text_value

        return "Intel Core " + cpu_text_value

    missing_brand_mask = (
        cpu.str.match(r"^i\d")
        | cpu.str.match(r"^(Ryzen|Ultra|Core)\b")
    )

    add_anomaly(
        missing_brand_mask,
        "cpu_missing_brand",
        "mild",
        lambda row: (
            f"cpu_model_normalized = '{row['cpu_model_normalized']}' "
            f"thiếu tên hãng (nên viết "
            f"'{add_cpu_brand(row['cpu_model_normalized'])}'). "
            "Ý nghĩa vẫn rõ nhưng nếu không chuẩn hóa thì cùng một CPU "
            "bị mã hóa thành hai giá trị khác nhau."
        ),
        "chuẩn hóa: thêm tên hãng"
    )

    # Kiểm tra trường hợp cột GPU đang chứa số nhân GPU Apple
    add_anomaly(
        gpu.str.contains(
            r"nhân|nhận|lõi|Lõi|Neural",
            regex=True
        ),
        "gpu_apple_core_text",
        "mild",
        lambda row: (
            f"gpu_model_normalized = '{row['gpu_model_normalized']}': "
            "ghi số nhân GPU của chip Apple chứ không phải tên GPU, "
            "nên cột này không phân biệt được GPU. "
            "Số nhân vẫn là thông tin hữu ích nếu tách ra cột riêng."
        ),
        "tách số nhân ra cột riêng, đặt loại GPU = 'Apple'"
    )

    # Giải thích những dung lượng SSD không phổ biến
    def explain_ssd_size(value):

        for main_drive_size in [128, 256, 512, 1024, 2048, 4096]:

            for secondary_drive_size in [8, 16, 32, 64, 128, 256, 512]:

                if main_drive_size + secondary_drive_size == value:

                    return (
                        f"có thể là tổng {main_drive_size}GB "
                        f"+ {secondary_drive_size}GB "
                        "(ổ chính cộng ổ phụ hoặc bộ nhớ đệm)"
                    )

        return "không khớp tổ hợp ổ thường gặp nào"

    add_anomaly(
        working_data["ssd_gb"].notna()
        & ~working_data["ssd_gb"].isin(COMMON_SSD_SIZES),
        "ssd_nonstandard",
        "mild",
        lambda row: (
            f"ssd_gb = {format_number_or_missing(row['ssd_gb'])}GB "
            "không phải mức dung lượng phổ biến: "
            f"{explain_ssd_size(row['ssd_gb'])}."
        ),
        "chuẩn hóa về mức gần nhất hoặc để NaN"
    )

    # Kiểm tra nhãn hãng laptop không rõ ràng
    def make_brand_note(row):

        if row["brand"] == "intel":
            return (
                "brand = 'intel': đây là hãng CPU chứ không phải "
                "hãng laptop, nên không biết hãng laptop thật."
            )

        return (
            f"brand = 'Hãng khác': nhóm gộp các hãng nhỏ "
            f"(CPU: {row['cpu_model_normalized']}), "
            "không phải tên hãng cụ thể."
        )

    add_anomaly(
        working_data["brand"].isin(["intel", "Hãng khác"]),
        "brand_label_issue",
        "mild",
        make_brand_note,
        "chuẩn hóa: gộp thành 'Other'"
    )

    # ===== NHÓM WATCH =====

    high_price_thresholds = thresholds["high_price"]

    add_anomaly(
        working_data["price_vnd"]
        > working_data["condition_type"].map(high_price_thresholds),
        "price_extreme_high",
        "watch",
        lambda row: (
            f"Giá {format_currency(row['price_vnd'])} vượt ngưỡng "
            f"{format_currency(high_price_thresholds[row['condition_type']])} "
            f"của nhóm {row['condition_type']} (Q3 + 2×IQR trên log giá); "
            f"cấu hình RAM {format_number_or_missing(row['ram_gb'])}GB, "
            f"SSD {format_number_or_missing(row['ssd_gb'])}GB, "
            f"hãng {row['brand']} nên mức giá này có thể hợp lệ."
        ),
        "giữ; theo dõi (dùng log giá / mô hình ít nhạy với outlier)"
    )

    # Kiểm tra cấu hình phần cứng rất hiếm gặp
    def make_extreme_hardware_note(row):

        missing_columns = []

        if row["ram_gb"] >= 128:
            missing_columns.append(
                f"RAM {format_number_or_missing(row['ram_gb'])}GB"
            )

        if row["ssd_gb"] >= 4096:
            missing_columns.append(
                f"SSD {format_number_or_missing(row['ssd_gb'])}GB"
            )

        if row["gpu_vram_gb"] >= 24:
            missing_columns.append(
                f"VRAM {format_number_or_missing(row['gpu_vram_gb'])}GB"
            )

        return (
            f"{', '.join(missing_columns)}: cấu hình workstation/flagship "
            f"rất hiếm; giá {format_currency(row['price_vnd'])} "
            "tương xứng nên có thể hợp lệ."
        )

    add_anomaly(
        (working_data["ram_gb"] >= 128)
        | (working_data["ssd_gb"] >= 4096)
        | (working_data["gpu_vram_gb"] >= 24),
        "hardware_extreme",
        "watch",
        make_extreme_hardware_note,
        "giữ; theo dõi"
    )

    add_anomaly(
        working_data["ram_gb"].isin([2, 6, 20]),
        "ram_rare_value",
        "watch",
        lambda row: (
            f"RAM {format_number_or_missing(row['ram_gb'])}GB "
            f"hiếm gặp ở laptop (giá {format_currency(row['price_vnd'])}); "
            "có thể là máy rất cũ (2GB) hoặc RAM cộng gộp onboard "
            "+ khe rời (vd 4+2, 8+12)."
        ),
        "giữ; kiểm tra"
    )

    add_anomaly(
        working_data["screen_size_in"].isin([10.0, 20.0]),
        "screen_size_odd",
        "watch",
        lambda row: (
            f"Màn hình {format_number_or_missing(row['screen_size_in'])} "
            f"inch ít gặp ở laptop (giá {format_currency(row['price_vnd'])}); "
            "có thể không phải laptop thông thường hoặc nhập sai."
        ),
        "kiểm tra"
    )

    # ===== LUẬT GIÁ THEO NHÓM CPU =====
    # Chỉ xét những dòng chưa bị gắn luật bất thường ở trên

    for row_index, row in working_data.iterrows():

        cpu_tier_key = (
            row["condition_type"],
            row["cpu_tier"]
        )

        if row_index in anomalies_by_row:
            continue

        if cpu_tier_key not in thresholds["cpu_tier"]:
            continue

        sample_count, median_price, lower_bound, upper_bound = (
            thresholds["cpu_tier"][cpu_tier_key]
        )

        if lower_bound <= row["log_price"] <= upper_bound:
            continue

        anomaly_info = check_price_by_cpu(
            row,
            sample_count,
            median_price,
            lower_bound,
            thresholds["cpu_tier_ram"]
        )

        anomalies_by_row[row_index] = [anomaly_info]

    # ===== GỘP KẾT QUẢ THÀNH BẢNG =====

    row_indices = sorted(anomalies_by_row)

    result_df = dataframe.loc[row_indices].copy()

    result_df.insert(
        0,
        index_column_name,
        row_indices
    )

    # Chuẩn bị các cột kết quả bằng vòng lặp để dễ theo dõi
    severity_values = []
    anomaly_type_values = []
    note_values = []
    action_values = []

    for row_index in row_indices:

        row_anomalies = anomalies_by_row[row_index]

        row_severities = []
        row_anomaly_types = []
        row_notes = []
        unique_actions = []

        for anomaly_info in row_anomalies:

            row_severities.append(anomaly_info[1])
            row_anomaly_types.append(anomaly_info[0])
            row_notes.append(anomaly_info[2])

            action = anomaly_info[3]

            if action not in unique_actions:
                unique_actions.append(action)

        highest_severity = max(
            row_severities,
            key=SEVERITY_ORDER.get
        )

        severity_values.append(highest_severity)
        anomaly_type_values.append(";".join(row_anomaly_types))
        note_values.append(" | ".join(row_notes))
        action_values.append(" | ".join(unique_actions))

    result_df.insert(1, "severity", severity_values)
    result_df.insert(2, "anomaly_types", anomaly_type_values)
    result_df.insert(3, "note", note_values)
    result_df.insert(4, "suggested_action", action_values)

    return result_df


def check_price_by_cpu(
    row,
    sample_count,
    median_price,
    lower_bound,
    ram_thresholds
):
    """Đánh giá giá laptop so với các máy có cùng nhóm CPU."""

    is_low_price = row["log_price"] < lower_bound

    if is_low_price:
        name = "price_low_vs_cpu_tier"
    else:
        name = "price_high_vs_cpu_tier"

    price_ratio = row["price_vnd"] / median_price

    generation = row["cpu_generation"]
    ram_group = row["ram_group"]

    # So sánh thêm giá trong nhóm có cùng dung lượng RAM
    is_reasonable_within_ram_group = False
    ram_group_median = None

    ram_group_key = (
        row["condition_type"],
        row["cpu_tier"],
        ram_group
    )

    if ram_group_key in ram_thresholds:

        _, ram_group_median, lower_ram_bound, upper_ram_bound = (
            ram_thresholds[ram_group_key]
        )

        if is_low_price:
            is_reasonable_within_ram_group = (
                row["log_price"] >= lower_ram_bound
                and price_ratio >= 0.45
            )
        else:
            is_reasonable_within_ram_group = (
                row["log_price"] <= upper_ram_bound
            )

    opening_note = (
        f"Giá {format_currency(row['price_vnd'])} "
        f"= {price_ratio:.2f}× trung vị "
        f"{format_currency(median_price)} của nhóm "
        f"{row['condition_type']} / {row['cpu_tier']} "
        f"(n={sample_count}); "
        f"lệch {'thấp' if is_low_price else 'cao'} ngoài rào 1.5×IQR."
    )

    if is_low_price and pd.notna(generation) and generation <= 8:

        return (
            name,
            "watch",
            f"{opening_note} CPU thuộc thế hệ {int(generation)} "
            "(đời cũ), tier gộp nhiều đời nên giá thấp có thể hợp lệ.",
            "giữ; theo dõi (CPU đời cũ)"
        )

    if (
        is_low_price
        and round(price_ratio, 2) < 0.40
        and (
            row["condition_type"] == "new"
            or (pd.notna(generation) and generation >= 9)
        )
    ):

        return (
            name,
            "error",
            f"{opening_note} Giá dưới 40% trung vị và là máy mới "
            "hoặc CPU đời mới (thế hệ >= 9), nhiều khả năng là "
            "giá trả góp/đặt cọc hoặc sai giá.",
            "kiểm tra thủ công; nhiều khả năng loại hoặc sửa giá"
        )

    if (
        is_low_price
        and row["condition_type"] == "used"
        and round(price_ratio, 2) < 0.40
        and pd.isna(generation)
    ):

        return (
            name,
            "mild",
            f"{opening_note} Không xác định được đời CPU "
            "(tên CPU thiếu mã model) nên chưa loại trừ được "
            "máy đời cũ giá rẻ; cần đối chiếu cpu_model gốc.",
            "kiểm tra lại cpu_model gốc hoặc giá"
        )

    if is_reasonable_within_ram_group:

        return (
            name,
            "watch",
            f"{opening_note} Khi so trong cùng nhóm RAM ({ram_group}, "
            f"trung vị {format_currency(ram_group_median)}) "
            "thì mức giá nằm trong khoảng bình thường, "
            "nên có thể hợp lệ do cấu hình.",
            "giữ; theo dõi"
        )

    if ram_group_median is not None:
        ram_note = (
            f" Với cùng RAM ({ram_group}) trung vị "
            f"{format_currency(ram_group_median)} vẫn lệch."
        )
    else:
        ram_note = " Nhóm RAM quá ít mẫu để đối chiếu thêm."

    return (
        name,
        "mild",
        f"{opening_note}{ram_note} Cần kiểm tra lại giá hoặc tên CPU.",
        "kiểm tra giá hoặc CPU gốc"
    )


# PHẦN B: TÁCH THÔNG TIN CPU

UNKNOWN_VALUE = "Không rõ"


def normalize_text(text):
    """Chuẩn hóa tên CPU trước khi tách thông tin."""

    text = str(text).strip().lower()

    # Loại bỏ dấu hai chấm thừa do quá trình crawl
    text = text.lstrip(":").strip()

    # Loại bỏ ký hiệu thương hiệu
    text = text.replace("®", " ").replace("™", " ")

    # Sửa một số lỗi ghi nhận thường gặp
    text = re.sub(r"(core|ryzen|intel)tm\b", r"\1 ", text)
    text = re.sub(r"\bi(intel)\b", r"\1", text)
    text = re.sub(r"\badm\b", "amd", text)
    text = re.sub(r"\bryze\b", "ryzen", text)
    text = re.sub(r"\bryzen al\b", "ryzen ai", text)
    text = re.sub(r"\bcoreultra\b", "core ultra", text)
    text = re.sub(r"\bcore-i(\d)", r"core i\1", text)
    text = re.sub(r"intel, celeron", "intel celeron", text)

    # Chuẩn hóa khoảng trắng
    text = re.sub(r"\s+", " ", text)

    return text


# Tên kiến trúc Intel giúp suy ra dòng chip trong một số trường hợp
INTEL_ARCHITECTURES = {
    "arrow lake": "Core Ultra",
    "meteor lake": "Core Ultra",
    "lunar lake": "Core Ultra",
    "panther lake": "Core Ultra",
    "wildcat lake": "Core (series)"
}


def parse_cpu_info(raw_text, laptop_brand=None):
    """
    Tách tên CPU thành các thông tin:
    cpu_brand, cpu_line, cpu_tier, cpu_power, cpu_gen, cpu_status.

    cpu_status:
        ok       : Có đủ thông tin về CPU.
        inferred : Có thể suy ra một phần thông tin.
        partial  : Có tên CPU nhưng còn thiếu thông tin.
        junk     : Dữ liệu không phải tên CPU.
        missing  : Ô CPU bị thiếu.
    """

    parsed_cpu = {
        "cpu_brand": UNKNOWN_VALUE,
        "cpu_line": UNKNOWN_VALUE,
        "cpu_tier": UNKNOWN_VALUE,
        "cpu_power": UNKNOWN_VALUE,
        "cpu_gen": np.nan,
        "cpu_status": "missing"
    }

    if raw_text is None or (
        isinstance(raw_text, float) and np.isnan(raw_text)
    ):
        return parsed_cpu

    text = normalize_text(raw_text)

    parsed_cpu["cpu_status"] = "partial"

    # ---- 1. Nhận diện dữ liệu không phải tên CPU ----

    if text in {
        "ai đề xuất",
        "dòng cpu",
        "bộ vi xử lý",
        "công nghệ"
    }:

        parsed_cpu["cpu_status"] = "junk"
        return parsed_cpu

    if (
        re.search(r"\b(arc|iris|adreno)\b", text)
        or (
            re.match(r"^(gpu|cpu) \d+ (lõi|nhân)", text)
            and "hiệu năng" not in text
        )
    ):

        parsed_cpu["cpu_status"] = "junk"

        if "intel" in text:
            parsed_cpu["cpu_brand"] = "Intel"

        elif "qualcomm" in text:
            parsed_cpu["cpu_brand"] = "Qualcomm"

        return parsed_cpu

    # ---- 2. Xử lý trường hợp M3 đứng riêng ----

    if (
        re.fullmatch(r"m[1-9]", text)
        and laptop_brand not in (None, "Apple")
    ):

        if text in {"m3", "m5", "m7"}:

            parsed_cpu.update(
                cpu_brand="Intel",
                cpu_line="Core m",
                cpu_tier=text,
                cpu_status="inferred"
            )

        return parsed_cpu

    # ---- 3. Nhận diện CPU Apple ----

    match = re.search(
        r"\bm([1-9])\b(?:\s*(pro|max|ultra))?",
        text
    )

    apple_pro_match = re.search(
        r"\ba(1\d)\s*pro\b",
        text
    )

    is_apple_cpu = (
        (
            match
            and not re.search(
                r"intel|amd|ryzen|core|snapdragon|celeron|pentium",
                text
            )
        )
        or apple_pro_match
        or "apple" in text
    )

    if is_apple_cpu:

        parsed_cpu["cpu_brand"] = "Apple"

        if apple_pro_match:

            parsed_cpu.update(
                cpu_line="Apple A",
                cpu_tier="Pro",
                cpu_gen=float(apple_pro_match.group(1)),
                cpu_status="ok"
            )

        elif match:

            if match.group(2):
                cpu_tier = match.group(2).capitalize()
            else:
                cpu_tier = "Base"

            parsed_cpu.update(
                cpu_line="Apple M",
                cpu_tier=cpu_tier,
                cpu_gen=float(match.group(1)),
                cpu_status="ok"
            )

        return parsed_cpu

    # Trường hợp chỉ có số nhân CPU/GPU kiểu Apple
    if (
        re.match(r"^(cpu )?\d+ (lõi|nhân)", text)
        and "hiệu năng" in text
    ):

        if laptop_brand == "Apple":

            parsed_cpu.update(
                cpu_brand="Apple",
                cpu_line="Apple M",
                cpu_status="inferred"
            )

        else:
            parsed_cpu["cpu_status"] = "junk"

        return parsed_cpu

    # ---- 4. Nhận diện chip Arm không thuộc Apple ----

    if "rtx spark" in text or re.search(r"\bn1x\b", text):

        parsed_cpu.update(
            cpu_brand="NVIDIA",
            cpu_line="RTX Spark (N1X)"
        )

        return parsed_cpu

    if re.search(r"microsoft|\bsq[123]\b", text):

        parsed_cpu.update(
            cpu_brand="Qualcomm",
            cpu_line="Microsoft SQ"
        )

        return parsed_cpu

    # Nhận diện Qualcomm Snapdragon X
    is_snapdragon = (
        re.search(
            r"snapdragon|qualcomm|oryon|\bx[12][ep]?[- ]?\d|\bx2e|\bx1e|\bx1p",
            text
        )
        and not re.search(r"intel|ryzen|amd", text)
    )

    if is_snapdragon:

        parsed_cpu.update(
            cpu_brand="Qualcomm",
            cpu_line="Snapdragon X"
        )

        if (
            "elite" in text
            or "extreme" in text
            or re.search(r"\bx[12]e", text)
        ):
            cpu_tier = "Elite"

        elif (
            "plus" in text
            or "xplus" in text
            or "x-plus" in text
            or re.search(r"\bx[12]p", text)
        ):
            cpu_tier = "Plus"

        elif "lite" in text:
            cpu_tier = "Lite"

        else:
            cpu_tier = "Base"

        parsed_cpu["cpu_tier"] = cpu_tier
        parsed_cpu["cpu_status"] = "ok"

        if text in {"snapdragon"} or "oryon gen" in text:

            parsed_cpu["cpu_tier"] = UNKNOWN_VALUE
            parsed_cpu["cpu_status"] = "partial"

        else:

            if re.search(r"snapdragon x2|\bx2", text):
                parsed_cpu["cpu_gen"] = 2.0
            else:
                parsed_cpu["cpu_gen"] = 1.0

        return parsed_cpu

    # ---- 5. Nhận diện CPU AMD ----

    is_amd = (
        re.search(r"ryzen|\bamd\b|\br[3579][- ]\d|\br[3579] ", text)
        and not re.search(r"\bintel\b", text)
    )

    if is_amd:

        parsed_cpu["cpu_brand"] = "AMD"

        if re.search(r"\bpro a\d+|\ba\d+-\d+", text):

            parsed_cpu.update(
                cpu_line="AMD A-series (cũ)",
                cpu_tier="n/a",
                cpu_status="ok"
            )

            return parsed_cpu

        if "ai max" in text:

            parsed_cpu.update(
                cpu_line="Ryzen AI Max",
                cpu_tier="Max",
                cpu_status="ok",
                cpu_gen=3.0
            )

            return parsed_cpu

        # Nhận diện Ryzen AI
        if (
            "ryzen ai" in text
            and not re.search(r"ryzen\s*[3579]\s*\d{4}", text)
        ):

            parsed_cpu["cpu_line"] = "Ryzen AI"

            if re.search(r"\bhx\b", text):
                parsed_cpu["cpu_power"] = "HX"

            match = re.search(r"ryzen ai\s*([3579])\b", text)

            if match:
                parsed_cpu.update(
                    cpu_tier=match.group(1),
                    cpu_status="ok"
                )

            ai_model_match = re.search(
                r"\b(\d{3})\b",
                text[text.find("ai"):]
            )

            if match and ai_model_match:
                # AI 300 -> thế hệ 3, AI 400 -> thế hệ 4
                parsed_cpu["cpu_gen"] = float(
                    ai_model_match.group(1)[0]
                )
            else:
                parsed_cpu["cpu_gen"] = np.nan

            return parsed_cpu

        parsed_cpu["cpu_line"] = "Ryzen"

        match = (
            re.search(r"ryzen\s*-?\s*([3579])\b", text)
            or re.search(r"\br([3579])\b", text)
            or re.search(r"ryzen\s*([3579])", text)
        )

        if match:
            parsed_cpu.update(
                cpu_tier=match.group(1),
                cpu_status="ok"
            )

        # Mã CPU AMD có 4 chữ số thường thể hiện thế hệ chip
        # Mã 3 chữ số thuộc cách đặt tên mới nên không suy luận theo quy tắc cũ

        model_match = re.search(
            r"\b(\d{4})\s*([a-z]{1,2})?\b",
            re.sub(r"\d+\.\d+\s*ghz|\d+\s*mb", "", text)
        )

        if (
            model_match
            and not re.search(r"\d{4}\s*gb", text)
        ):

            parsed_cpu["cpu_gen"] = float(
                model_match.group(1)[0]
            )

            if model_match.group(2) in {
                "u", "h", "hs", "hx", "b"
            }:
                parsed_cpu["cpu_power"] = (
                    model_match.group(2).upper()
                )

        return parsed_cpu

    # ---- 6. Nhận diện CPU Intel ----

    parsed_cpu["cpu_brand"] = "Intel"

    if re.search(r"\bultra(?![a-z])", text):

        parsed_cpu["cpu_line"] = "Core Ultra"

        match = re.search(
            r"ultra\s*(?:processor\s*)?-?\s*([uxh]?)\s*([3579])\b",
            text
        )

        if match:

            if match.group(1) == "x":
                parsed_cpu["cpu_tier"] = "X" + match.group(2)
            else:
                parsed_cpu["cpu_tier"] = match.group(2)

            parsed_cpu["cpu_status"] = "ok"

        model_match = re.search(
            r"(?<![\d.])(\d{3})\s*(hx|h|u|v)?\b",
            re.sub(r"\d+\.\d+\s*ghz", "", text)
        )

        if model_match:

            parsed_cpu["cpu_gen"] = float(
                model_match.group(1)[0]
            )

            if model_match.group(2):
                parsed_cpu["cpu_power"] = (
                    model_match.group(2).upper()
                )

        else:

            for architecture, generation_value in [
                ("meteor", 1.0),
                ("arrow", 2.0),
                ("lunar", 2.0),
                ("panther", 3.0)
            ]:

                if architecture in text:
                    parsed_cpu["cpu_gen"] = generation_value

        return parsed_cpu

    # Nhận diện các dòng Intel Core
    core_i_match = re.search(
        r"(?<![a-z])i([3579])(?![0-9a-z])",
        text
    )

    core_m_match = re.search(
        r"core\s*m([3579])\b",
        text
    )

    new_core_match = re.search(
        r"\bcore\s*-?\s*([3579])(?![0-9a-z])",
        text
    )

    if core_i_match:

        parsed_cpu.update(
            cpu_line="Core i",
            cpu_tier="i" + core_i_match.group(1),
            cpu_status="ok"
        )

    elif core_m_match:

        parsed_cpu.update(
            cpu_line="Core m",
            cpu_tier="m" + core_m_match.group(1),
            cpu_status="ok"
        )

    elif re.search(r"core\s*2\s*(duo|quad)", text):

        parsed_cpu.update(
            cpu_line="Core 2 (cũ)",
            cpu_tier="n/a",
            cpu_status="ok"
        )

        return parsed_cpu

    elif new_core_match:

        parsed_cpu.update(
            cpu_line="Core (series)",
            cpu_tier=new_core_match.group(1),
            cpu_status="ok"
        )

    elif "celeron" in text:

        parsed_cpu.update(
            cpu_line="Celeron",
            cpu_tier="n/a",
            cpu_status="ok"
        )

        return parsed_cpu

    elif "pentium" in text:

        parsed_cpu.update(
            cpu_line="Pentium",
            cpu_tier="n/a",
            cpu_status="ok"
        )

        return parsed_cpu

    elif "xeon" in text:

        parsed_cpu.update(
            cpu_line="Xeon",
            cpu_tier="n/a",
            cpu_status="ok"
        )

        return parsed_cpu

    else:

        # Trường hợp chỉ có tên kiến trúc hoặc mã CPU chưa đủ thông tin
        for architecture, line in INTEL_ARCHITECTURES.items():

            if architecture in text:
                parsed_cpu.update(
                    cpu_line=line,
                    cpu_status="inferred"
                )

        if re.fullmatch(
            r"(\d{4}[a-z]\d?|\d{4}[a-z]{1,2}|n\d{4}|\d+ - n\d{4})",
            text
        ):
            parsed_cpu["cpu_brand"] = UNKNOWN_VALUE

        return parsed_cpu

    # ---- 7. Xác định thế hệ và hậu tố công suất của CPU ----

    cleaned_text = re.sub(
        r"\d+[.,]\d+\s*ghz|\d+\s*ghz|\d+\s*mb|"
        r"\d+\s*(nhân|luồng|cores|threads)|\bgen\s*\d+|\d+th\b",
        " ",
        text
    )

    if parsed_cpu["cpu_line"] == "Core i":

        cleaned_text_without_prefix = re.sub(
            r"i[3579]",
            " ",
            cleaned_text,
            count=1
        )

        model_match = re.search(
            r"(?<![\d.])(\d{4,5})\s*"
            r"(hx|hk|hq|mq|qm|h|u|p|g\d|y\d*|m)?"
            r"(?![a-z0-9])",
            cleaned_text_without_prefix
        )

        n_model_match = re.search(
            r"(?<![a-z0-9])(n\d{3})(?![a-z0-9])",
            cleaned_text_without_prefix
        )

        if model_match:

            code = model_match.group(1)

            # Cách xác định thế hệ từ mã CPU
            if len(code) == 5 or code[0] == "1":
                generation = int(code[:2])
            else:
                generation = int(code[0])

            parsed_cpu["cpu_gen"] = float(generation)

            if model_match.group(2):
                parsed_cpu["cpu_power"] = (
                    model_match.group(2).upper()
                )

        elif n_model_match:

            parsed_cpu["cpu_power"] = "N"
            parsed_cpu["cpu_gen"] = 12.0

        else:

            generation_match = (
                re.search(r"(\d{1,2})(?:th| gen|st|nd|rd)", text)
                or re.search(r"thế hệ(?: thứ)? (\d{1,2})", text)
                or re.search(r"\bgen (\d{1,2})", text)
            )

            if generation_match:
                parsed_cpu["cpu_gen"] = float(
                    generation_match.group(1)
                )

    elif parsed_cpu["cpu_line"] == "Core (series)":

        model_match = re.search(
            r"(?<![\d.])(\d{3})\s*(hx|h|u|v)?\b",
            cleaned_text
        )

        n_model_match = re.search(
            r"\b(n\d{3})\b",
            cleaned_text
        )

        if model_match:

            parsed_cpu["cpu_gen"] = float(
                model_match.group(1)[0]
            )

            if model_match.group(2):
                parsed_cpu["cpu_power"] = (
                    model_match.group(2).upper()
                )

        elif n_model_match:
            parsed_cpu["cpu_power"] = "N"

        if "raptor lake" in text and not model_match:
            parsed_cpu["cpu_gen"] = 1.0

    return parsed_cpu



# 8. PHÂN NHÓM CÔNG SUẤT CPU

def get_cpu_power_class(text):
    """Gom hậu tố CPU thành các nhóm U, P, H và HX."""

    if not isinstance(text, str) or text == UNKNOWN_VALUE:
        return UNKNOWN_VALUE

    text = text.upper()

    if text == "HX":
        return "HX"

    if text in {"H", "HS", "HQ", "HK", "MQ", "QM"}:
        return "H"

    if text == "P":
        return "P"

    if (
        text.startswith("G")
        or text in {"U", "Y", "N", "V", "M", "B"}
    ):
        return "U"

    return UNKNOWN_VALUE



# 9. TẠO CÁC ĐẶC TRƯNG CPU


def extract_cpu_features(
    dataframe,
    main_column="cpu_model_normalized",
    fallback_column="cpu_model",
    brand_column="brand"
):
    """
    Tách thông tin CPU từ tên đã chuẩn hóa.
    Nếu thiếu tên chuẩn hóa thì sử dụng tên CPU gốc.
    """

    cpu_text = dataframe[main_column].fillna(
        dataframe[fallback_column]
    )

    parsed_rows = []

    for cpu_name, laptop_brand_value in zip(
        cpu_text,
        dataframe[brand_column]
    ):

        parsed_cpu = parse_cpu_info(
            cpu_name,
            laptop_brand_value
        )

        parsed_rows.append(parsed_cpu)

    result_df = pd.DataFrame(
        parsed_rows,
        index=dataframe.index
    )

    result_df["cpu_power_class"] = (
        result_df["cpu_power"].map(get_cpu_power_class)
    )

    return pd.concat(
        [dataframe, result_df.drop(columns="cpu_power")],
        axis=1
    )


def combine_cpu_line_and_tier(row):
    """Ghép dòng CPU và phân khúc thành một tên thống nhất."""

    cpu_line = row["cpu_line"]
    cpu_tier = row["cpu_tier"]

    if row["cpu_brand"] == "Không rõ" or cpu_line == "Không rõ":
        return "Không rõ"

    if cpu_tier in ("n/a", "Không rõ"):
        return cpu_line

    if cpu_line == "Core i":
        return "Core " + cpu_tier

    if cpu_line == "Core (series)":
        return "Core " + cpu_tier + " (series)"

    if cpu_line == "Core m":
        return "Core " + cpu_tier

    if cpu_line == "Apple M":
        return "Apple M " + cpu_tier

    return cpu_line + " " + cpu_tier



# PHẦN C: PIPELINE TIỀN XỬ LÝ

# 10. ĐỌC VÀ GHI FILE

def load_data(name):
    """Đọc file CSV của tập train, valid hoặc test."""

    file_path = MODULE_DIR / "dataset" / f"{name}.csv"

    return pd.read_csv(
        file_path,
        encoding="utf-8-sig"
    )


def save_csv(result_df, file_path):
    """Lưu DataFrame thành file CSV."""

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        file_path,
        index=False,
        encoding="utf-8",
        float_format="%.10g",
        lineterminator="\n"
    )


# BƯỚC 2: LOẠI BỎ CÁC DÒNG LỖI KHỎI TRAIN

def remove_error_rows_from_train(train, anomaly_table):
    """Chỉ loại bỏ dòng lỗi khỏi TRAIN, giữ nguyên VALID và TEST."""

    rows_to_remove = []

    for row_position, error_types in zip(
        anomaly_table["train_row_index"],
        anomaly_table["anomaly_types"]
    ):

        # Tách các mã lỗi thành danh sách riêng
        for anomaly_type in error_types.split(";"):

            if anomaly_type in ANOMALY_RULES_TO_REMOVE:

                rows_to_remove.append(row_position)
                break

    train = train.drop(index=rows_to_remove)
    # Bỏ máy ghi HDD 512GB/1280GB (chỉ trên train)
    train = train[~train["hdd_gb"].isin([512, 1280])]

    return train.reset_index(drop=True)


# BƯỚC 3: SỬA CÁC GIÁ TRỊ KHÔNG HỢP LÝ

def fix_invalid_values(dataframe):

    dataframe = dataframe.copy()

    # HDD 512GB hoặc 1280GB có khả năng là SSD bị ghi nhầm cột
    # Vì chưa chắc chắn nên chuyển thành NaN để xử lý ở bước sau
    invalid_hdd_mask = dataframe["hdd_gb"].isin([512, 1280])

    # Máy không có SSD: số bên HDD chính là SSD, chuyển sang
    only_hdd_mask = invalid_hdd_mask & (dataframe["ssd_gb"] == 0)
    dataframe.loc[only_hdd_mask, "ssd_gb"] = dataframe.loc[only_hdd_mask, "hdd_gb"]
    dataframe.loc[only_hdd_mask, "hdd_gb"] = 0

    # Máy còn lại: để trống như cũ
    dataframe.loc[invalid_hdd_mask & ~only_hdd_mask, "hdd_gb"] = np.nan

    # Gộp các nhãn không phải tên hãng laptop cụ thể thành Other
    dataframe["brand"] = dataframe["brand"].replace({
        "intel": "Other",
        "Hãng khác": "Other"
    })

    return dataframe


# BƯỚC 4: TÁCH THÔNG TIN CPU

def extract_cpu_features_step(dataframe):
    """Tạo các đặc trưng CPU từ tên chip ban đầu."""

    dataframe = extract_cpu_features(dataframe)

    # Ghép dòng CPU và phân khúc thành một nhãn
    dataframe["cpu_line_tier"] = dataframe.apply(
        combine_cpu_line_and_tier,
        axis=1
    )

    # Đánh dấu CPU bị thiếu hoặc dữ liệu không hợp lệ
    dataframe["cpu_is_missing"] = (
        dataframe["cpu_status"].isin(["missing", "junk"])
        .astype(int)
    )

    return dataframe


# BƯỚC 5: TÁCH THÔNG TIN GPU

def extract_gpu_features(dataframe):
    """Phân loại GPU và lấy số nhân GPU Apple."""

    # Ưu tiên tên GPU đã chuẩn hóa
    # Nếu bị thiếu thì sử dụng tên GPU gốc
    gpu_name = (
        dataframe["gpu_model_normalized"]
        .fillna(dataframe["gpu_model"])
        .fillna("")
    )

    is_apple = (
        (dataframe["brand"] == "Apple")
        & (dataframe["cpu_brand"] != "Intel")
        & ~gpu_name.str.contains("Intel|Radeon", case=False)
    )


    # Nhận diện các loại GPU rời
    is_discrete_gpu = gpu_name.str.contains(
            r"RTX|GTX|GeForce|Quadro|\bMX ?\d|Radeon (?:RX|Pro)|Radeon 5[234]0\b|\bRX ?\d|Arc [AB]\d",
        case=False
    )

    has_gpu_name = gpu_name != ""

    # Mặc định là GPU chưa xác định
    dataframe["gpu_type"] = "unknown"

    # Có tên GPU thì tạm xếp vào nhóm tích hợp
    dataframe.loc[
        has_gpu_name,
        "gpu_type"
    ] = "integrated"

    # Nếu nhận diện là GPU rời thì cập nhật thành discrete
    dataframe.loc[
        is_discrete_gpu,
        "gpu_type"
    ] = "discrete"

    # Máy Apple được ưu tiên xếp vào nhóm apple
    dataframe.loc[
        is_apple,
        "gpu_type"
    ] = "apple"

    # Trích xuất số nhân GPU Apple
    gpu_cores = gpu_name.str.extract(
        r"(\d+)\s*(?:-?core|nhân|nhận|lõi)",
        flags=re.IGNORECASE
    )[0].astype(float)

    dataframe["apple_gpu_cores"] = np.where(
        is_apple,
        gpu_cores,
        0
    )

    # Đánh dấu các dòng thiếu thông tin GPU
    dataframe["gpu_is_missing"] = (
        ~has_gpu_name
    ).astype(int)

    return dataframe


# BƯỚC 6: ĐÁNH DẤU CÁC GIÁ TRỊ BỊ THIẾU

def add_missing_flags(dataframe):
    """
    Tạo các cột *_is_missing để lưu lại vị trí thiếu dữ liệu.
    Phải thực hiện trước khi điền giá trị.
    """

    for column in MISSING_FLAG_COLUMNS:

        dataframe[column + "_is_missing"] = (
            dataframe[column].isna().astype(int)
        )

    # Chuẩn hóa giá trị thiếu của cột tình trạng ngoại hình
    dataframe["cosmetic_condition_group"] = (
        dataframe["cosmetic_condition_group"].fillna("Missing")
    )

    return dataframe


def create_features_from_raw_data(dataframe):
    """
    Gộp các bước xử lý từ bước 3 đến bước 6.
    Những bước này sử dụng quy tắc cố định, không học tham số từ dữ liệu.
    """

    dataframe = fix_invalid_values(dataframe)

    dataframe = extract_cpu_features_step(dataframe)

    dataframe = extract_gpu_features(dataframe)

    dataframe = add_missing_flags(dataframe)

    return dataframe


# BƯỚC 7: HỌC THAM SỐ TỪ TRAIN

def get_group_columns(column):
    """Chọn các cột dùng để chia nhóm khi điền giá trị thiếu."""

    if column in ["gpu_vram_gb", "apple_gpu_cores"]:
        return ["condition_type", "gpu_type"]

    return ["condition_type", "brand"]


def create_group_key(dataframe, columns):
    """Ghép thông tin hai cột thành một khóa nhóm."""

    first_column = dataframe[columns[0]].astype(str)
    second_column = dataframe[columns[1]].astype(str)

    group_key = first_column + "|" + second_column

    return group_key


def learn_preprocessing_parameters(train):
    """
    Chỉ sử dụng TRAIN để học:
    - Trung vị dùng điền giá trị thiếu.
    - Bảng mã chuyển dữ liệu chữ thành số.
    """

    parameters = {
        "imputation": {},
        "encoding_maps": {}
    }

    # Học trung vị cho các cột số
    for column in NUMERIC_COLUMNS:

        group_columns = get_group_columns(column)

        group_key = create_group_key(
            train,
            group_columns
        )

        # Trung vị theo nhóm máy
        group_medians = train.groupby(group_key)[column].median()
        group_medians = group_medians.dropna().to_dict()

        # Trung vị theo tình trạng máy
        condition_medians = (
            train.groupby("condition_type")[column]
            .median()
        )

        condition_medians = condition_medians.dropna().to_dict()

        # Trung vị chung của TRAIN
        overall_median = float(train[column].median())

        parameters["imputation"][column] = {
            "by_group": group_medians,
            "by_condition": condition_medians,
            "overall": overall_median
        }

    # Tạo bảng mã cho các cột phân loại
    for column in CATEGORICAL_COLUMNS:

        unique_values = sorted(
            train[column].astype(str).unique()
        )

        encoding_map = {}

        for code, category_value in enumerate(unique_values):
            encoding_map[category_value] = code

        parameters["encoding_maps"][column] = encoding_map

    return parameters


# BƯỚC 8: ĐIỀN CÁC GIÁ TRỊ CÒN THIẾU

def fill_missing_values(dataframe, parameters):
    """
    Điền giá trị theo thứ tự:
    1. Trung vị của nhóm máy.
    2. Trung vị theo tình trạng máy.
    3. Trung vị chung của TRAIN.
    """

    dataframe = dataframe.copy()

    for column, column_params in parameters["imputation"].items():

        group_columns = get_group_columns(column)

        group_key = create_group_key(
            dataframe,
            group_columns
        )

        # Bước 1: điền bằng trung vị của nhóm máy
        group_medians = group_key.map(
            column_params["by_group"]
        )

        dataframe[column] = dataframe[column].fillna(
            group_medians
        )

        # Bước 2: điền bằng trung vị theo tình trạng máy
        condition_medians = dataframe["condition_type"].map(
            column_params["by_condition"]
        )

        dataframe[column] = dataframe[column].fillna(
            condition_medians
        )

        # Bước 3: điền bằng trung vị chung của TRAIN
        dataframe[column] = dataframe[column].fillna(
            column_params["overall"]
        )

    return dataframe


# BƯỚC 9: TẠO CÁC ĐẶC TRƯNG TỔNG HỢP

def create_combined_features(dataframe):

    # Đánh dấu laptop mới: 1 là máy mới, 0 là máy đã sử dụng
    dataframe["is_new"] = (
        dataframe["condition_type"] == "new"
    ).astype(int)

    # Tính độ phân giải màn hình theo megapixel
    dataframe["screen_megapixels"] = (
        dataframe["screen_width_px"]
        * dataframe["screen_height_px"]
        / 1e6
    ).round(4)

    # Tính tổng dung lượng lưu trữ
    dataframe["total_storage_gb"] = (
        dataframe["ssd_gb"] + dataframe["hdd_gb"]
    )

    # Đánh dấu laptop có ổ HDD hay không
    dataframe["has_hdd"] = (
        dataframe["hdd_gb"] > 0
    ).astype(int)

    return dataframe


# BƯỚC 10: MÃ HÓA VÀ CHỌN CÁC CỘT ĐẦU VÀO

def encode_and_select_columns(dataframe, parameters):
    """
    Mã hóa dữ liệu phân loại theo bảng mã của TRAIN.
    Giá trị chưa từng xuất hiện trong TRAIN được gán mã -1.
    """

    for column, encoding_map in parameters["encoding_maps"].items():

        # Chuyển giá trị chữ thành mã số
        encoded_values = (
            dataframe[column].astype(str).map(encoding_map)
        )

        # Giá trị mới chưa xuất hiện trong TRAIN được gán -1
        encoded_values = encoded_values.fillna(-1)

        dataframe[column] = encoded_values.astype(int)

    # Xác định các cột đặc trưng đầu vào
    feature_columns = []

    feature_columns.extend(CATEGORICAL_COLUMNS)

    feature_columns.append("is_new")

    feature_columns.extend(NUMERIC_COLUMNS)

    feature_columns.extend([
        "screen_megapixels",
        "total_storage_gb",
        "has_hdd",
        "cpu_is_missing",
        "gpu_is_missing"
    ])

    for column in MISSING_FLAG_COLUMNS:
        feature_columns.append(column + "_is_missing")

    # Lấy các cột đặc trưng
    result = dataframe[feature_columns].copy()

    # Giữ lại giá gốc và log giá làm biến mục tiêu
    result["price_vnd"] = dataframe["price_vnd"]

    result["log_price"] = (
        np.log1p(dataframe["price_vnd"]).round(8)
    )

    return result


# KẾT HỢP CÁC BƯỚC TIỀN XỬ LÝ

def transform_dataset(dataframe, parameters):
    """Biến dữ liệu gốc thành dữ liệu đã được tiền xử lý."""

    dataframe = create_features_from_raw_data(dataframe)

    dataframe = fill_missing_values(
        dataframe,
        parameters
    )

    dataframe = create_combined_features(dataframe)

    result = encode_and_select_columns(
        dataframe,
        parameters
    )

    return result


# 11. CHẠY TOÀN BỘ PIPELINE

def run_pipeline(output_dir=MODULE_DIR):
    """Chạy toàn bộ quy trình tiền xử lý cho train, valid và test."""

    output_dir = Path(output_dir)

    # Đọc dữ liệu từ ba tập
    datasets = {}

    for name in ["train", "valid", "test"]:
        datasets[name] = load_data(name)

    # Bước 1: phát hiện dòng bất thường
    # Ngưỡng phát hiện chỉ được học từ TRAIN
    thresholds = learn_anomaly_thresholds(
        datasets["train"]
    )

    anomalies = {}

    for name, dataframe in datasets.items():

        index_column_name = f"{name}_row_index"

        anomalies[name] = detect_anomalies(
            dataframe,
            thresholds,
            index_column_name
        )

    # Lưu bảng bất thường của VALID và TEST
    for name in ["valid", "test"]:

        anomaly_table = anomalies[name]

        anomaly_table.to_csv(
            output_dir / f"{name}_anomalies.csv",
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n"
        )

    # Bước 2: chỉ loại bỏ các dòng lỗi khỏi TRAIN
    datasets["train"] = remove_error_rows_from_train(
        datasets["train"],
        anomalies["train"]
    )

    # Bước 3-7: tạo đặc trưng và học tham số từ TRAIN
    processed_train = create_features_from_raw_data(
        datasets["train"]
    )

    parameters = learn_preprocessing_parameters(
        processed_train
    )

    # Bước 8-10: áp dụng tham số đã học cho cả ba tập
    result = {}

    for name, dataframe in datasets.items():

        processed_data = transform_dataset(
            dataframe,
            parameters
        )

        result[name] = processed_data

        save_csv(
            processed_data,
            output_dir / "preprocessed_dataset" / f"{name}.csv"
        )

    return result, anomalies, parameters


# 12. CHẠY CHƯƠNG TRÌNH

if __name__ == "__main__":

    result, anomalies, _ = run_pipeline()

    for name, dataframe in result.items():

        row_count = dataframe.shape[0]
        column_count = dataframe.shape[1]

        missing_count = int(
            dataframe.isna().sum().sum()
        )

        anomaly_count = len(anomalies[name])

        print(
            f"{name}: {row_count} dòng x {column_count} cột "
            f"| ô trống = {missing_count} "
            f"| dòng bất thường = {anomaly_count}"
        )