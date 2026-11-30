# TECHNICAL REPORT: ANTI-LEAKAGE DATA PREPARATION & TRAIN/VAL/TEST SPLIT

| Thuộc tính | Giá trị kiểm chứng |
| :--- | :--- |
| **Bài toán** | Tabular Regression — Dự đoán giá niêm yết laptop (`price_vnd`) |
| **Dữ liệu đầu vào** | `laptops_normalized.csv` (`16,971` rows × `15` cols, UTF-8) |
| **Đầu ra chính thức** | `outputs/train.csv` (`11,597`), `outputs/val.csv` (`2,486`), `outputs/test.csv` (`2,487`) — `35` cols, `0` NaN |
| **Truy vết & Kiểm toán** | `outputs/dropped_rows.csv` (`401`), `outputs/dropped_anomalies.csv` (`32`), `outputs/preprocessor_state.json`, `outputs/audit_report.json` |
| **Kiến trúc thực thi** | `run_pipeline.py` (orchestrates `src/config.py` → `io_check` → `pre_split_normalize` → `pre_split_filter` → `splitter` → `post_split_transform` → `validate_contract`) |
| **Runtime & Determinism** | `6.58s` end-to-end (`Python 3.13.14`, `pandas 3.1.1`, `scikit-learn 1.9.1`) · `RANDOM_STATE = 42` · SHA-256 Reproducibility **100% PASS** |

---

## 1. BÁO CÁO TỔNG QUÁT

1. **Zero Leakage by Construction:** Pipeline tách cứng thành **Pre-Split** (tất định từng dòng, 0 thống kê toàn cục) và **Post-Split** (mọi bảng điền khuyết, joint mode phân giải và từ vựng gom nhãn hiếm chỉ `fit` trên `raw_train` rồi `transform` sang `val`/`test`).
2. **Bảo toàn 100% bản ghi (`Row Conservation`):** `11,597 + 2,486 + 2,487 + 401 == 16,971` với tập `orig_row_index` phủ khớp `0..16970`.
3. **Zero Group Overlap + Phân phối đồng nhất:** Giao tập `spec_group_id` (9 cột phần cứng) và giao tập 11 cột chuẩn hóa giữa 3 tập đều bằng **`0`**. Kiểm định KS 2 mẫu trên `log1p(price_vnd)` đạt **`KS = 0.0111 (p = 0.9612)`** (`Train–Val`) và **`KS = 0.0109 (p = 0.9668)`** (`Train–Test`).
4. **Huấn luyện Hold-out 1 lần:** Dù bước chia tập dùng `StratifiedGroupKFold(n_splits=20)`, kỹ sư modeling **KHÔNG cần train 20 fold** — chỉ cần `model.fit()` đúng **1 lần** trên `outputs/train.csv` (xem Mục 4).
5. **Kiểm chứng tự động:** **16/16 Data Contract Assertions PASS**, **Anti-Leakage Canary Test PASS**, **Idempotency SHA-256 PASS**.

---

## 2. Các Điểm Nghẽn Dữ Liệu Đầu Vào & Cách Xử Lý Kỹ Thuật

Khảo sát thực nghiệm trực tiếp trên `laptops_normalized.csv` phát hiện **7 điểm nghẽn (bottlenecks / failure modes)** nghiêm trọng. Dưới đây là chi tiết hiện trạng, rủi ro ML, giải pháp kỹ thuật đã triển khai và bằng chứng sau xử lý cho từng điểm nghẽn:

| # | Điểm nghẽn đầu vào (`Input Bottleneck`) | Hiện trạng thực đo trên dữ liệu gốc | Rủi ro nếu xử lý sơ sài | Giải pháp kỹ thuật đã áp dụng | Bằng chứng kiểm chứng |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **B1** | **Trùng lặp cấu hình & Phân mảnh đơn vị ổ cứng (1000 vs 1024 GB)** | `352` dòng trùng hoàn toàn (`369` sau chuẩn hóa chuỗi/màn hình); `5,558` dòng trùng trên 11 cột chuẩn hóa (`2,395` nhóm, lớn nhất `28` dòng/nhóm); ổ 1TB–8TB lưu lẫn `1000/2000...` (`621` dòng SSD 1000GB) với `1024/2048...` (`1,948` dòng SSD 1024GB). | Random split làm ~33% tập Test trùng cấu hình với Train gây ảo metric. Không quy chuẩn `1000→1024` làm cùng 1 laptop 1TB bị tách 2 group và rò rỉ ngầm giữa Train/Test. | **Pre-Split (`TASK-02/03`):** Map cứng `STORAGE_TB_MAP` (`1000→1024` .. `8000→8192`); dedup 15 cột (`EXACT_DUPLICATE`: `369` dòng); băm SHA-1 `spec_group_id` trên 9 cột phần cứng (`10,088` nhóm) rồi chia group-aware. | `spec_group_overlap = 0`, `norm_11col_overlap = 0`; `0` giá trị `{1000, 2000, 3000, 4000, 6000, 8000}` còn sót (`ASSERT_05`, `ASSERT_13`). |
| **B2** | **Nhiễu nhãn giá (giá cọc / thiếu số 0) xen lẫn đuôi workstation hợp lệ** | `price_vnd` lệch phải mạnh (`1M – 269.99M`, `p99 = 130M`). Có `16` máy `new < 3M` (VD: Acer Ultra 9 RTX 5070 Ti giá `1.389M`, Lenovo Ultra 5 32GB giá `1.0M`), `3` máy RTX 3060/4060/5070 giá `4M–4.49M`, `1` MacBook M1 cũ `4.9M`, `12` dòng rỗng cả 5 thông số chính. | Tự nhân 10 giá sẽ tạo nhãn giả (`1.389M × 10 = 13.89M` vẫn sai hoàn toàn cho RTX 5070 Ti). Cắt IQR/percentile sẽ xóa sạch phân khúc workstation hợp lệ `150M–269.99M` (`76` dòng). | **Pre-Split (`TASK-03`):** 7 luật miền nghiệp vụ ưu tiên cố định → **Drop + Log** toàn bộ `32` dòng lỗi ra `dropped_anomalies.csv` & `dropped_rows.csv`. **Tuyệt đối không sửa target, không cắt IQR.** | `32` dị thường được ghi log đủ `orig_row_index`; bảo toàn `76` mẫu `≥ 150M VNĐ` và các mẫu Celeron mới hợp lệ `3.39M` (`ASSERT_02`, `ASSERT_10`). |
| **B3** | **Lỗi chuẩn hóa ngược từ pipeline upstream (`Fake Apple M*`)** | Regex từ bước thu thập trước đó đã biến `Intel Core m3 Dual-core`, `Intel Core m5`, `Intel Celeron M1000` và token `M1`/`M3` trên máy Acer/ASUS/Huawei/Microsoft & MacBook `12.0"` (`2304×1440`) thành `Apple M1/M3/M5/M1000` (`16` dòng). | Nhiễm phân khúc Apple Silicon cao cấp bởi máy Intel Core m3/Celeron giá `1M–6.3M`, làm sai phân tách cây quyết định và target/frequency encoding. | **Pre-Split (`TASK-02`):** Đối chiếu chéo `cpu_model` thô + `brand` + `screen_size_in` khôi phục đúng `Intel Core m3/m5`, `Intel Celeron 1000M`; gán `NaN` với token `M1` phi lý trên hãng khác Apple hoặc máy 12". | `0` dòng ngoài Apple và `0` dòng MacBook `12.0"` còn mang `cpu_brand == "apple"` (`ASSERT_12`). |
| **B4** | **Rơi rụng tín hiệu phần cứng & ngoại hình trong cột chuẩn hóa** | `gpu_model` thô chứa VRAM rời ở `3,428` dòng nhưng `gpu_model_normalized` chỉ còn `369` dòng (làm mất phân biệt `RTX 3050 4GB` vs `6GB`, `RTX 5070 8GB` vs `12GB`). `cosmetic_condition` chứa mô tả sửa main/thay linh kiện/chai pin/hở màn hình. | Drop thẳng cột thô gây mất đặc trưng định giá quan trọng (VRAM GPU rời và lịch sử sửa chữa máy cũ). | **Pre-Split (`TASK-02`):** Trích xuất tất định `gpu_vram_gb`, `gpu_type`, `gpu_brand`, `cpu_brand`, `cpu_tier` và 3 cờ `int8` (`has_repair_note`, `has_battery_note`, `has_severe_defect_note`) trước khi loại cột text thô. | Cứu được **`3,411` dòng `gpu_vram_gb > 0`**; trích xuất `1,220` cờ sửa chữa, `1,213` cờ pin, `4` cờ lỗi nặng (`ASSERT_14`). |
| **B5** | **Khuyết dữ liệu bất đối xứng có thông tin (`new` vs `used`)** | Tỷ lệ `NaN` ở `used` cao gấp `5–6x` so với `new`: `gpu` (`50.14%` vs `8.91%`), độ phân giải (`34.18%` vs `6.80%`), `screen_size_in` (`16.75%` vs `2.99%`), `cosmetic_condition_group` (`72.56%` vs `0%`). | Điền median toàn cục làm méo cấu hình máy cũ sang máy mới và xóa mất tín hiệu thiếu thông tin. Điền median riêng lẻ `width` & `height` tạo độ phân giải phi thực tế. | **Post-Split Fit-on-Train (`TASK-05`):** Tạo **8 cờ `*_is_missing`** trước khi điền; giữ nhãn ngữ cảnh `"unknown_used"`, `"__MISSING_NEW__"`, `"__MISSING_USED__"`; điền phân cấp theo nhóm ngữ cảnh + **Joint Mode cặp `(width, height)`** chỉ học trên Train. | `0` NaN đầu ra (`ASSERT_04`), `aspect_ratio ∈ [1.07, 2.37]`, `screen_ppi ∈ [94.14, 413.69]` (`ASSERT_06`), **Canary Test PASS**. |
| **B6** | **Lỗi đảo ngược chiều độ phân giải màn hình** | `63` dòng có `screen_width_px < screen_height_px` (VD: `1080×1920`, `1200×1920`). | Tạo `aspect_ratio < 1.0` và làm sai khóa nhóm `spec_group_id`. | **Pre-Split (`TASK-02`):** Hoán đổi tất định `(width, height)` khi `width < height` trước bước dedup và băm nhóm. | `0` dòng `screen_width_px < screen_height_px` trên toàn bộ `16,570` dòng sạch (`ASSERT_06`). |
| **B7** | **High Cardinality & Singletons trên `CPU`/`GPU`/`Brand`** | `cpu_model_normalized`: `1,271` unique (`569` singleton); `gpu_model_normalized`: `727` unique (`377` singleton); `brand`: `26` unique (nhiều nhãn `1–7` dòng như `intel`, `HONOR`, `VAIO`). | Bùng nổ chiều One-Hot, overfit nặng với target encoding, và lỗi xử lý `unseen categories` ở Val/Test. | **Post-Split Fit-on-Train (`TASK-05`):** Chuẩn hóa `intel → Intel` (Pre-Split); `Semantic Rare-Category Bucketing` chỉ học trên Train (`brand ≥ 10 → 15 hãng + OTHER_BRAND`; `cpu ≥ 5 → 332 mã + RARE_CPU_{brand}_{tier}`; `gpu ≥ 5 → 119 mã + RARE_GPU_{type}_{brand}`). | Mọi nhãn không hiếm ở Val/Test đều có tần suất Train đạt ngưỡng (`ASSERT_15`, `ASSERT_16`). |

---

## 3. Chi Tiết Dữ Liệu Bị Loại (`outputs/dropped_rows.csv` & `outputs/dropped_anomalies.csv`)

1. **`outputs/dropped_rows.csv` (`401` dòng)**  
   Là tệp tổng hợp **TẤT CẢ** các dòng bị loại, bao gồm:
   - **`369` dòng trùng lặp hoàn toàn (`EXACT_DUPLICATE`):** Các bản ghi giống hệt nhau trên cả `15` cột gốc sau khi chuẩn hóa khoảng trắng và đảo chiều màn hình (`keep="first"`).
   - **`32` dòng dị thường miền nghiệp vụ:** Các dòng lỗi giá/cấu hình.

2. **`outputs/dropped_anomalies.csv` (`32` dòng)**  
   Là tệp con của `dropped_rows.csv`, chỉ lọc riêng `32` dòng dị thường phi trùng lặp (`drop_reason_code != "EXACT_DUPLICATE"`) để kỹ sư hoặc chuyên gia nghiệp vụ dễ rà soát nhanh các ca lỗi dữ liệu thực sự mà không bị lẫn với `369` dòng trùng lặp:
   - **`ANOM_NEW_BELOW_HARD_FLOOR` (`16` dòng):** Máy mới (`new`) nhưng giá dưới `3,000,000` VNĐ (thường là tin đăng giá cọc hoặc thiếu số 0, ví dụ RTX 5070 Ti giá `1.389M`).
   - **`ANOM_EMPTY_HARDWARE_SPECS` (`12` dòng):** Thiếu đồng thời cả 5 thông số phần cứng chính (CPU, RAM, SSD, GPU, Screen Size).
   - **`ANOM_HIGH_GPU_LOW_PRICE` (`3` dòng):** Máy có GPU rời RTX (4060/3060/5070) nhưng giá chỉ `4.0M – 4.49M` VNĐ.
   - **`ANOM_MODERN_CPU_LOW_PRICE` (`1` dòng):** MacBook M1 cũ giá `4.9M` VNĐ.

### Bảng tóm tắt chi tiết 401 dòng bị loại (`outputs/dropped_rows.csv`)
| `drop_reason_code` | Số dòng | Tỷ lệ gốc | Đặc tả ngắn gọn |
| :--- | :---: | :---: | :--- |
| `EXACT_DUPLICATE` | `369` | `2.17%` | Trùng hoàn toàn cả 15 cột sau vệ sinh khoảng trắng & đảo màn hình (`keep='first'`). |
| `ANOM_NEW_BELOW_HARD_FLOOR` | `16` | `0.09%` | `condition_type == "new"` & `price_vnd < 3,000,000` (VD: dòng `7254` RTX 5070 Ti `1.389M`, dòng `8657` Ultra 5 32GB `1.0M`). |
| `ANOM_EMPTY_HARDWARE_SPECS` | `12` | `0.07%` | Rỗng đồng thời 5 cột phần cứng chính (`CPU`, `RAM`, `SSD`, `GPU`, `Screen Size`). |
| `ANOM_HIGH_GPU_LOW_PRICE` | `3` | `0.02%` | RTX 4060/3060 mới giá `4.49M` (dòng `8910`, `9993`); RTX 5070 cũ giá `4.0M` (dòng `12935`). |
| `ANOM_MODERN_CPU_LOW_PRICE` | `1` | `0.01%` | Apple M1 cũ giá `4.9M` (dòng `16017`). |

---

## 4. Thiết Kế Chia Tập: Tại Sao Dùng `StratifiedGroupKFold(20)` KHÔNG PHẢI Là Train Theo Từng Fold

> **Lưu ý kiến trúc quan trọng cho kỹ sư Modeling:**
> `StratifiedGroupKFold(n_splits=20)` trong `src/splitter.py` **CHỈ là thuật toán phân hoạch dữ liệu chạy 1 lần duy nhất (`~5.02s`)** để tạo ra 3 tệp Hold-out cố định (`train.csv`, `val.csv`, `test.csv`). Khi huấn luyện mô hình, **KHÔNG thực hiện 20-Fold Cross-Validation — chỉ cần train ĐÚNG 1 LẦN** trên `train.csv`.

### 4.1 Cơ chế phân hoạch một lần (`Single-Pass Hold-Out Partitioning`)
Trong `scikit-learn`, `train_test_split` không hỗ trợ đồng thời cả ràng buộc `groups` (chống trùng cấu hình) lẫn `stratify` (bảo toàn phân phối giá + `condition_type`). Do đó ta dùng `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` như một bộ chia 20 khối 5% đều nhau về cả số lượng lẫn phân phối:

```mermaid
flowchart LR
    CLEAN["16,570 dòng sạch<br/>10,088 spec_group_id<br/>20 tầng (condition × 10 price deciles)"] --> SGKF["StratifiedGroupKFold(n_splits=20)<br/>Chạy 1 lần duy nhất (5.02s)<br/>ràng buộc: 0 overlap spec_group_id"]

    SGKF --> FTR["Gộp 14 folds (6..19)<br/>= 69.99% (11,597 dòng)"] --> OUT1["outputs/train.csv"]
    SGKF --> FVA["Gộp 3 folds (3..5)<br/>= 15.00% (2,486 dòng)"] --> OUT2["outputs/val.csv"]
    SGKF --> FTE["Gộp 3 folds (0..2)<br/>= 15.01% (2,487 dòng)"] --> OUT3["outputs/test.csv"]

    OUT1 --> TRAIN["Train ĐÚNG 1 LẦN:<br/>model.fit(X_train, y_train)"]
    OUT2 --> TUNE["Early Stopping / Tuning:<br/>val.csv"]
    OUT3 --> EVAL["Final Benchmark 1 lần:<br/>test.csv"]
```

- **Tại sao chọn khóa nhóm `spec_group_id` trên 9 cột phần cứng?** Phân hoạch 9 cột thô hơn (coarser) phân hoạch 10 cột (`+ condition_type`) và 11 cột (`+ cosmetic_condition_group`), nên `overlap(9 cols) == 0` **tự động bảo chứng `overlap(11 cols) == 0`**. Nhóm lớn nhất chỉ có `28` dòng (`0.17%`), không gây lệch tỷ lệ chia.
- **Tại sao chọn tỷ lệ `70 / 15 / 15` thay vì `80 / 10 / 10`?** Đuôi workstation `> 120M VNĐ` chỉ chiếm `~1%` và máy `used` chiếm `39.5%`. Mức `15%` cung cấp `~2,487` dòng (`~1,511–1,515` cấu hình độc lập, gần `1,000` máy cũ) cho mỗi tập `Val`/`Test`, giúp metric MAE/RMSE/MAPE ổn định hơn nhiều so với `10%`, trong khi `11,597` dòng `Train` đủ lớn cho GBDT/Tabular ML.
- **Dọn sạch biến tạm:** Cả `strat_key` và `fold_id` đều bị xóa trước khi xuất file (được khóa cứng bởi `ASSERT_03`).

---

## 5. Thông Số Kỹ Thuật Đầy Đủ Của `train.csv`, `val.csv`, `test.csv`

*(Toàn bộ số liệu dưới đây được trích xuất và đối chiếu tự động từ 3 tệp `.csv` hiện hành và `outputs/audit_report.json`).*

### 5.1 Tổng quan tệp & cấu trúc
| Thông số | `outputs/train.csv` | `outputs/val.csv` | `outputs/test.csv` |
| :--- | :---: | :---: | :---: |
| **Dung lượng tệp** | `2,640,944` B (`2.52 MB`) | `566,674` B (`0.54 MB`) | `566,853` B (`0.54 MB`) |
| **Số dòng / Tỷ lệ (%)** | **`11,597`** (`69.99%`) | **`2,486`** (`15.00%`) | **`2,487`** (`15.01%`) |
| **Số cột / Số `NaN` & `Inf`** | `35` / **`0`** | `35` / **`0`** | `35` / **`0`** |
| **Số `spec_group_id` độc lập** | `7,062` | `1,515` | `1,511` |
| **Overlap `spec_group_id` & 11-col** | `0` với Val & Test | `0` với Train & Test | `0` với Train & Val |
| **Cardinality: `brand / cpu / gpu`** | `16` / `364` / `130` | `16` / `304` / `104` | `14` / `301` / `101` |

### 5.2 Phân phối biến mục tiêu `price_vnd` (Triệu VNĐ — `M`) & Kiểm định KS 2 mẫu

| Phân khúc | Tập | `n` | Min | p10 | Q1 | **Median** | Mean | Std | Q3 | p90 | p99 | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL** | `train.csv` | `11,597` | `1.00` | `6.80` | `13.00` | **`22.49`** | `27.77` | `24.16` | `33.99` | `53.99` | `129.79` | `269.99` |
| **ALL** | `val.csv` | `2,486` | `1.00` | `6.62` | `13.29` | **`22.42`** | `27.82` | `24.68` | `33.99` | `52.89` | `130.40` | `249.99` |
| **ALL** | `test.csv` | `2,487` | `1.00` | `6.60` | `12.99` | **`22.48`** | `27.74` | `23.78` | `34.04` | `53.99` | `120.23` | `222.99` |
| **`new`** | `train.csv` | `7,012` | `3.39` | `16.99` | `21.99` | **`29.49`** | `37.34` | `26.06` | `42.99` | `65.49` | `139.99` | `269.99` |
| **`new`** | `val.csv` | `1,502` | `7.29` | `16.99` | `21.99` | **`29.49`** | `37.48` | `26.87` | `42.99` | `64.99` | `149.26` | `249.99` |
| **`new`** | `test.csv` | `1,502` | `3.39` | `16.91` | `21.99` | **`29.51`** | `37.01` | `25.25` | `43.22` | `64.98` | `139.95` | `222.99` |
| **`used`** | `train.csv` | `4,585` | `1.00` | `3.70` | `6.80` | **`11.30`** | `13.13` | `9.16` | `17.49` | `24.50` | `43.49` | `101.09` |
| **`used`** | `val.csv` | `984` | `1.00` | `3.63` | `6.59` | **`11.44`** | `13.06` | `8.77` | `17.59` | `24.31` | `44.14` | `60.00` |
| **`used`** | `test.csv` | `985` | `1.00` | `3.70` | `6.60` | **`11.30`** | `13.61` | `11.21` | `17.52` | `24.13` | `58.07` | `149.00` |

**Kiểm định Kolmogorov–Smirnov 2 mẫu trên `log_price_vnd` (ngưỡng đạt: `KS < 0.030`, `p > 0.05`):**
| Phân khúc | `Train` vs `Val` | `Train` vs `Test` | `Val` vs `Test` | Trạng thái |
| :--- | :---: | :---: | :---: | :---: |
| **Toàn cục (`ALL`)** | `KS = 0.0111` (`p = 0.9612`) | `KS = 0.0109` (`p = 0.9668`) | `KS = 0.0131` (`p = 0.9799`) | **PASS** |
| **Riêng `new`** | `KS = 0.0179` (`p = 0.8158`) | `KS = 0.0116` (`p = 0.9957`) | `KS = 0.0153` (`p = 0.9946`) | **PASS** |
| **Riêng `used`** | `KS = 0.0153` (`p = 0.9894`) | `KS = 0.0184` (`p = 0.9407`) | `KS = 0.0193` (`p = 0.9906`) | **PASS** |

- Độ lệch tương đối của `median(price_vnd)` toàn cục so với `Train`: **`0.31%`** (`Val`) và **`0.04%`** (`Test`).

### 5.3 Phân phối đặc trưng phân loại chính
| Biến phân loại | `train.csv` (`11,597`) | `val.csv` (`2,486`) | `test.csv` (`2,487`) |
| :--- | :---: | :---: | :---: |
| `condition_type`: `new` / `used` | `60.46%` (`7,012`) / `39.54%` (`4,585`) | `60.42%` (`1,502`) / `39.58%` (`984`) | `60.39%` (`1,502`) / `39.61%` (`985`) |
| `cosmetic`: `new` / `unknown_used` / `scratched` / `like_new` / `dented` | `7,012 / 3,309 / 744 / 269 / 263` | `1,502 / 725 / 148 / 57 / 54` | `1,502 / 723 / 151 / 49 / 62` |
| `gpu_type`: `integrated` / `discrete` / `missing` / `apple_integrated` | `4,904 / 3,341 / 2,546 / 806` | `1,016 / 746 / 566 / 158` | `1,002 / 816 / 520 / 149` |
| `cpu_brand`: `intel` / `amd` / `apple` / `other+miss+qcom+nv` | `8,033 / 1,893 / 779 / 892` | `1,697 / 440 / 157 / 192` | `1,685 / 484 / 143 / 175` |

- **15 `valid_brands` học từ Train (`freq ≥ 10`):** `ASUS`, `Acer`, `Apple`, `Dell`, `Fujitsu`, `Gigabyte`, `HP`, `Huawei`, `LG`, `Lenovo`, `MSI`, `Microsoft`, `Samsung`, `Thunderobot`, `Toshiba` (các hãng còn lại → `OTHER_BRAND`).

### 5.4 Thống kê mô tả 10 đặc trưng số học (`min / median / mean / max`)
| Đặc trưng số (`float64`) | `train.csv` | `val.csv` | `test.csv` |
| :--- | :---: | :---: | :---: |
| `ram_gb` | `2.00 / 16.00 / 16.63 / 192.00` | `2.00 / 16.00 / 16.92 / 192.00` | `4.00 / 16.00 / 16.62 / 192.00` |
| `ssd_gb` | `0.00 / 512.00 / 581.54 / 8192.00` | `0.00 / 512.00 / 591.29 / 8192.00` | `0.00 / 512.00 / 577.09 / 6144.00` |
| `hdd_gb` | `0.00 / 0.00 / 6.57 / 2816.00` | `0.00 / 0.00 / 9.74 / 2048.00` | `0.00 / 0.00 / 7.39 / 1024.00` |
| `total_storage_gb` | `32.00 / 512.00 / 588.11 / 8192.00` | `60.00 / 512.00 / 601.03 / 8192.00` | `32.00 / 512.00 / 584.48 / 6144.00` |
| `gpu_vram_gb` | `0.00 / 0.00 / 1.87 / 32.00` | `0.00 / 0.00 / 1.96 / 24.00` | `0.00 / 0.00 / 2.13 / 24.00` |
| `screen_size_in` | `10.00 / 15.30 / 14.83 / 20.00` | `11.00 / 15.30 / 14.85 / 18.00` | `11.60 / 15.60 / 14.90 / 18.00` |
| `screen_width_px` | `1280 / 1920 / 2096.35 / 5120` | `1366 / 1920 / 2116.11 / 4480` | `1366 / 1920 / 2103.83 / 4480` |
| `screen_height_px` | `720 / 1080 / 1249.44 / 2880` | `768 / 1200 / 1261.57 / 2520` | `768 / 1080 / 1252.32 / 2520` |
| `screen_ppi` | `94.14 / 157.35 / 165.38 / 413.69` | `100.45 / 157.35 / 166.55 / 361.98` | `100.45 / 157.35 / 165.24 / 361.98` |
| `aspect_ratio` | `1.07 / 1.78 / 1.69 / 2.37` | `1.27 / 1.78 / 1.69 / 1.83` | `1.50 / 1.78 / 1.69 / 1.83` |

### 5.5 Tỷ lệ 12 cờ nhị phân & chỉ báo khuyết (`int8`, `{0, 1}`)
| Cột cờ nhị phân | `train.csv` | `val.csv` | `test.csv` |
| :--- | :---: | :---: | :---: |
| `has_hdd` | `0.75%` (`87`) | `1.09%` (`27`) | `0.80%` (`20`) |
| `has_repair_note` | `7.50%` (`870`) | `6.76%` (`168`) | `7.32%` (`182`) |
| `has_battery_note` | `7.47%` (`866`) | `6.68%` (`166`) | `7.28%` (`181`) |
| `has_severe_defect_note` | `0.01%` (`1`) | `0.08%` (`2`) | `0.04%` (`1`) |
| `cpu_is_missing` | `2.96%` (`343`) | `2.17%` (`54`) | `3.30%` (`82`) |
| `ram_is_missing` | `1.85%` (`214`) | `1.77%` (`44`) | `1.57%` (`39`) |
| `storage_is_missing` | `6.23%` (`722`) | `5.15%` (`128`) | `6.03%` (`150`) |
| `gpu_is_missing` | `21.95%` (`2,546`) | `22.77%` (`566`) | `20.91%` (`520`) |
| `gpu_vram_is_missing` | `31.63%` (`3,668`) | `33.63%` (`836`) | `32.17%` (`800`) |
| `screen_size_is_missing` | `8.35%` (`968`) | `8.85%` (`220`) | `8.16%` (`203`) |
| `screen_res_is_missing` | `17.62%` (`2,043`) | `16.29%` (`405`) | `16.61%` (`413`) |
| `cosmetic_is_missing` | `28.53%` (`3,309`) | `29.16%` (`725`) | `29.07%` (`723`) |

---

## 6. Cổng Kiểm Chứng Tự Động & Hướng Dẫn Tích Hợp Downstream   
- **16/16 Data Contract Assertions (`src/validate_contract.py`):** **PASS** (bảo toàn dòng `16,971`, khớp sổ cái dị thường `32`, đúng `35` cột không chứa cột cấm, `0` NaN/Inf, `0` overlap `spec_group_id`, `0` đảo màn hình, tỷ lệ chia `70/15/15`, lệch `condition_type < 2%`, `KS < 0.03`, bảo toàn workstation `≥ 150M`, nhất quán `cosmetic`, triệt tiêu lỗi `Apple M*`, nhất quán lưu trữ/VRAM, bất biến từ vựng Train-only và phạm vi `fit` trên `11,597` dòng Train).
- ** LƯU Ý KHI TRAIN: KHÔNG ĐƯA CÁC ĐẶC TRƯNG orig_row_index, spec_group_id, price_vnd, log_price_vnd VÀO



