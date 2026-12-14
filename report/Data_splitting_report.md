# BÁO CÁO CHIA TẬP DỮ LIỆU TRAIN / VALID / TEST 

Tài liệu tóm tắt nhanh cách chia tập dữ liệu dự đoán giá laptop (`price_vnd`) từ `laptops_normalized.csv` 

---

## 1. Tổng Quan Nhanh (TL;DR)

- **Dữ liệu đầu vào:** `laptops_normalized.csv` (`16,971` dòng × `16` cột, đã được làm sạch sẵn từ trước).
- **Nguyên tắc xử lý:** **Không xóa dòng nào, không tự ý điền khuyết (`NaN` giữ nguyên 100%)** để tránh tạo tương quan nhân tạo. Bảo toàn đủ `11,877 + 2,547 + 2,547 == 16,971` dòng.
- **Tỷ lệ & Phương pháp chia:** **70% Train / 15% Valid / 15% Test** bằng `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` chạy **1 lần duy nhất** để chống trùng cấu hình và cân bằng phân phối giá + tình trạng máy (`new`/`used`).
- **Hai thư mục đầu ra (khớp nhau 1-1 từng dòng qua `outputs/split_manifest.csv`):**
  1. `outputs/original_columns/` (`train.csv`, `valid.csv`, `test.csv`): Giữ nguyên **16 cột gốc**.
  2. `outputs/with_flags/` (`train.csv`, `valid.csv`, `test.csv`): Giữ nguyên **16 cột gốc + thêm 11 cột cờ `0/1`** = **27 cột**.
- **Trạng thái kiểm định:** **14/14 Data Contract Assertions PASS** (`outputs/split_audit_report.json`) và **khớp nhị phân 100% từng byte (`SHA-256`)** qua 2 lần chạy độc lập.

---

## 2. Cơ Chế Chia Tập & Lưu Ý Quan Trọng Khi Huấn Luyện

### 2.1 Tại sao dùng `StratifiedGroupKFold(n_splits=20)`?
1. **Chống rò rỉ cấu hình trùng (`Group`):** Trên `16,971` dòng có nhiều tin đăng trùng cấu hình phần cứng (gộp lại chỉ có `10,468` cấu hình độc lập, nhóm lớn nhất `28` dòng). Ta băm SHA-1 `spec_group_id` từ **10 cột phần cứng** (`brand`, `cpu_model_normalized`, `ram_gb`, `ssd_gb`, `hdd_gb`, `gpu_model_normalized`, `gpu_vram_gb`, `screen_size_in`, `screen_width_px`, `screen_height_px`) để khóa toàn bộ dòng cùng cấu hình vào đúng 1 tập (**0 overlap** giữa 3 tập).
2. **Giữ chuẩn phân phối giá & phân khúc (`Stratified`):** Phân tầng theo 20 tầng (`condition_type` × 10 decile của `log1p(price_vnd)`) để tỷ lệ máy `new`/`used` và phân phối giá ở 3 tập khớp nhau tối đa.

### 2.2 Lưu ý: KHÔNG phải train theo 20 fold
`StratifiedGroupKFold(n_splits=20)` chỉ đóng vai trò **cắt dữ liệu 1 lần duy nhất** thành 20 phần 5% đều nhau rồi gộp cố định thành 3 file Hold-out:
- **Folds `6..19` (14 phần = `69.98%`)** → `train.csv` (`11,877` dòng)
- **Folds `3..5` (3 phần = `15.01%`)** → `valid.csv` (`2,547` dòng)
- **Folds `0..2` (3 phần = `15.01%`)** → `test.csv` (`2,547` dòng)

Khi huấn luyện mô hình, kỹ sư **chỉ train đúng 1 lần bình thường** trên `train.csv`, chỉnh tham số / early stopping trên `valid.csv` và chấm điểm cuối trên `test.csv`.

```mermaid
flowchart LR
    IN["laptops_normalized.csv<br/>(16,971 × 16)"] --> SGKF["StratifiedGroupKFold(n_splits=20, seed=42)<br/>Chạy 1 lần -> outputs/split_manifest.csv"]
    SGKF --> F1["outputs/original_columns/<br/>train | valid | test (16 cột gốc)"]
    SGKF --> F2["outputs/with_flags/<br/>train | valid | test (16 cột gốc + 11 cờ = 27 cột)"]
```

---

## 3. So Sánh Hai Thư Mục Đầu Ra

| Thư mục | Tệp đầu ra | Số cột | Khi nào nên dùng? |
| :--- | :--- | :---: | :--- |
| **`outputs/original_columns/`** | `train.csv`, `valid.csv`, `test.csv` | `16` | Dùng khi muốn tự xây feature pipeline từ đầu hoặc chạy baseline thuần trên dữ liệu gốc (giữ nguyên `NaN`). |
| **`outputs/with_flags/`** | `train.csv`, `valid.csv`, `test.csv` | `27` | Dùng trực tiếp cho huấn luyện: giữ nguyên 16 cột gốc (kể cả `NaN`, không điền bù) + bổ sung **11 cột cờ `int8` (`0/1`, `0` NaN)**. |

### Chi tiết 11 cột cờ trong `outputs/with_flags/`
- **8 cờ chỉ báo khuyết (`1` nếu cột tương ứng là `NaN`, ngược lại `0`):**
  - `cpu_is_missing` (`502`), `ram_is_missing` (`310`), `storage_is_missing` (`1,013`), `gpu_is_missing` (`4,220`), `gpu_vram_is_missing` (`6,617`), `screen_size_is_missing` (`1,411`), `screen_res_is_missing` (`2,952`), `cosmetic_is_missing` (`4,766` — chỉ đánh dấu ở máy `used`, máy `new` luôn bằng `0`).
- **3 cờ tình trạng máy cũ (trích bằng regex từ `cosmetic_condition`, máy `new` luôn bằng `0`):**
  - `has_repair_note` (`1,220`): có ghi chú bảo hành / sửa chữa / thay linh kiện / thay main.
  - `has_battery_note` (`1,213`): có ghi chú chai pin / hiệu suất pin giảm.
  - `has_severe_defect_note` (`4`): có lỗi ngoại hình/phần cứng nặng (hở màn hình, mẻ cạnh, nổ sơn, bở nát, cấn móp nhiều).

---

## 4. Thông Số Kiểm Chứng Thực Tế Của `train`, `valid`, `test`

*(Số liệu trích trực tiếp từ `outputs/split_diagnostics.json` và `outputs/split_audit_report.json`)*

| Chỉ số | `train.csv` | `valid.csv` | `test.csv` | Ngưỡng kiểm định |
| :--- | :---: | :---: | :---: | :--- |
| **Số dòng / Tỷ lệ** | **`11,877`** (`69.98%`) | **`2,547`** (`15.01%`) | **`2,547`** (`15.01%`) | `70 / 15 / 15` (±1.5%) — **PASS** |
| **Số nhóm `spec_group_id`** | `7,325` | `1,569` | `1,574` | Tổng = `10,468` |
| **Overlap `spec_group_id`** | `0` với Valid & Test | `0` với Train & Test | `0` với Train & Valid | Bắt buộc `== 0` — **PASS** |
| **Tỷ lệ máy mới (`new`)** | `61.31%` | `61.25%` | `61.29%` | Lệch max `0.063% < 1.5%` — **PASS** |
| **Median `price_vnd`** | `22.59M` | `22.99M` | `22.70M` | Lệch vs Train `≤ 1.77% < 5%` — **PASS** |
| **KS-test `log1p(price)` vs Train** | — | `0.0104` (`p = 0.9763`) | `0.0085` (`p = 0.9977`) | `KS < 0.030`, `p > 0.05` — **PASS** |

- **Bảo toàn `NaN` trên 16 cột gốc:** Tổng số ô `NaN` của từng cột cộng lại trên 3 tập khớp **100%** với `laptops_normalized.csv` (không có bất kỳ phép điền khuyết ngầm nào).
- **Đồng bộ 2 thư mục:** 16 cột đầu của `outputs/with_flags/{train,valid,test}.csv` khớp từng ô và từng vị trí `NaN` với `outputs/original_columns/{train,valid,test}.csv`.

---

