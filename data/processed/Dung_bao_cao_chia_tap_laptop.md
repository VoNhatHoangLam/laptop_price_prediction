# Báo cáo Quá trình Làm sạch, Chia tập Train / Validation / Test và Chống Data Leakage & Group Leakage — Bài toán Hồi quy Dự đoán Giá Laptop

- **Bộ dữ liệu nguồn:** [`laptops_normalized.csv`] (`16.971` dòng × `15` cột, `2.636.187` bytes)
- **Notebook thực hiện:** [`check_laptops_normalized.ipynb`]
- **Mục tiêu bài toán:** Hồi quy dự đoán giá laptop (`price_vnd`, đơn vị VNĐ; biến mục tiêu huấn luyện khuyến nghị `y_log = np.log1p(price_vnd)`)
- **Phương pháp chia tập áp dụng:** **`StratifiedGroupKFold` (`n_splits=20`: 14 fold Train / 3 fold Val / 3 fold Test)** phân tầng kép theo `condition_type + Q1..Q4` và gom nhóm chặt theo tổ hợp 11 đặc trưng (`spec_key`) — **chặn 100% cả Duplicate Leakage lẫn Near-duplicate / Group Leakage (`0 / 0 / 0`)**.
- **Dữ liệu đầu ra:**
  - [`laptops_train.csv`] — **11.088 dòng × 12 cột** (`69,98%`, `7.938` cấu hình duy nhất)
  - [`laptops_val.csv`] — **2.375 dòng × 12 cột** (`14,99%`, `1.699` cấu hình duy nhất)
  - [`laptops_test.csv`] — **2.381 dòng × 12 cột** (`15,03%`, `1.706` cấu hình duy nhất)

---

## 1. Tổng quan Dữ liệu Gốc và Các Vấn đề Phát hiện Trước khi Chia

Toàn bộ **16.971 dòng × 15 cột** trong [`laptops_normalized.csv`] được kiểm toán chi tiết:

| STT | Tên cột | Kiểu dữ liệu | Số giá trị thiếu (`NaN`) | Tỷ lệ thiếu (%) | Số giá trị duy nhất | Vai trò / Ghi chú |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `price_vnd` | `int64` | 0 | 0,00% | 2.339 | **Biến mục tiêu (`y`)** — từ `1.000.000` đến `269.990.000` VNĐ |
| 2 | `brand` | `str` | 0 | 0,00% | 26 | Hãng sản xuất (8 hãng hiếm có `< 10` mẫu: `intel`=1, `HONOR`=1, `VAIO`=2, `Xiaomi`=3...) |
| 3 | `cpu_model` | `str` | 491 | 2,89% | 2.389 | **Loại bỏ** (bản thô chưa chuẩn hóa, trùng thông tin với `cpu_model_normalized`) |
| 4 | `cpu_model_normalized` | `str` | 491 | 2,89% | 1.271 | Đặc trưng CPU đã chuẩn hóa (High Cardinality) |
| 5 | `ram_gb` | `float64` | 310 | 1,83% | 18 | Dung lượng RAM (GB) |
| 6 | `ssd_gb` | `float64` | 1.013 | 5,97% | 46 | Dung lượng SSD (GB) |
| 7 | `hdd_gb` | `float64` | 1.013 | 5,97% | 11 | Dung lượng HDD (GB) |
| 8 | `gpu_model` | `str` | 4.220 | 24,87% | 1.539 | **Loại bỏ** (bản thô chưa chuẩn hóa, trùng thông tin với `gpu_model_normalized`) |
| 9 | `gpu_model_normalized` | `str` | 4.220 | 24,87% | 727 | Đặc trưng GPU đã chuẩn hóa (High Cardinality) |
| 10 | `screen_size_in` | `float64` | 1.411 | 8,31% | 37 | Kích thước màn hình (inch) |
| 11 | `screen_width_px` | `float64` | 2.952 | 17,39% | 38 | Độ phân giải ngang (px) |
| 12 | `screen_height_px` | `float64` | 2.952 | 17,39% | 33 | Độ phân giải dọc (px) |
| 13 | `condition_type` | `str` | 0 | 0,00% | 2 | Tình trạng máy: `new` (`10.403` = 61,30%) và `used` (`6.568` = 38,70%) |
| 14 | `cosmetic_condition` | `str` | 15.169 | 89,38% | 24 | **Loại bỏ** (thiếu gần 90% dữ liệu, đã có cột gom nhóm thay thế) |
| 15 | `cosmetic_condition_group` | `str` | 4.766 | 28,08% | 4 | Nhóm ngoại hình (`new`, nhóm máy cũ...) |

### 6 Đặc thù cốt lõi phát hiện từ dữ liệu
1. **Không có cột mốc thời gian** (`date`/`year`) $\rightarrow$ loại bỏ Time-based Split.
2. **Phân phối giá lệch phải mạnh + 2 phân khúc rõ rệt (`new` vs `used`):**
   - Toàn tập gốc: `min = 1,00 tr`, `median = 22,69 tr`, `mean = 27,99 tr`, `max = 269,99 tr`, `skew = 2,884`.
   - `new`: trung bình `37,33 tr` (`skew = 2,856` $\rightarrow$ sau `log10` giảm còn `0,264`).
   - `used`: trung bình `13,20 tr` (`skew = 2,325` $\rightarrow$ sau `log10` còn `-0,558`).
3. **Trùng lặp rõ & trùng lặp ẩn (Exact + Hidden Duplicates):**
   - Trùng trên cả 15 cột gốc: **352 dòng** (`2,07%`).
   - Sau khi bỏ 3 cột không dùng (`cpu_model`, `gpu_model`, `cosmetic_condition`): phát hiện thêm **694 dòng trùng lặp ẩn** (chỉ khác chính tả thô như `"Core i5 - 13420H"` vs `"Intel Core i5-13420H"`, nhưng giống hệt nhau trên toàn bộ 11 đặc trưng chuẩn hóa và cùng `price_vnd`). Tổng cộng **1.046 dòng trùng lặp trên 12 cột mô hình (`6,16%`)**.
4. **Rò rỉ nhóm cấu hình (Near-duplicate / Group Leakage) nếu chia Stratified thường:**
   - Khi kiểm toán cách chia `Stratified Split` thông thường, có tới **843 / 2.376 dòng Val (`35,48%`)** và **824 / 2.379 dòng Test (`34,64%`)** có tổ hợp 11 đặc trưng trùng với một dòng khác giá trong Train; trong đó **hơn 50%** (`447` dòng Val và `425` dòng Test) chỉ chênh giá **$\le 5\%$** (cùng 1 mẫu laptop bán ở nhiều cửa hàng/chương trình khuyến mãi khác nhau).
   - Đây là lý do trực tiếp để nâng cấp lên **`StratifiedGroupKFold` theo `spec_key`** nhằm triệt tiêu tình trạng này.
5. **Ngoại lai hai đuôi trái ngược bản chất:**
   - **Đuôi thấp (`new` giá 1–3 triệu):** 100% là **lỗi dữ liệu / giá đặt cọc / thiếu số `0`** (ví dụ: Acer Core Ultra 9 275HX 64GB RAM giá `1.389.000` VNĐ, Lenovo Core Ultra 5 228V 32GB RAM giá `1.000.000` VNĐ, Microsoft Snapdragon X Elite giá `1.000.000` VNĐ) $\rightarrow$ **bắt buộc loại bỏ**.
   - **Đuôi cao (80–270 triệu):** Gần như 100% là **máy thật cấu hình siêu cấp / flagship / workstation** (Apple M5 Max 128GB giá `269,99 tr`, Acer Core Ultra 9 + RTX 5090 giá `249,99 tr`, ASUS/MSI NVIDIA RTX Spark N1X 128GB giá `183–223 tr`) $\rightarrow$ **giữ lại toàn bộ** và dùng biến đổi `log1p(price_vnd)` khi train hồi quy.
6. **Hãng hiếm có rất ít mẫu (`< 10` mẫu):** 8 hãng hiếm (1–8 mẫu) nên không thể stratify trực tiếp theo `brand`.

---

## 2. Quy trình Tổng thể Chống Data Leakage & Group Leakage

```mermaid
flowchart TD
    A["Dữ liệu gốc: laptops_normalized.csv (16.971 dòng x 15 cột)"] --> B["Bước 1: Chọn 12 cột mô hình (Bỏ cpu_model, gpu_model, cosmetic_condition)"]
    B --> C["Bước 2: Khử trùng lặp 100% trên 12 cột (Loại 1.046 dòng, còn 15.925 dòng / 11.413 cấu hình)"]
    C --> D["Bước 3: StratifiedGroupKFold (n_splits=20, random_state=42)<br/>Groups = spec_key (11 đặc trưng) | Stratify = condition_type + Q1..Q4"]
    D --> E["Train thô: 14 folds<br/>11.145 dòng (69,98%) | 7.988 cấu hình"]
    D --> F["Validation thô: 3 folds<br/>2.389 dòng (15,00%) | 1.712 cấu hình"]
    D --> G["Test thô: 3 folds<br/>2.391 dòng (15,01%) | 1.713 cấu hình"]
    E --> H["Bước 4: FIT ngưỡng MAD đuôi thấp (M < -3.5) trên log1p(price_vnd) CHỈ TỪ TRAIN"]
    H -->|"Lọc 57 dòng đuôi thấp"| I["laptops_train.csv (11.088 dòng x 12 cột - 69,98%)"]
    H -->|"Transform không fit lại - lọc 14 dòng"| J["laptops_val.csv (2.375 dòng x 12 cột - 14,99%)"]
    H -->|"Transform không fit lại - lọc 10 dòng"| K["laptops_test.csv (2.381 dòng x 12 cột - 15,03%)"]
    I --> L["Bước 5: Kiểm toán 3 lớp Anti-Leakage & KS-test<br/>0 trùng index | 0 trùng dòng | 0 trùng cấu hình | KS p > 0.10"]
    J --> L
    K --> L
```

> [!IMPORTANT]
> **Nguyên tắc chống rò rỉ dữ liệu xuyên suốt:**
> 1. Khử trùng lặp chỉ chạy sau khi đã bỏ 3 cột thừa và trước khi chia tập (không học tham số phân phối).
> 2. Mọi bản ghi có cùng tổ hợp 11 đặc trưng (`spec_key`) được khóa cứng vào **cùng 1 tập duy nhất** bằng `StratifiedGroupKFold`.
> 3. Ngưỡng lọc ngoại lai đuôi thấp (`Median` và `MAD`) **chỉ `.fit()` trên tập `Train`** sau khi chia, rồi áp dụng (`transform`) lên `Train`, `Val`, `Test`.
> 4. Toàn bộ giá trị thiếu (`NaN`) được **giữ nguyên trong 3 file CSV** để bước `SimpleImputer`, `Encoder`, `Scaler` chỉ `.fit()` bên trong `Pipeline` trên `Train` khi huấn luyện.

---

## 3. Chi tiết Từng Bước Thực hiện

### Bước 1 & Bước 2: Loại bỏ cột dư thừa và Khử trùng lặp trên 12 cột mô hình

- **3 cột bị loại bỏ trước khi khử trùng lặp:**
  1. `cpu_model`: bản thô `2.389` giá trị $\rightarrow$ thay bằng `cpu_model_normalized` (`1.271` giá trị).
  2. `gpu_model`: bản thô `1.539` giá trị $\rightarrow$ thay bằng `gpu_model_normalized` (`727` giá trị).
  3. `cosmetic_condition`: thiếu `15.169 / 16.971` dòng (**89,38%**) $\rightarrow$ thay bằng `cosmetic_condition_group`.
- **Kết quả khử trùng lặp:**
  - Trùng 15 cột gốc: `352` dòng (`2,07%`).
  - Trùng ẩn phát hiện thêm sau khi bỏ 3 cột thô: **`694` dòng**.
  - Tổng cộng loại bỏ **`1.046` dòng trùng (`6,16%`)** (`1.030` dòng `new`, `16` dòng `used`).
  - Còn lại **`15.925` bản ghi duy nhất** thuộc **`11.413` nhóm tổ hợp 11 đặc trưng (`spec_key`)**.

---

### Bước 3: Chia tập 70% / 15% / 15% bằng `StratifiedGroupKFold`

#### Cấu hình thuật toán
- **Khóa nhóm (`groups`):** `spec_key` = chuỗi nối toàn bộ **11 đặc trưng đầu vào** (`brand`, `cpu_model_normalized`, `ram_gb`, `ssd_gb`, `hdd_gb`, `gpu_model_normalized`, `screen_size_in`, `screen_width_px`, `screen_height_px`, `condition_type`, `cosmetic_condition_group`), thay `NaN` bằng `'__NA__'`.
- **Khóa phân tầng (`y` phân tầng tạm thời):** `strat_key = condition_type + Q1..Q4` (4 tứ phân vị `price_vnd` tính riêng trong `new` và `used` $\rightarrow$ 8 tầng cân đối). Mốc tứ phân vị tạm thời:
  - `new`: `[1,00 ; 21,99 ; 29,59 ; 43,29 ; 269,99]` triệu VNĐ.
  - `used`: `[1,00 ; 6,80 ; 11,30 ; 17,49 ; 149,00]` triệu VNĐ.
- **Kỹ thuật chia 70 / 15 / 15 chính xác từ `StratifiedGroupKFold`:**
  - Chạy `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` (mỗi fold = `5%` dữ liệu).
  - Gán **Fold `0, 1, 2`** (3 folds = **15%**) $\rightarrow$ **Test**.
  - Gán **Fold `3, 4, 5`** (3 folds = **15%**) $\rightarrow$ **Validation**.
  - Gán **Fold `6..19`** (14 folds = **70%**) $\rightarrow$ **Train**.

#### Bảng phân bổ chi tiết theo 8 tầng dữ liệu (trước lọc ngoại lai đuôi thấp)

| Tầng phân tầng (`strat_key`) | Tổng số dòng | Train (14 folds) | Validation (3 folds) | Test (3 folds) | Train (%) | Val (%) | Test (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `new_Q1` (1,00 – 21,99 tr) | 2.354 | 1.647 | 354 | 353 | 69,97% | 15,04% | 15,00% |
| `new_Q2` (21,99 – 29,59 tr) | 2.336 | 1.634 | 351 | 351 | 69,95% | 15,03% | 15,03% |
| `new_Q3` (29,59 – 43,29 tr) | 2.340 | 1.638 | 351 | 351 | 70,00% | 15,00% | 15,00% |
| `new_Q4` (43,29 – 269,99 tr) | 2.343 | 1.641 | 351 | 351 | 70,04% | 14,98% | 14,98% |
| `used_Q1` (1,00 – 6,80 tr) | 1.685 | 1.180 | 252 | 253 | 70,03% | 14,96% | 15,01% |
| `used_Q2` (6,80 – 11,30 tr) | 1.592 | 1.114 | 238 | 240 | 69,97% | 14,95% | 15,08% |
| `used_Q3` (11,30 – 17,49 tr) | 1.640 | 1.148 | 246 | 246 | 70,00% | 15,00% | 15,00% |
| `used_Q4` (17,49 – 149,00 tr) | 1.635 | 1.143 | 246 | 246 | 69,91% | 15,05% | 15,05% |
| **Tổng dòng** | **15.925** | **11.145** | **2.389** | **2.391** | **69,98%** | **15,00%** | **15,01%** |
| **Số nhóm cấu hình duy nhất (`spec_key`)** | **11.413** | **7.988** | **1.712** | **1.713** | **69,99%** | **15,00%** | **15,01%** |

---

### Bước 4: Lọc Ngoại lai Đuôi thấp bằng Modified Z-score (MAD) trên `log1p(price_vnd)` — Fit chỉ trên Train

#### Công thức và Tham số
- Biến đổi logarit: $y = \ln(1 + \text{price\_vnd})$.
- Modified Z-score chuẩn Iglewicz & Hoaglin theo nhóm `(condition_type, brand)` (dùng `Median` và `MAD`, breakdown point 50%):
  $$M_i = \frac{0.6745 \cdot (y_i - \text{median}(y))}{\text{MAD}(y)}, \quad \text{MAD}(y) = \text{median}(|y - \text{median}(y)|)$$
- **Tham số:** `threshold = 3.5`, `min_group_size = 15`, `remove_high = False`.
- Chỉ loại bỏ các mẫu thỏa **$M_i < -3.5$** (giá lỗi/đặt cọc ở đuôi thấp); **giữ lại 100% đuôi cao** (máy flagship/workstation thật).
- Nhóm `(condition_type, brand)` có `< 15` mẫu trong `Train` (hoặc hãng lạ ở Val/Test) áp dụng ngưỡng **FALLBACK** tính theo toàn bộ nhóm `condition_type` của `Train`.

#### Toàn bộ 23 ngưỡng biên dưới đã học DUY NHẤT từ tập `Train` (`11.145` dòng)

| STT | Nhóm (`condition_type \| brand`) | Số mẫu Train (`n_train`) | Trung vị Train (triệu VNĐ) | `MAD` (thang log) | **Biên dưới áp dụng (triệu VNĐ)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `new \| FALLBACK (<15)` | 6.560 | 29,59 | 0,3332 | **5,25** |
| 2 | `used \| FALLBACK (<15)` | 4.585 | 11,30 | 0,4761 | **0,96** |
| 3 | `new \| ASUS` | 1.552 | 27,59 | 0,3272 | **5,05** |
| 4 | `new \| Lenovo` | 1.538 | 32,99 | 0,3537 | **5,26** |
| 5 | `used \| Dell` | 1.163 | 9,00 | 0,4745 | **0,77** |
| 6 | `used \| ASUS` | 827 | 12,99 | 0,4062 | **1,58** |
| 7 | `new \| HP` | 811 | 27,69 | 0,2770 | **6,58** |
| 8 | `new \| Acer` | 687 | 27,50 | 0,3232 | **5,14** |
| 9 | `new \| Dell` | 684 | 25,04 | 0,2132 | **8,28** |
| 10 | `used \| Lenovo` | 664 | 14,50 | 0,4780 | **1,21** |
| 11 | `used \| HP` | 577 | 9,50 | 0,4763 | **0,80** |
| 12 | `new \| Apple` | 534 | 48,99 | 0,3954 | **6,30** |
| 13 | `new \| MSI` | 499 | 34,49 | 0,4056 | **4,20** |
| 14 | `used \| Apple` | 484 | 13,70 | 0,5546 | **0,77** |
| 15 | `used \| Acer` | 391 | 12,46 | 0,3365 | **2,17** |
| 16 | `used \| MSI` | 254 | 11,99 | 0,3488 | **1,96** |
| 17 | `new \| Gigabyte` | 129 | 33,99 | 0,1372 | **16,68** |
| 18 | `used \| Microsoft` | 100 | 9,50 | 0,3429 | **1,60** |
| 19 | `new \| LG` | 52 | 31,59 | 0,2539 | **8,46** |
| 20 | `new \| Microsoft` | 38 | 23,49 | 0,3094 | **4,72** |
| 21 | `used \| Samsung` | 19 | 6,90 | 0,6093 | **0,29** |
| 22 | `used \| Gigabyte` | 18 | 21,49 | 0,2125 | **7,13** |
| 23 | `used \| Fujitsu` | 15 | 4,80 | 0,3483 | **0,79** |

#### Kết quả lọc ngoại lai đuôi thấp trên từng tập (áp đúng bảng ngưỡng học từ Train)

| Tập dữ liệu | Số dòng trước lọc | Ngoại lai thấp bị loại (`new` / `used`) | Khoảng giá bị loại (triệu VNĐ) | **Số dòng sạch sau lọc** |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 11.145 | **57** (`22 new` / `35 used`) | 1,00 – 14,99 | **11.088** |
| **Validation** | 2.389 | **14** (`4 new` / `10 used`) | 1,00 – 7,50 | **2.375** |
| **Test** | 2.391 | **10** (`4 new` / `6 used`) | 1,00 – 4,49 | **2.381** |
| **Tổng cộng** | **15.925** | **81** (`30 new` / `51 used`) | 1,00 – 14,99 | **15.844** (`93,36%` dữ liệu gốc) |

**Ví dụ tiêu biểu các dòng lỗi `new` bị lọc bỏ:**
- `Train`: Microsoft Snapdragon X Elite 16GB/512GB (`1,00 tr`), Acer Core i5-13420H 16GB/512GB (`1,39 tr`), ASUS Core 5 320 (`1,49 tr`), ASUS Core Ultra 9 285H (`1,99 tr`).
- `Validation`: Acer Core Ultra 9 275HX 64GB/2TB (`1,39 tr`).
- `Test`: Lenovo Core Ultra 5 228V 32GB/512GB (`1,00 tr`), HP Core Ultra 5 125H (`1,41 tr`), ASUS Ryzen 7 7435HS (`1,99 tr`).

---

## 4. Kiểm toán Chất lượng Chia tập & Chống Data Leakage

### 4.1. Kiểm tra 3 Lớp Anti-Leakage (Assertions)

| Hạng mục kiểm tra | Kết quả thực tế | Trạng thái |
| :--- | :---: | :---: |
| **Lớp 1:** Trùng index gốc (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`) | **`0` / `0` / `0`** | **ĐẠT** |
| **Lớp 2:** Trùng bản ghi 100% trên 12 cột xuất ra (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`) | **`0` / `0` / `0`** | **ĐẠT** |
| **Lớp 3:** Trùng tổ hợp 11 đặc trưng `spec_key` (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`) | **`0` / `0` / `0`** | **ĐẠT** |
| Cột phái sinh từ giá (`price_tier`, `strat_key`, `mod_z_score`) trong `X` | Không tồn tại (`0` cột) | **ĐẠT** |
| Ngưỡng MAD lọc ngoại lai có dùng dữ liệu Val/Test không? | Không — chỉ `.fit()` trên `Train` | **ĐẠT** |
| Dữ liệu thiếu (`NaN`) có bị điền trước khi chia không? | Không — giữ nguyên `NaN` cho `Pipeline` | **ĐẠT** |

### 4.2. So sánh Phân phối Biến Mục tiêu `price_vnd` giữa 3 Tập

| Tập | Số dòng | Tỷ lệ (%) | `new` (%) | `used` (%) | Min (tr) | Q1 (tr) | **Median (tr)** | Mean (tr) | Std (tr) | Q3 (tr) | P95 (tr) | Max (tr) | Skew gốc | Skew log |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 11.088 | 69,98% | 58,96% | 41,04% | 1,00 | 12,80 | **21,99** | 27,51 | 24,00 | 33,49 | 70,99 | 269,99 | 2,853 | -0,471 |
| **Validation** | 2.375 | 14,99% | 59,07% | 40,93% | 1,00 | 12,90 | **22,55** | 28,33 | 25,67 | 34,49 | 75,00 | 249,99 | 2,884 | -0,405 |
| **Test** | 2.381 | 15,03% | 58,88% | 41,12% | 1,00 | 12,90 | **22,19** | 27,80 | 24,57 | 33,99 | 71,99 | 222,99 | 2,836 | -0,485 |

**Kiểm định thống kê Kolmogorov–Smirnov (2-sample KS-test) trên `price_vnd`:**
- **Train vs Validation:** `KS = 0.0275`, **`p-value = 0.1015`** ($> 0.05$) $\rightarrow$ Không có khác biệt phân phối có ý nghĩa thống kê.
- **Train vs Test:** `KS = 0.0216`, **`p-value = 0.3168`** ($> 0.05$) $\rightarrow$ Không có khác biệt phân phối có ý nghĩa thống kê.
- **Validation vs Test:** `KS = 0.0134`, **`p-value = 0.9806`** ($> 0.05$) $\rightarrow$ Không có khác biệt phân phối có ý nghĩa thống kê.

### 4.3. So sánh Tỷ lệ Top 10 Hãng (`brand`) giữa 3 Tập

| Hãng (`brand`) | Train (%) | Validation (%) | Test (%) |
| :--- | :---: | :---: | :---: |
| **ASUS** | 21,25% | 22,53% | 20,45% |
| **Lenovo** | 19,81% | 18,61% | 17,89% |
| **Dell** | 16,65% | 15,28% | 19,11% |
| **HP** | 12,49% | 14,02% | 14,36% |
| **Acer** | 9,57% | 9,73% | 8,02% |
| **Apple** | 9,17% | 10,65% | 9,66% |
| **MSI** | 6,77% | 5,43% | 6,05% |
| **Gigabyte** | 1,32% | 1,26% | 1,30% |
| **Microsoft** | 1,23% | 0,93% | 0,97% |
| **LG** | 0,58% | 0,67% | 0,67% |

### 4.4. So sánh Tỷ lệ Dữ liệu Thiếu (`NaN`) giữa 3 Tập (Chưa Impute để chống Leakage)

| Cột đặc trưng | Train (`NaN` / %) | Validation (`NaN` / %) | Test (`NaN` / %) |
| :--- | :---: | :---: | :---: |
| `cosmetic_condition_group` | 3.267 (29,46%) | 714 (30,06%) | 723 (30,37%) |
| `gpu_model_normalized` | 2.870 (25,88%) | 628 (26,44%) | 652 (27,38%) |
| `screen_width_px` | 1.943 (17,52%) | 447 (18,82%) | 420 (17,64%) |
| `screen_height_px` | 1.943 (17,52%) | 447 (18,82%) | 420 (17,64%) |
| `screen_size_in` | 979 (8,83%) | 207 (8,72%) | 186 (7,81%) |
| `ssd_gb` | 705 (6,36%) | 146 (6,15%) | 145 (6,09%) |
| `hdd_gb` | 705 (6,36%) | 146 (6,15%) | 145 (6,09%) |
| `cpu_model_normalized` | 361 (3,26%) | 55 (2,32%) | 63 (2,65%) |
| `ram_gb` | 228 (2,06%) | 38 (1,60%) | 38 (1,60%) |

---

## 5. Danh mục Các File CSV Đã Xuất

Cả 3 file lưu chuẩn `UTF-8` (`index=False`), gồm 12 cột sạch (`price_vnd` + 11 đặc trưng đầu vào):
`['price_vnd', 'brand', 'cpu_model_normalized', 'ram_gb', 'ssd_gb', 'hdd_gb', 'gpu_model_normalized', 'screen_size_in', 'screen_width_px', 'screen_height_px', 'condition_type', 'cosmetic_condition_group']`.

| File CSV | Số dòng | Số cấu hình duy nhất | Số cột | Dung lượng | Mục đích sử dụng |
| :--- | :---: | :---: | :---: | :---: | :--- |
| [`laptops_train.csv`](file:///c:/KHDL_DUTAI/ds-project/data/laptops_train.csv) | **11.088** | 7.938 | 12 | 1.008.348 bytes (~985 KB) | Huấn luyện mô hình & `.fit()` toàn bộ `Pipeline` tiền xử lý |
| [`laptops_val.csv`](file:///c:/KHDL_DUTAI/ds-project/data/laptops_val.csv) | **2.375** | 1.699 | 12 | 215.501 bytes (~210 KB) | So sánh mô hình, chọn đặc trưng, tinh chỉnh siêu tham số |
| [`laptops_test.csv`](file:///c:/KHDL_DUTAI/ds-project/data/laptops_test.csv) | **2.381** | 1.706 | 12 | 214.920 bytes (~210 KB) | Khóa kín — chỉ đánh giá cuối cùng **1 lần duy nhất** |

---

## 6. Ghi chú Minh bạch & Khuyến nghị cho Bước Huấn luyện Tiếp theo

> [!NOTE]
> **Ghi chú về hãng siêu hiếm (`Unseen Brand`):**
> Do `Xiaomi` chỉ có đúng `3` mẫu trong toàn bộ bộ dữ liệu và bị gom cùng nhóm `spec_key` vào Test (`Unseen brands: Val = 0, Test = {'Xiaomi'}`), bước tiền xử lý ở giai đoạn huấn luyện cần:
> - Gom các hãng hiếm (`< 15` mẫu trong `Train`) thành nhóm `'Other'` (hoặc bật `OneHotEncoder(handle_unknown='ignore')`).
> - Điều này cũng mô phỏng đúng thực tế triển khai khi hệ thống gặp một hãng laptop mới chưa có trong tập huấn luyện.


