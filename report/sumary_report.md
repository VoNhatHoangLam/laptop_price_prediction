# BÁO CÁO TỔNG HỢP DỰ ÁN: LÀM SẠCH, CHIA TẬP & PHÂN TÍCH DỮ LIỆU (EDA) — DỰ ĐOÁN GIÁ LAPTOP


---

## 1. Tóm Tắt Nhanh 

- **Bài toán:** Hồi quy dữ liệu bảng (Tabular Regression) dự đoán giá niêm yết laptop (`price_vnd`, đơn vị VNĐ).
- **Quy mô dữ liệu:** `17,064` dòng gốc → làm sạch còn **`16,971` dòng × `16` cột** (`data/processed/laptops_normalized.csv`) → chia **70 / 15 / 15** thành:
  - **`train.csv`:** `11,877` dòng (`69.98%`) — **chỉ dùng tập này cho EDA, `fit()` tiền xử lý và huấn luyện.**
  - **`valid.csv`:** `2,547` dòng (`15.01%`) — dùng cho chọn siêu tham số / early stopping.
  - **`test.csv`:** `2,547` dòng (`15.01%`) — khóa kín, chỉ chấm điểm cuối cùng 1 lần.
- **Bản đồ tệp quan trọng trong dự án:**

| Thành phần | Đường dẫn | Ghi chú sử dụng |
| :--- | :--- | :--- |
| Dữ liệu chuẩn hóa (trước chia) | `data/processed/laptops_normalized.csv` | `16,971 × 16`, đã làm sạch sơ bộ |
| Tập chia **16 cột gốc** | `data/processed/dataset/` *(hoặc `original_columns/`)* | Giữ nguyên `NaN`; đọc với `encoding="utf-8-sig"` |
| Tập chia **27 cột (kèm 11 cờ)** | `data/processed/with_flags/` | 16 cột gốc + 8 cờ `*_is_missing` + 3 cờ máy cũ |
| Danh sách bất thường trên Train | `data/processed/train_anomalies.csv` | `1,804` dòng gắn cờ 3 mức (`error` / `mild` / `watch`) |
| Notebook EDA | `notebooks/eda_train.ipynb` | Chạy hoàn toàn trên `train.csv` |
| Báo cáo chi tiết từng phần | [Làm sạch](laptops_data_cleaning_report.md) · [Chia tập](Data_splitting_report.md) · [EDA](eda_report.md) | Kèm 13 biểu đồ trong `report/figures/` |

---

## 2. Tổng Quan Quy Trình Dữ Liệu

```mermaid
flowchart LR
    RAW["laptops.csv<br/>(17,064 × 12)"] --> CLEAN["Làm sạch & Chuẩn hóa<br/>- Loại 21 ngoài phạm vi (iMac/Display)<br/>- Loại 72 bất thường rõ rệt<br/>- Chuẩn hóa CPU/GPU/Ngoại hình"]
    CLEAN --> NORM["laptops_normalized.csv<br/>(16,971 × 16)"]
    NORM --> SPLIT["Chia tập 1 lần (70 / 15 / 15)<br/>StratifiedGroupKFold(k=20, seed=42)<br/>Khóa nhóm 10 cột phần cứng (0 overlap)"]
    SPLIT --> TR["train.csv<br/>11,877 dòng"]
    SPLIT --> VA["valid.csv<br/>2,547 dòng"]
    SPLIT --> TE["test.csv<br/>2,547 dòng"]
    TR --> EDA["EDA & Phát hiện bất thường<br/>(100% chỉ trên Train)<br/>-> train_anomalies.csv + 13 biểu đồ"]
    EDA --> FE["Pipeline Tiền xử lý & Modeling<br/>fit(train) -> transform(valid, test)"]
```

### Tóm tắt bước làm sạch sơ bộ (trước khi chia tập)
Từ `17,064` dòng × `12` cột trong `laptops.csv`:
1. **Chuẩn hóa định dạng:** Ép kiểm tra 3 trường bắt buộc (`price_vnd > 0`, `brand` không rỗng, `condition_type ∈ {new, used}`), gộp cách viết hoa/thường tên hãng (`Lenovo`/`LENOVO`), chuẩn hóa Unicode và khoảng trắng.
2. **Loại sản phẩm ngoài phạm vi & lỗi giá trị:** Loại `21` dòng iMac / Apple Studio Display; đặt `NaN` cho `8` màn hình `< 10"`, `3` RAM `512 GB`, `1` SSD `512,000 GB` và các cặp độ phân giải khuyết 1 chiều.
3. **Chuẩn hóa cặp ổ cứng (`ssd_gb`, `hdd_gb`):** Nếu 1 ổ dương và ổ kia khuyết thì điền `0` cho ổ kia (`512, NaN → 512, 0`); nếu cả hai đều `0` hoặc khuyết thì đặt `NaN, NaN`.
4. **Loại `72` dòng cực đoan sai rõ rệt:** `65` máy cũ giá `< 1,000,000đ`, `4` máy MSI ghi SSD `10,240–12,000 GB`, và `3` dòng giá cao bất thường `281.99M – 396.99M` → còn **`16,971` dòng**.
5. **Bổ sung cột chuẩn hóa:** Tạo `cpu_model_normalized` (giảm `2,389 → 1,271` giá trị), `gpu_model_normalized` (giảm `1,539 → 727` giá trị), `gpu_vram_gb`, và `cosmetic_condition_group` (`new`, `like_new`, `scratched`, `dented`, hoặc `NaN`).

---

## 3. Chiến Lược Chia Tập Dữ Liệu (`train / valid / test`)

### 3.1 Nguyên tắc thiết kế
- **Không xóa dòng, không điền khuyết (`NaN` giữ nguyên 100%):** Bảo toàn đủ `11,877 + 2,547 + 2,547 = 16,971` dòng, giúp bước tiền xử lý sau này hoàn toàn kiểm soát việc xử lý `NaN` theo nguyên tắc `fit` trên `train` — tránh rò rỉ dữ liệu và tương quan nhân tạo.
- **Chống rò rỉ cấu hình trùng (`Group-Aware`):** Toàn tập `16,971` dòng chỉ gồm `10,468` cấu hình phần cứng độc lập (nhóm lớn nhất có `28` tin đăng trùng cấu hình). Hệ thống băm SHA-1 `spec_group_id` từ **10 cột phần cứng** (`brand`, `cpu_model_normalized`, `ram_gb`, `ssd_gb`, `hdd_gb`, `gpu_model_normalized`, `gpu_vram_gb`, `screen_size_in`, `screen_width_px`, `screen_height_px`) để khóa mọi máy cùng cấu hình vào đúng **1 tập duy nhất** (**0 overlap** giữa `train`, `valid`, `test`).
- **Cân bằng phân phối (`Stratified`):** Phân tầng theo **20 tầng** (`condition_type` × `10 deciles` của `log1p(price_vnd)`).
- **Lưu ý cho kỹ sư Modeling:** Dù thuật toán chia dùng `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`, bước này **chỉ chạy 1 lần duy nhất** để gộp 20 khối 5% thành 3 file Hold-out cố định (`Folds 6..19` → `train`, `3..5` → `valid`, `0..2` → `test`). **Bạn KHÔNG cần train 20 fold** — chỉ cần huấn luyện bình thường trên `train.csv` (hoặc dùng `GroupKFold` nội bộ trên `train.csv` nếu muốn làm CV).

### 3.2 Kết quả kiểm chứng chất lượng chia tập (14/14 Assertions PASS, SHA-256 Reproducible)

| Chỉ số kiểm chứng | `train.csv` | `valid.csv` | `test.csv` | Đánh giá |
| :--- | :---: | :---: | :---: | :--- |
| **Số dòng / Tỷ lệ** | **`11,877`** (`69.98%`) | **`2,547`** (`15.01%`) | **`2,547`** (`15.01%`) | Đạt chuẩn `70 / 15 / 15` |
| **Số cấu hình độc lập (`spec_group_id`)** | `7,325` | `1,569` | `1,574` | Tổng `10,468` |
| **Overlap `spec_group_id` giữa các tập** | `0` | `0` | `0` | **Zero Leakage** |
| **Tỷ lệ máy mới (`new`)** | `61.31%` | `61.25%` | `61.29%` | Lệch max `0.063%` |
| **Median `price_vnd`** | `22.59M` | `22.99M` | `22.70M` | Lệch `≤ 1.77%` |
| **KS-test `log1p(price_vnd)` vs Train** | — | `0.0104` (`p = 0.9763`) | `0.0085` (`p = 0.9977`) | Phân phối đồng nhất (`p > 0.05`) |

### 3.3 Nên chọn thư mục dữ liệu nào?
- **`data/processed/dataset/` (hoặc `original_columns/` — 16 cột):** Dùng khi muốn tự xây toàn bộ pipeline đặc trưng từ đầu.
- **`data/processed/with_flags/` (27 cột):** Khuyên dùng trực tiếp cho huấn luyện. Giữ nguyên 16 cột gốc (kể cả `NaN`) và bổ sung **11 cột cờ `int8` (`0/1`, 0 NaN)**:
  - **8 cờ chỉ báo khuyết:** `cpu_is_missing`, `ram_is_missing`, `storage_is_missing`, `gpu_is_missing`, `gpu_vram_is_missing`, `screen_size_is_missing`, `screen_res_is_missing`, `cosmetic_is_missing`.
  - **3 cờ mô tả máy cũ (regex từ `cosmetic_condition`, máy `new` luôn `= 0`):** `has_repair_note` (`1,220`), `has_battery_note` (`1,213`), `has_severe_defect_note` (`4`).

---

## 4. Kết Quả Khám Phá & Phân Tích Dữ Liệu (EDA trên Tập Train)

> **Nguyên tắc chống rò rỉ:** Toàn bộ thống kê, ngưỡng và quyết định dưới đây được thực hiện **100% chỉ trên `train.csv` (`11,877` dòng × `16` cột)**; tuyệt đối không nhìn vào `valid.csv` hay `test.csv`.

### 4.1 Biến mục tiêu `price_vnd`
- Phân bố từ `1.00M` đến `269.99M` VNĐ; **trung vị `22.59M`**, **trung bình `27.96M`**.
- **Lệch phải mạnh:** `Skewness = 2.843` trên giá gốc; sau khi biến đổi **`log1p(price_vnd)`** giảm còn **`-0.558`** (gần dạng chuông, chỉ còn 1 "vai" bên trái ở vùng `3M–10M` do nhóm máy cũ giá thấp).
- **Quyết định:** Huấn luyện trên `log1p(price_vnd)` để tối ưu sai số tương đối (sai 10% ở máy 10M quan trọng ngang sai 10% ở máy 100M), sau đó `expm1()` về VNĐ để báo cáo **MAE, MAPE, RMSE riêng cho máy mới và máy cũ**.

![Phân phối giá gốc và log1p](figures/03_price_distribution.png)

### 4.2 Dữ liệu thiếu là MNAR (Thiếu mang thông tin giá)
Máy cũ chiếm `38.7%` tập train. Nếu thiếu là ngẫu nhiên, tỷ lệ máy cũ trong nhóm thiếu cũng phải xấp xỉ `38.7%`. Thực tế hoàn toàn ngược lại:

| Cột | Số dòng thiếu | % máy cũ trong nhóm thiếu | Median giá khi CÓ | Median giá khi THIẾU | Bản chất thiếu |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gpu_model_normalized` | `2,935` | `78.1%` | `25.5M` | `10.0M` | **MNAR** — tập trung máy cũ giá rẻ |
| `gpu_vram_gb` | `4,571` | `67.9%` | `26.0M` | `14.7M` | **MNAR** — **CẢNH BÁO:** có `1,168` máy GPU rời bị thiếu VRAM (`25.9M`), **tuyệt đối không điền 0** |
| `screen_width_px` | `2,097` | `75.2%` | `23.9M` | `12.0M` | **MNAR** — tập trung máy cũ giá rẻ |
| `screen_size_in` | `1,004` | `77.3%` | `23.4M` | `10.0M` | **MNAR** — tập trung máy cũ giá rẻ |
| `cosmetic_condition_group` | `3,318` | `100.0%` | `27.0M` | `10.0M` | **Cấu trúc** — chỉ thiếu ở máy cũ không mô tả |
| `ssd_gb` | `702` | `40.2%` | `22.7M` | `21.5M` | Gần ngẫu nhiên |
| `cpu_model` (thiếu / lỗi crawl) | `371` thiếu + `61` rác + `197` codename | `0% – 27.5%` | `22.0M` | **`28.0M – 38.0M`** | **MNAR ngược** — rơi vào máy mới tầm trung–cao, không được xóa |

![Giá khi có và khi thiếu dữ liệu](figures/02_missing_vs_price.png)

### 4.3 Kiểm toán bất thường trên Train (`train_anomalies.csv` — 22 luật, 3 mức độ)
Tổng cộng có **`1,804` dòng (`15.2%` train)** bị gắn cờ. **Lưu ý:** không phải toàn bộ đều là dữ liệu sai — cần xử lý phân tầng theo mức độ nghiêm trọng:

| Mức độ (`severity`) | Số dòng | Thành phần chính | Hành động khuyến nghị |
| :--- | :---: | :--- | :--- |
| **`error`** | **`795`** | • Lỗi chuỗi crawl: `383` `cpu_colon_codename` (VD: `: Arrow Lake`), `33` `AI Đề xuất`, `29` tên GPU không tồn tại (`RTX 6144`, `RTX 1650`, `GTX 3050`), `10` `cpu_norm_lost`.<br>• `260` dòng trùng hoàn toàn 16 cột (`2.19%`).<br>• `42` dòng quá thưa (thiếu `≥ 5/6` thông số chính), `5` dòng `hdd_gb` nhầm SSD (`512`/`1280`).<br>• **Chỉ `38` dòng mâu thuẫn giá rõ rệt:** `15` máy mới giá `< 5M`, `14` giá đúng `1.0M`, `7` máy mới giá thấp bất thường theo phân khúc CPU, `5` máy RAM `≥ 32GB` giá `< 8M` *(có dòng dính nhiều luật)*. | Sửa các lỗi có thể khôi phục (tên GPU, HDD nhầm SSD, chuẩn hóa CPU); khử trùng `260` dòng (hoặc dùng `GroupKFold`); rà tay `38` ca sai giá (đặc biệt 2 máy Ryzen 7 5700U trong nhóm 7 dòng CPU) trước khi loại. |
| **`mild`** | **`876`** | • `404` GPU Apple ghi số nhân (`10 nhân GPU`, `GPU 10 lõi`).<br>• `321` CPU thiếu tên hãng (`Ultra 5 225H`, `i5-13420H`).<br>• `141` thiếu `4/6` trường; `71` lệch giá nhẹ theo phân khúc CPU; `34` SSD dung lượng lẻ (`528 = 512+16`, `640 = 512+128`); `6` lỗi nhãn `brand` (`intel`, `Hãng khác`). | **Giữ lại**, chuẩn hóa bằng regex ở bước tiền xử lý (tách số nhân GPU Apple ra cột riêng, bổ sung hãng CPU) và theo dõi residual. |
| **`watch`** | **`133`** | • `91` cấu hình workstation/flagship (`RAM ≥ 128GB`, `SSD ≥ 4TB`, `VRAM ≥ 24GB`).<br>• `58` lệch giá theo CPU nhưng khớp RAM/đời chip; `47` giá vượt `Q3 + 2×IQR` trên log giá; `15` RAM hiếm (`2/6/20GB`); `3` máy mới `< 5M` dùng chip Celeron/Pentium; `3` màn hình `10"`/`20"`. | **Tuyệt đối giữ lại** (phản ánh đúng phân khúc cao cấp / đặc thù, không cắt IQR mù quáng). |

*Kiểm tra toàn vẹn logic đạt **0 lỗi** trên tập train:* không có máy mới bị gắn ngoại hình trầy/móp, không có màn hình đảo chiều (`height > width`), không có máy mới RAM `< 4GB`, không có dòng `ssd == 0 & hdd == 0`, không có GPU rời có `VRAM == 0`.

![Vị trí các điểm bất thường theo cấu hình và giá](figures/13_anomalies_overlay.png)

### 4.4 6 Phát Hiện Cốt Lõi (Insights) Quyết Định Thiết Kế Mô Hình

1. **Tình trạng máy (`condition_type`) là yếu tố tách giá mạnh nhất:**
   - Trung vị máy mới **`29.5M`** vs máy cũ **`11.4M`** (**gấp `2.59` lần**). Khoảng cách này giữ nguyên ngay cả khi cố định RAM (`8GB: 2.5x`, `16GB: 1.9x`, `32GB: 2.2x`, `64GB: 3.0x`).
   - *Lưu ý về ngoại hình (`cosmetic_condition_group`):* Trên máy cũ, `scratched` (`15.9M`) cao hơn `like_new` (`13.6M`) và `dented` (`9.4M`) do nhiễu cấu hình (`dented` có RAM trung vị `8GB`, nhóm khuyết mô tả có SSD `256GB`). Nên giữ làm biến phân loại (coi `Missing` là 1 nhóm riêng) nhưng không diễn giải nhân quả thuần túy.

2. **Chuẩn hóa CPU theo 3 chiều (Phân khúc × Công suất × Thế hệ) là đòn bẩy mô hình hóa mạnh nhất:**
   - Từ `1,063` chuỗi `cpu_model_normalized`, dùng regex thuần (không chạm nhãn giá) tách thành `cpu_brand` (`6`), `cpu_line` (`18`), `cpu_line_tier` (`45`), `cpu_power_class` (`U/P/H/HX...`) và `cpu_gen` / `cpu_line_gen`.
   - **Phân tách giá cực rõ:** Cố định máy mới RAM `16GB`: `Core i5 (23.7M) → i7 (32.4M) → i9 (39.3M)`; `Ultra 5 (29.2M) → Ultra 7 (35.0M) → Ultra 9 (47.0M)`; `Ryzen 5 (21.5M) → Ryzen 7 (28.0M) → Ryzen 9 (55.0M)`.
   - **Đời chip quyết định giá máy cũ:** `Core i` cũ tăng đều từ `Gen 2 (1.5M) → Gen 8 (6.4M) → Gen 12 (12.0M) → Gen 13 (16.6M) → Gen 14 (35.0M)`.
   - **Hậu tố công suất:** `HX` đắt gấp `2.3x` `U` ở máy mới (`51.3M` vs `22.0M`) và gấp `3.7x` ở máy cũ (`30.3M` vs `8.3M`).
   - **Bằng chứng định lượng (Ridge `alpha=3.0`, 5-fold `GroupKFold` trên `log1p(price_vnd)`):**

| Tổ hợp đặc trưng | $R^2$ máy mới | $R^2$ máy cũ | Mức tăng so với A |
| :--- | :---: | :---: | :--- |
| **A.** Cấu hình cơ bản (RAM, SSD, màn hình, GPU rời) | `0.654` | `0.519` | — |
| **B.** A + `cpu_brand` | `0.659` | `0.609` | `+0.005` / `+0.090` |
| **C.** A + `cpu_line_tier` | `0.733` | `0.646` | `+0.079` / `+0.127` |
| **D.** A + `cpu_line_tier` + `cpu_power_class` + `cpu_line_gen` | **`0.767`** | **`0.722`** | **`+0.113` / `+0.203`** |
| **E.** D + `brand` | `0.773` | `0.731` | `+0.119` / `+0.212` |
| **F.** **Chỉ riêng thông tin CPU** | `0.646` | **`0.660`** | Vượt toàn bộ phần cứng còn lại (A) ở máy cũ |

![Đóng góp của phân khúc, công suất và đời CPU](figures/11_cpu_power_and_r2.png)

3. **RAM, SSD và độ phân giải (`screen_megapixels`) dẫn đầu tương quan số; HDD gần như không có giá trị:**
   - Tương quan **Spearman** với `price_vnd`: `ram_gb` (`0.69`), `ssd_gb` (`0.66`), `screen_megapixels = width × height / 1e6` (`0.64`), `gpu_vram_gb` (`0.31`), `screen_size_in` (`0.23`), `hdd_gb` (`-0.08`).
   - RAM có **quan hệ nhân** với giá máy mới (`8GB: 19.0M → 16GB: 29.3M → 32GB: 55.0M → 64GB: 120.3M`, mỗi lần gấp đôi RAM giá tăng `1.55x – 2.19x`).
   - Độ phân giải tổng (`0.64`) quan trọng hơn hẳn kích thước vật lý theo inch (`0.23`).
   - `93.4%` mẫu có `hdd_gb == 0`, `5.9%` thiếu, chỉ `0.7%` (`83` mẫu) thực sự có HDD → nên thay bằng `has_hdd` và `total_storage_gb = ssd_gb + hdd_gb`.

4. **So sánh thương hiệu (`brand`) bắt buộc phải tương tác với `condition_type`:**
   - Tỷ lệ máy cũ chênh lệch rất lớn giữa các hãng (`Microsoft 71%`, `Dell 61%`, `Apple 48%`, `ASUS 32%`, `Gigabyte 11%`). Gộp chung Dell có median `14.4M`, nhưng riêng máy mới là `24.9M`.
   - Top giá máy mới: `Apple (50.9M) > Gigabyte (36.0M) > MSI (34.5M) > Lenovo (32.9M) > ASUS/Acer (28.0M) > HP (27.7M) > Dell (24.9M)`. Apple có độ rớt giá mới/cũ lớn nhất (`50.9M` vs `13.5M`, gấp `3.8x`).

5. **GPU rời kéo giá lên rõ rệt nhưng cần chuẩn hóa kỹ:**
   - GPU NVIDIA rời tạo chênh lệch giá lớn so với GPU tích hợp ở cả máy mới lẫn cũ; cần trích xuất số nhân GPU cho dòng Apple (`404` dòng) và sửa lỗi tên GPU (`29` dòng).

6. **Trùng lặp nội bộ tập Train (`260` dòng, `2.19%`):**
   - Dù đã đảm bảo `0 overlap` giữa `train / valid / test`, bên trong `train.csv` vẫn có `260` dòng trùng 100% cả 16 cột. Khi làm Cross-Validation trong `train`, **bắt buộc dùng `GroupKFold` theo cấu hình** (hoặc khử trùng nhất quán) để điểm CV không bị ảo.

---

## 5. Hướng Dẫn Thực Chiến Cho Kỹ Sư Tham Gia Dự Án (Next Steps)

Để bắt tay vào xây dựng pipeline tiền xử lý và huấn luyện mô hình mà không mắc lỗi leakage hay sai lệch dữ liệu, hãy tuân thủ checklist sau:

### Bước 1: Thiết lập & Quy tắc bất di bất dịch
1. **Đọc dữ liệu:** Luôn đọc CSV bằng `pd.read_csv(..., encoding="utf-8-sig")` (khuyến nghị bắt đầu từ `data/processed/with_flags/`).
2. **Chống Data Leakage:** Mọi bộ điền khuyết (imputer), bộ gom nhãn hiếm, target/frequency encoder chỉ được `fit()` trên `train.csv` (hoặc trên `train_fold` khi chạy CV) rồi `transform()` sang `valid.csv` và `test.csv`. Không chạm vào `test.csv` cho đến khi chốt mô hình cuối.
3. **Cross-Validation nội bộ:** Nếu chạy K-Fold trên `train.csv`, dùng `GroupKFold` / `StratifiedGroupKFold` nhóm theo 10 cột phần cứng (hoặc khử trùng `260` dòng trùng).

### Bước 2: Tiền xử lý & Làm sạch (áp dụng trên `train`, kiểm soát chặt trên `valid/test`)
1. **Xử lý bất thường theo tầng (`train_anomalies.csv`):**
   - Sửa lỗi deterministic (áp dụng chung cho cả 3 tập): chuẩn hóa tên GPU sai (`RTX 1650 → GTX 1650`, `GTX 3050/3060 → RTX 3050/3060`, `RTX 6144 → NaN`), sửa `brand == "intel"`, chuẩn hóa chuỗi CPU thiếu tên hãng.
   - Chỉ lọc trên `train` (cân nhắc thử nghiệm A/B trên `valid`): loại các dòng `error` sai giá rõ rệt (`38` dòng, nhớ rà tay 7 dòng `price_low_vs_cpu_tier`) và các dòng `sparse_row_severe` (`42` dòng). **Không xóa tầng `watch` (`133` dòng).**
2. **Xử lý giá trị thiếu (`NaN`):**
   - Giữ đủ **8 cờ `*_is_missing`** (đã có sẵn trong `with_flags/`).
   - Điền khuyết theo nhóm ngữ cảnh `(condition_type, brand)` bằng median/mode học từ `train` (hoặc để `NaN` tự nhiên cho LightGBM / CatBoost / XGBoost).
   - **Tuyệt đối không điền `0` cho `gpu_vram_gb` đang thiếu** (vì có `1,168` máy GPU rời bị thiếu VRAM).
   - Với `cosmetic_condition_group`: giữ nhóm thiếu ở máy cũ thành 1 nhãn riêng (VD: `"unknown_used"`).

### Bước 3: Feature Engineering ưu tiên cao
1. **Nhóm CPU (ưu tiên #1 — mang lại mức tăng $R^2$ lớn nhất):** Đưa hàm regex từ `notebooks/eda_train.ipynb` vào pipeline để tạo:
   - `cpu_brand`, `cpu_line`, `cpu_line_tier`, `cpu_power_class`, `cpu_gen`, `cpu_line_gen` *(giữ dạng ghép `line + gen` vì đánh số đời AMD Ryzen không tuyến tính như Intel Core i)* và `cpu_parse_status`.
2. **Nhóm GPU:** `gpu_type` (integrated / discrete / apple / missing), `gpu_brand`, `gpu_tier`, và tách `apple_gpu_cores` từ `404` chuỗi dạng `"10 nhân GPU"`.
3. **Nhóm Lưu trữ & Màn hình:** `total_storage_gb = ssd_gb + hdd_gb`, `has_hdd`, `screen_megapixels = (screen_width_px * screen_height_px) / 1e6`, `aspect_ratio`, `screen_ppi`.
4. **Tương tác đặc trưng:** `brand × condition_type` (cần tạo rõ cho mô hình tuyến tính/NN; mô hình cây GBDT có thể tự học nhưng thêm tương tác vẫn hữu ích).

### Bước 4: Huấn luyện & Đánh giá mô hình
- **Target:** Train trên `y = np.log1p(price_vnd)`, dự đoán về giá thật bằng `y_pred = np.expm1(pred_log)`.
- **Mô hình đề xuất:** Bắt đầu từ baseline `Ridge` (đã có mốc tham chiếu $R^2 \approx 0.773$ mới / $0.731$ cũ) → nâng lên các mô hình GBDT mạnh cho tabular: **LightGBM, CatBoost, XGBoost** (ưu tiên CatBoost/LightGBM xử lý tốt categorical nhiều nhãn và `NaN`).
- **Bộ chỉ số đánh giá (trên thang VNĐ thật):** Báo cáo đồng thời **toàn cục**, **riêng `new`**, và **riêng `used`** với các metric: **MAE (VNĐ), MAPE (%), Median Absolute Percentage Error (MdAPE), RMSE, và $R^2$**.

---

## 6. Rủi Ro & Hạn Chế Cần Lưu Ý
- **Tính heuristic của luật bất thường:** Các ngưỡng `2×IQR` trên log giá và bộ từ khóa phân loại CPU/GPU là lựa chọn kỹ thuật hợp lý, không phải chân lý tuyệt đối — nên kiểm thử A/B trên `valid.csv` khi quyết định loại bỏ dòng `error`.
- **Nguồn gốc lỗi crawl chưa xác minh trực tiếp với HTML gốc:** Các nhãn như `AI Đề xuất` (`33` dòng) hay `: Arrow Lake` (`383` dòng) xuất phát từ quá trình crawl; nếu dự án có vòng crawl mới, cần sửa trực tiếp parser thay vì chỉ vá ở bước tiền xử lý.
- **Không có ID/URL tin đăng:** `260` dòng trùng trong `train.csv` có thể là 2 tin đăng giống hệt cấu hình/giá hoặc bị crawl lặp — cần theo dõi kỹ khi chọn chính sách khử trùng.
