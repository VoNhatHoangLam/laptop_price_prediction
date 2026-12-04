# Báo cáo Phân tích Khám phá Dữ liệu (EDA) trên tập Train

Toàn bộ quá trình phân tích khám phá dữ liệu, phát hiện mẫu bất thường và trực quan hóa được thực hiện trong notebook [eda_train.ipynb](../notebooks/eda_train.ipynb) **chỉ trên tập huấn luyện** [train.csv](../data/processed/dataset/train.csv) gồm **11.877 dòng và 16 cột** (kế thừa dữ liệu đã làm sạch và chuẩn hóa từ [báo cáo làm sạch dữ liệu](laptops_data_cleaning_report.md)).

---

## 1. Các bước phân tích chỉ được thực hiện trên tập Train (Chống Data Leakage)

Để tránh hiện tượng rò rỉ dữ liệu (**Data Leakage**) làm kết quả đánh giá trên `valid.csv` và `test.csv` bị lạc quan giả tạo, toàn bộ các bước dưới đây bắt buộc **chỉ thực hiện trên `train.csv`**, tuyệt đối không nạp hay quan sát `valid.csv` và `test.csv`:

| Bước phân tích | Nội dung thực hiện trên `train.csv` | Lý do không được làm trên `valid` / `test` |
| --- | --- | --- |
| **Phân tích phân phối biến mục tiêu (`price_vnd`)** | Kiểm tra độ lệch (`skewness`), khoảng giá trị, quyết định biến đổi `log1p(price_vnd)`. | Biết phân phối target của tập kiểm thử sẽ làm thiên lệch việc chọn hàm mục tiêu và phép biến đổi. |
| **Tính ngưỡng & phát hiện bất thường (Outliers / Anomalies)** | Tính `Q1`, `Q3`, `IQR` theo từng nhóm `condition_type`, rà soát mâu thuẫn phần cứng–giá và bản ghi trùng lặp. | Ngưỡng cắt nếu tính trên toàn bộ dữ liệu sẽ rò rỉ thông tin cực trị của tập `test` vào quy tắc xử lý. |
| **Phân tích dữ liệu thiếu (Missingness)** | Đo tỷ lệ thiếu, kiểm tra chênh lệch giá giữa nhóm có/thiếu thông số để chọn chiến lược điền (imputation) và tạo cờ `is_missing`. | Mọi tham số imputation (`median`, `mode`, bảng mã hóa) phải `fit` trên `train` rồi mới `transform` cho `valid`/`test`. |
| **Phân tích tương quan & thiết kế đặc trưng** | Tính tương quan Spearman/Pearson với `price_vnd`, đánh giá đặc trưng dẫn xuất như độ phân giải tổng (`screen_megapixels`). | Lựa chọn đặc trưng dựa trên tương quan với target của `valid`/`test` gây overfitting ngầm. |
| **Rút Insights & đề xuất mô hình hóa** | Phân khúc theo `brand`, `condition_type`, `cosmetic_condition_group` và phần cứng chủ lực. | Bảo toàn vai trò dữ liệu chưa từng thấy (*unseen data*) của `valid` và `test`. |

---

## 2. Tổng quan tập dữ liệu `train.csv`

- **Kích thước:** **11.877 dòng × 16 cột** (đọc với `encoding="utf-8-sig"` để xử lý ký tự UTF-8 BOM ở cột đầu `price_vnd`).
- **Tình trạng máy (`condition_type`):** **7.282** máy mới (`new`, 61,3%) và **4.595** máy cũ (`used`, 38,7%).
- **Biến mục tiêu (`price_vnd`):**
  - Nhỏ nhất: **1.000.000 VNĐ** | Trung vị: **22.590.000 VNĐ** | Trung bình: **27.958.067 VNĐ** | Phân vị 99%: **126.690.000 VNĐ** | Lớn nhất: **269.990.000 VNĐ**.
  - Độ lệch (`skewness`): **+2,843** (lệch phải mạnh); sau khi áp dụng `log1p(price_vnd)`, độ lệch giảm về **-0,558**.
- **Dữ liệu thiếu tập trung cao ở các cột:** `cosmetic_condition` (89,2% — vốn chỉ có ở máy cũ có mô tả), `gpu_vram_gb` (38,5%), `cosmetic_condition_group` (27,9%), `gpu_model` / `gpu_model_normalized` (24,7%), `screen_width_px` / `screen_height_px` (17,7%), `screen_size_in` (8,5%), `ssd_gb` / `hdd_gb` (5,9%).

---

## 3. Phát hiện và ghi nhận mẫu dữ liệu bất thường

Tập `train.csv` gốc được **giữ nguyên vẹn**. Các dòng nghi ngờ bất thường được tổng hợp và xuất ra file [train_anomalies.csv](../data/processed/train_anomalies.csv) gồm cột truy vết `train_row_index`, toàn bộ 16 cột gốc và cột **`note`** giải thích cụ thể từng lý do (một dòng thỏa nhiều tiêu chí sẽ được nối ghi chú bằng `; `).

Tổng cộng có **743 dòng duy nhất** bị gắn cờ (**6,26%** tập `train`), phân theo 3 nhóm tiêu chí:

| Nhóm | Tiêu chí phát hiện bất thường (tính trên `train.csv`) | Số dòng gắn cờ |
| --- | --- | ---: |
| **C — Chất lượng bản ghi** | Dòng trùng lặp hoàn toàn (`exact duplicate`) với một bản ghi trước đó trong tập train | 260 |
| **A — Outlier thống kê** | Outlier giá cực cao nhóm `new` (`> Q3 + 3×IQR = 105.990.000 VNĐ`) | 227 |
| **C — Chất lượng bản ghi** | Thiếu nghiêm trọng `>= 4/6` thông số phần cứng cốt lõi (4 dòng thiếu cả 6/6) | 183 |
| **A — Outlier thống kê** | Dung lượng SSD cực cao (`>= 4 TB`) | 46 |
| **A — Outlier thống kê** | Outlier giá cực cao nhóm `used` (`> Q3 + 3×IQR = 49.630.000 VNĐ`) | 37 |
| **A — Outlier thống kê** | Dung lượng VRAM cực cao (`>= 24 GB`) | 33 |
| **A — Outlier thống kê** | Dung lượng RAM cực cao (`>= 128 GB`, workstation/flagship hiếm gặp) | 27 |
| **B — Mâu thuẫn logic** | Máy mới (`new`) nhưng giá `< 5.000.000 VNĐ` (nghi lỗi cào giá / thiếu số 0 / giá cọc) | 18 |
| **B — Mâu thuẫn logic** | Lỗi chuẩn hóa CPU: có `cpu_model` nhưng `cpu_model_normalized` bị `NaN` (chủ yếu mã `M1`/`M3`/`Apple M3`) | 10 |
| **B — Mâu thuẫn logic** | Mâu thuẫn cấu hình–giá: `RAM >= 32 GB` nhưng giá `< 8.000.000 VNĐ` | 5 |
| **B — Mâu thuẫn logic** | Kích thước màn hình `> 18 inch` bất thường với laptop (20 inch) | 2 |
| **B — Mâu thuẫn logic** | GPU tích hợp thuần túy nhưng `gpu_vram_gb > 0` | 1 |

> **Lưu ý khi sử dụng `train_anomalies.csv`:** Không phải toàn bộ 743 dòng đều là dữ liệu sai cần xóa. Các dòng **Nhóm A** (flagship/workstation giá > 106 triệu, RAM 128 GB, SSD 4–8 TB, VRAM 24–32 GB) phần lớn là sản phẩm có thật nhưng nằm ở đuôi phân phối; ngược lại các dòng **Nhóm B** (ví dụ: Acer mới SSD 2 TB giá 1.389.000 VNĐ, Lenovo mới RAM 32 GB giá 1.000.000 VNĐ) và **dòng trùng lặp hoàn toàn** ở **Nhóm C** cần được rà soát/loại bỏ hoặc tách nhóm khi huấn luyện và chạy Cross-Validation.

---

## 4. Trực quan hóa dữ liệu (6 biểu đồ)

### Biểu đồ 1: Phân phối giá gốc (`price_vnd`) và sau biến đổi `log1p(price_vnd)`
![Phân phối giá gốc và log1p](figures/01_price_distribution.png)

Phân phối `price_vnd` gốc lệch phải rất mạnh (`skewness = 2,84`), đuôi kéo dài tới gần 270 triệu VNĐ khiến giá trị trung bình (28,0 triệu) cao hơn đáng kể so với trung vị (22,6 triệu). Biến đổi `log1p(price_vnd)` đưa phân phối về dạng gần đối xứng (`skewness = -0,56`), rất phù hợp làm biến mục tiêu cho các mô hình hồi quy.

---

### Biểu đồ 2: Tỷ lệ dữ liệu thiếu và chênh lệch trung vị giá giữa nhóm Có vs Thiếu
![Phân tích dữ liệu thiếu](figures/02_missing_values_analysis.png)

Tỷ lệ thiếu tập trung cao ở `gpu_vram_gb` (38,5%), `cosmetic_condition_group` (27,9%), `gpu_model_normalized` (24,7%) và độ phân giải màn hình (17,7%). Quan trọng hơn, ở hầu hết các cột này, **trung vị giá của nhóm bị thiếu thấp hơn khoảng một nửa** so với nhóm có đủ thông tin (ví dụ: thiếu `gpu_model_normalized` có trung vị 10,0 triệu so với 25,5 triệu ở nhóm có giá trị).

---

### Biểu đồ 3: Phân phối giá theo tình trạng máy (`condition_type`) và nhóm ngoại hình (`cosmetic_condition_group`)
![Phân phối giá theo tình trạng và ngoại hình](figures/03_price_by_condition_cosmetic.png)

Tình trạng máy là yếu tố phân tách giá mạnh nhất: máy mới có trung vị **29,5 triệu VNĐ**, cao gấp **2,59 lần** máy cũ (**11,4 triệu VNĐ**). Trong nhóm máy cũ, phân khúc `scratched` (15,9 triệu) có trung vị cao hơn `like_new` (13,6 triệu) và `Missing (used)` (10,0 triệu), còn `dented` (cấn móp) thấp nhất ở mức **9,4 triệu VNĐ**.

---

### Biểu đồ 4: Phân phối giá theo Top 10 hãng phổ biến (tách `new` vs `used`)
![Phân phối giá theo Top 10 hãng](figures/04_price_by_top_brands.png)

Ở phân khúc máy mới, **Apple** dẫn đầu rõ rệt (trung vị **50,89 triệu VNĐ**), tiếp theo là các hãng thiên về gaming/hiệu năng cao như **Gigabyte** (35,99 triệu), **MSI** (34,49 triệu) và **Lenovo** (32,94 triệu). Tuy nhiên, khi chuyển sang máy cũ, độ chênh giữa các hãng thu hẹp mạnh và riêng **Apple** có khoảng cách mới–cũ lớn nhất (50,89 triệu so với 13,50 triệu).

---

### Biểu đồ 5: Ma trận tương quan giữa các thông số số và giá bán (Spearman vs Pearson)
![Ma trận tương quan](figures/05_numeric_correlation_heatmap.png)

Theo hệ số tương quan Spearman (bền vững với outlier và quan hệ phi tuyến), ba biến số gắn chặt nhất với `price_vnd` là **`ram_gb` (+0,69)**, **`ssd_gb` (+0,66)** và đặc trưng dẫn xuất độ phân giải tổng **`screen_megapixels` (+0,64)**. Trong khi đó, `screen_size_in` chỉ tương quan yếu (**+0,23**) và `hdd_gb` tương quan hơi âm (**-0,08**).

---

### Biểu đồ 6: Quan hệ phần cứng chủ lực (RAM, SSD, VRAM) với giá & vị trí các mẫu bất thường
![Phần cứng chủ lực vs giá và mẫu bất thường](figures/06_hardware_vs_price_anomalies.png)

Các điểm dấu `×` màu đỏ cho thấy rõ hai cực bất thường: (1) nhóm flagship/workstation ở vùng trên bên phải (giá > 106 triệu, RAM 128–192 GB, SSD 4–8 TB, VRAM 24–32 GB) vẫn tuân theo xu hướng cấu hình cao – giá cao; và (2) nhóm lỗi dữ liệu thực sự nằm sát đáy trục tung (ví dụ RAM 32 GB hoặc SSD 2 TB nhưng giá chỉ 1–5 triệu VNĐ).

---

## 5. Các Insights quan trọng rút ra từ tập Train

### Insight 1: Phân phối giá lệch phải mạnh và phân tách sâu theo tình trạng máy (`new` vs `used`) & thương hiệu
- `price_vnd` có `skewness = +2,843`, khoảng giá trải rộng gấp **270 lần** (từ 1 triệu đến 269,99 triệu VNĐ). Khi lấy `log1p(price_vnd)`, độ lệch giảm mạnh xuống `-0,558`.
- Máy `new` có trung vị **29,50 triệu VNĐ**, gấp **2,59 lần** máy `used` (**11,38 triệu VNĐ**). Mức chênh lệch này không đồng đều giữa các hãng — mạnh nhất ở **Apple** (50,89 triệu mới vs 13,50 triệu cũ, gấp **3,77 lần** do thị trường máy cũ chứa nhiều MacBook đời cũ) và nhẹ hơn ở **Gigabyte** (35,99 triệu vs 20,00 triệu, gấp **1,80 lần**).
- **Ý nghĩa cho Modeling:** Nên huấn luyện mô hình trên mục tiêu `log1p(price_vnd)` (tối ưu tương đương sai số tương đối RMSLE/MAPE) và đảm bảo mô hình học được **tương tác giữa `brand × condition_type`**.

### Insight 2: Dữ liệu thiếu mang tín hiệu dự đoán rõ rệt (MNAR/MAR) và tồn tại nghịch lý Simpson ở nhóm ngoại hình máy cũ
- Các cột thiếu nhiều không hề thiếu ngẫu nhiên: khi thiếu `gpu_model_normalized` (24,7% tập train), có tới **78,1%** là máy cũ và trung vị giá chỉ **10,00 triệu VNĐ** (so với **25,49 triệu** khi có tên GPU). Tương tự, nhóm thiếu `gpu_vram_gb` (38,5%) có trung vị **14,70 triệu**, thấp hơn hẳn cả nhóm GPU tích hợp `VRAM = 0` (**23,69 triệu**) lẫn GPU rời `VRAM > 0` (**30,99 triệu**).
- Với `cosmetic_condition_group`, 100% số dòng thiếu (3.318 dòng) là máy cũ có trung vị **9,99 triệu VNĐ**. Đáng chú ý, nhóm máy cũ `scratched` có trung vị **15,86 triệu** — cao hơn cả `like_new` (**13,59 triệu**), phản ánh hiệu ứng nhiễu cấu trúc (*Simpson's paradox*): các máy có mô tả trầy xước chi tiết chủ yếu đến từ nguồn bán lẻ máy đời mới hơn, trong khi `like_new` và `Missing` trộn nhiều dòng máy đời sâu hơn.
- **Ý nghĩa cho Modeling:** Không nên điền giá trị thiếu bằng trung vị toàn cục mà bỏ mất trạng thái thiếu; cần tạo cờ nhị phân `is_missing_*` (cho `gpu_vram_gb`, `gpu_model_normalized`, `screen_width_px`) và giữ `"Missing"` như một hạng mục riêng cho `cosmetic_condition_group`.

### Insight 3: RAM, SSD và độ phân giải màn hình (`screen_megapixels`) là 3 trụ cột phần cứng dẫn dắt giá theo quy luật phi tuyến
- Ba biến số có tương quan Spearman cao nhất với `price_vnd` là **`ram_gb` (0,689)**, **`ssd_gb` (0,664)** và **`screen_megapixels` (0,642)** — cao vượt trội so với `screen_size_in` (0,234). Điều này chứng tỏ **chất lượng hiển thị (độ phân giải)** quyết định phân khúc giá mạnh hơn nhiều so với kích thước màn hình vật lý.
- Quan hệ giữa RAM và giá tăng gần theo **cấp số nhân**: trung vị giá ở các mức phổ biến là **8 GB → 11,99 triệu**, **16 GB → 25,00 triệu**, **32 GB → 50,29 triệu**, **64 GB → 118,24 triệu VNĐ** (gấp đôi RAM xấp xỉ gấp đôi giá). Ngược lại, `hdd_gb` có tương quan âm nhẹ (`-0,082`) vì ổ HDD chủ yếu chỉ còn xuất hiện ở laptop đời cũ giá rẻ.
- **Ý nghĩa cho Modeling:** Ưu tiên tạo đặc trưng `screen_megapixels` (và `has_hdd`, `has_discrete_gpu`), đồng thời ưu tiên các mô hình phi tuyến dạng cây (**LightGBM, CatBoost, XGBoost**) vốn xử lý tốt tương tác bậc cao và quy luật tăng theo bậc thang của phần cứng.

### Insight 4: Tồn đọng 260 dòng trùng lặp hoàn toàn và ~30 dòng lỗi logic/giá rõ rệt trong `train.csv`
- Dù dữ liệu đã qua vòng làm sạch trước khi chia tập, EDA trên `train.csv` phát hiện **260 bản ghi trùng lặp hoàn toàn** (2,19% tập train) — nếu không loại bỏ hoặc không dùng `GroupKFold`, cùng một bản ghi có thể rơi vào cả train-fold và val-fold gây rò rỉ trong Cross-Validation.
- Ngoài ra có **18 dòng máy `new` giá dưới 5 triệu VNĐ** (trong đó có máy mới SSD 2 TB giá 1,389 triệu, Lenovo mới RAM 32 GB giá 1 triệu), **10 dòng bị mất `cpu_model_normalized`**, **2 dòng màn hình 20 inch** và **1 dòng GPU tích hợp thuần túy có VRAM > 0**. Toàn bộ đã được lưu kèm lý do trong [train_anomalies.csv](../data/processed/train_anomalies.csv) để đội ngũ quyết định phương án lọc trước khi train chính thức.

---
