# Báo Cáo Khám Phá và Phân Tích Dữ Liệu (EDA) - Dự Đoán Giá Laptop

- **Người thực hiện:** Phan Ngọc
- **Nhánh GitHub:** `PhanNgoc_EDA`
- **Tập dữ liệu phân tích:** `data/processed/dataset/train.csv` 
- **Quy mô tập huấn luyện (`train`):** 11.877 dòng

---

## 1. Quy Trình Thực Hiện

1. **Kiểm tra cấu trúc & chất lượng dữ liệu (`train.csv`):**
   - Thống kê kích thước, kiểu dữ liệu, tỷ lệ giá trị khuyết thiếu (*missing values*) và phân phối phân vị (1%, 5%, 25%, 50%, 75%, 95%, 99%) của toàn bộ các biến số và biến phân loại.
2. **Phát hiện và trích xuất dữ liệu bất thường (*anomalies / outliers*):**
   - Xây dựng bộ quy tắc kiểm tra chéo giữa giá bán (`price_vnd`), cấu hình phần cứng (`ram_gb`, `ssd_gb`, `hdd_gb`), thông số màn hình (`screen_width_px`, `screen_height_px`) và tình trạng máy (`condition_type`, `cosmetic_condition_group`).
   - Xuất toàn bộ các mẫu nghi vấn ra tệp `data/processed/train_anomalies_PhanNgoc.csv` kèm cột `note` ghi chú chi tiết nguyên nhân bất thường của từng dòng.
3. **Trực quan hóa dữ liệu (*Data Visualization*):**
   - Xây dựng 5 biểu đồ phân tích đơn biến, đa biến và tương quan để tìm quy luật định giá laptop trên thị trường.

---

## 2. Kết Quả Trực Quan Hóa (5 Biểu Đồ)

### Biểu đồ 1: Phân phối biến mục tiêu `price_vnd` (Gốc vs Log-transform)
![Phân phối giá laptop](figures_PhanNgoc/fig1_price_distribution.png)
- **Nhận xét:** Phân phối giá gốc lệch phải rất mạnh với đuôi dài kéo tới 270 triệu VND. Sau khi áp dụng biến đổi `log1p(price_vnd)`, phân phối tiệm cận dạng chuẩn (*normal distribution*), giúp ổn định phương sai cho các mô hình hồi quy.

### Biểu đồ 2: Phân phối giá theo tình trạng máy và nhóm ngoại hình
![Giá theo tình trạng ngoại hình](figures_PhanNgoc/fig2_price_by_condition.png)
- **Nhận xét:** Nhóm máy mới (`new`) có mức giá trung vị và khoảng tứ phân vị (*IQR*) cao hơn rõ rệt so với nhóm máy cũ (`like_new`, `scratched`, `dented`, `unknown`).

### Biểu đồ 3: Phân khúc giá của Top 10 thương hiệu phổ biến nhất
![Giá theo Top 10 thương hiệu](figures_PhanNgoc/fig3_price_by_top10_brands.png)
- **Nhận xét:** Apple (MacBook) chiếm phân khúc giá cao vượt trội so với phần còn lại của thị trường. Các hãng phổ thông như ASUS, Lenovo, Dell, HP, Acer có dải giá trải rộng từ phân khúc văn phòng giá rẻ đến gaming/workstation cao cấp.

### Biểu đồ 4: Ma trận tương quan giữa các thông số kỹ thuật và giá bán
![Ma trận tương quan](figures_PhanNgoc/fig4_correlation_heatmap.png)
- **Nhận xét:** Dung lượng RAM (`ram_gb`), dung lượng SSD (`ssd_gb`), VRAM card đồ họa (`gpu_vram_gb`) và độ phân giải màn hình (`screen_width_px`, `screen_height_px`) có tương quan thuận mạnh nhất với `price_vnd`, trong khi `hdd_gb` gần như không có tương quan.

### Biểu đồ 5: Tác động kết hợp của dung lượng RAM và tình trạng máy đến giá bán
![Tương tác RAM và tình trạng máy](figures_PhanNgoc/fig5_ram_condition_interaction.png)
- **Nhận xét:** Giá trung vị tăng theo cấp số nhân khi nâng cấp dung lượng RAM từ 8GB lên 16GB, 32GB và 64GB; đồng thời biên độ chênh lệch giá giữa máy mới (`new`) và máy cũ (`used`) ngày càng nới rộng ở các mức RAM cao.

---

## 3. Các Insights Quan Trọng Cho Giai Đoạn Tiền Xử Lý & Huấn Luyện Mô Hình

1. **Insight 1 — Biến mục tiêu lệch phải mạnh (Right-skewed):**
   - Giá trung bình của tập `train` là **27,96 triệu VND** nhưng trung vị (*median*) chỉ đạt **22,59 triệu VND**, trong khi 1% mẫu cao nhất nằm trong khoảng **126,7 – 270 triệu VND**.
   - **Đề xuất xử lý:** Sử dụng biến đổi logarit `np.log1p(price_vnd)` làm biến mục tiêu khi huấn luyện mô hình để giảm tác động của các điểm ngoại lai giá siêu cao và cải thiện độ chính xác tương đối.

2. **Insight 2 — Dữ liệu khuyết thiếu mang tính cấu trúc (Structural Missingness):**
   - `gpu_vram_gb` (thiếu 4.571 dòng) và `gpu_model` (thiếu 2.935 dòng) chủ yếu thuộc nhóm laptop văn phòng dùng card đồ họa tích hợp (*onboard GPU*) nên không ghi thông số VRAM rời.
   - `cosmetic_condition_group` (thiếu 3.318 dòng) nằm hoàn toàn ở nhóm máy cũ (`used`) không có mô tả chi tiết ngoại hình (trong khi 100% máy `new` đều có nhãn `new`).
   - **Đề xuất xử lý:** Không loại bỏ các dòng thiếu dữ liệu này; thay vào đó điền giá trị `0` cho `gpu_vram_gb` (không có VRAM rời) và gán nhãn `'unknown'` cho `cosmetic_condition_group`.

3. **Insight 3 — Tác động tương tác phi tuyến giữa cấu hình phần cứng và tình trạng máy:**
   - Tỷ lệ máy `new` chiếm **61,3%** (7.282 mẫu) và `used` chiếm **38,7%** (4.595 mẫu). Biến `condition_type` đóng vai trò như một hệ số chiết khấu khấu hao: cùng một mức cấu hình RAM/SSD cao, máy `new` có mức tăng giá dốc hơn đáng kể so với máy `used`.
   - **Đề xuất xử lý:** Giữ đặc trưng tương tác giữa `condition_type` và các thông số phần cứng chính (`ram_gb`, `ssd_gb`, `gpu_vram_gb`), ưu tiên các mô hình phi tuyến như LightGBM, XGBoost hoặc CatBoost.

4. **Insight 4 — Sự thoái trào của ổ cứng HDD trên thị trường laptop:**
   - Hơn 99% mẫu trong tập `train` có `hdd_gb = 0` (từ phân vị 1% đến 99% đều bằng 0).
   - **Đề xuất xử lý:** Tạo đặc trưng mới `total_storage_gb = ssd_gb + hdd_gb` kết hợp cờ nhị phân `has_hdd` thay vì sử dụng trực tiếp cột `hdd_gb` thưa thớt.

---

## 4. Danh Mục Tệp Sản Phẩm Bàn Giao

- **Notebook phân tích:** `notebooks/PhanNgoc_EDA.ipynb`
- **Tệp dữ liệu bất thường kèm ghi chú:** `data/processed/train_anomalies_PhanNgoc.csv`
- **Thư mục hình ảnh trực quan hóa:** `report/figures_PhanNgoc/` (5 biểu đồ độ phân giải cao)
- **Báo cáo tổng kết quy trình:** `report/PhanNgoc_EDA_report.md`