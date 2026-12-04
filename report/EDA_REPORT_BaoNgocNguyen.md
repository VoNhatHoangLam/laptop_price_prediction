# Báo cáo quy trình EDA – Dữ liệu giá laptop

> Phạm vi: **chỉ tập `train.csv`** (11.877 mẫu × 16 cột). `valid.csv` và `test.csv` không được mở trong toàn bộ quá trình, nhằm tránh rò rỉ dữ liệu (data leakage).
> Biến mục tiêu: `price_vnd` (giá, đồng).

## 1. Sản phẩm bàn giao

| File | Nội dung |
|---|---|
| `eda_laptop_BaoNgocNguyen.ipynb` | Notebook EDA đã chạy sẵn, có giải thích từng bước |
| `anomalies_BaoNgocNguyen.csv` | Các mẫu bất thường, có cột `note` (giải thích) và `suggested_action` (đề xuất xử lý) |
| `figures/*.png` | 9 biểu đồ (cũng được nhúng trong notebook) |
| `EDA_REPORT_BaoNgocNguyen.md` | Báo cáo này |

Cách chạy lại: đặt `train.csv` cùng thư mục với notebook (hoặc ở `../`, `data/`, `../data/`), rồi chạy toàn bộ notebook. Thư viện cần: `pandas`, `numpy`, `matplotlib`, `seaborn`.

## 2. Quy trình đã thực hiện

1. **Tổng quan dữ liệu:** kiểm tra kích thước, kiểu dữ liệu, số giá trị khác nhau, thống kê mô tả.
2. **Giá trị thiếu:** đo tỉ lệ thiếu theo cột và theo nhóm máy mới / máy cũ để xem thiếu có ngẫu nhiên không.
3. **Phát hiện bất thường:** áp dụng 12 luật kiểm tra (xem mục 4); mỗi dòng vi phạm được ghi vào `anomalies_BaoNgocNguyen.csv` kèm ghi chú riêng.
4. **Biến mục tiêu:** xem phân phối giá trên thang gốc và thang log10, đo độ lệch.
5. **Phân phối đặc trưng:** RAM, SSD, kích thước màn hình, hãng.
6. **Quan hệ với giá:** theo tình trạng máy và ngoại hình, RAM, SSD, hãng (đã tách new/used), loại GPU, ma trận tương quan Spearman.
7. **Rút ra insights và đề xuất tiền xử lý.**

Mọi ngưỡng (trung vị, tứ phân vị…) đều tính từ train; khi sang bước mô hình hóa nên lưu lại và áp dụng nguyên xi cho valid/test.

## 3. Tổng quan dữ liệu

- 11.877 dòng, 16 cột; máy mới 7.282 (61,3%), máy cũ 4.595 (38,7%).
- Giá: trung vị 22,6 triệu, trung bình 28,0 triệu, nhỏ nhất 1 triệu, lớn nhất 270 triệu. Độ lệch (skewness) 2,84 trên giá gốc, giảm còn −0,56 sau khi lấy log10.
- Có 260 dòng trùng hoàn toàn (cả 16 cột).
- Cột chữ chưa chuẩn hóa: `cpu_model` ~1.900 giá trị khác nhau, `gpu_model` ~1.200.

## 4. Bất thường đã ghi nhận (`anomalies_BaoNgocNguyen.csv`)

Tổng cộng 1.629 cảnh báo trên 1.508 dòng duy nhất (12,7% train). Một dòng có thể dính nhiều luật.

| Loại (`anomaly_type`) | Số dòng | Ý nghĩa |
|---|---:|---|
| `cpu_parse_error` | 747 | CPU bắt đầu bằng ":", thiếu tên hãng, lẫn chữ "Đề xuất", hoặc mất sau chuẩn hóa |
| `gpu_parse_error` | 433 | Cột GPU ghi số nhân của chip Apple, hoặc tên không tồn tại (RTX 6144, GTX 30xx, RTX 1650) |
| `duplicate_row` | 260 | Trùng hoàn toàn; chưa chắc là lỗi vì không có id/link |
| `sparse_row` | 50 | Thiếu ≥ 4/5 trường cấu hình cốt lõi |
| `price_extreme_high` | 47 | Giá cao hơn ngưỡng 2×IQR của nhóm; phần lớn là máy RAM 64–128GB nên có thể hợp lệ |
| `ssd_nonstandard` | 34 | Dung lượng SSD lẻ (vd 264, 528, 1040GB) |
| `new_price_too_low` | 15 | Máy mới < 5 triệu nhưng cấu hình cao: nghi giá trả góp/trả trước |
| `ram_rare_value` | 15 | RAM 2, 6, 20GB |
| `price_placeholder` | 14 | Giá đúng 1.000.000đ |
| `brand_label_issue` | 6 | `brand` = "intel" hoặc "Hãng khác" |
| `hdd_likely_ssd` | 5 | HDD 512/1280GB: nghi SSD bị ghi nhầm cột |
| `screen_size_odd` | 3 | Màn hình 10" hoặc 20" |

Cần phân biệt rõ: nhóm **lỗi dữ liệu** (placeholder, giá quá thấp, cột parse lỗi, `hdd_likely_ssd`, nhãn hãng) nên sửa hoặc loại; nhóm **giá trị cực đoan có thể đúng** (`price_extreme_high`) nên giữ lại.

## 5. Biểu đồ

| # | File | Nội dung |
|---|---|---|
| 1 | `01_missing_values.png` | Tỉ lệ thiếu theo cột và theo new/used |
| 2 | `02_price_distribution.png` | Phân phối giá, thang gốc và thang log |
| 3 | `03_feature_distributions.png` | Phân phối RAM, SSD, kích thước màn hình |
| 4 | `04_brand_counts.png` | Số mẫu theo hãng, chia new/used |
| 5 | `05_price_by_condition.png` | Giá theo tình trạng và theo ngoại hình |
| 6 | `06_ram_ssd_vs_price.png` | Giá theo RAM và theo SSD |
| 7 | `07_brand_median_by_condition.png` | Giá trung vị theo hãng, đã tách new/used |
| 8 | `08_price_by_gpu_type.png` | Giá theo loại GPU |
| 9 | `09_spearman_correlation.png` | Ma trận tương quan Spearman |

## 6. Insights quan trọng

**Insight 1 – Tình trạng máy là yếu tố phân tách giá mạnh nhất.**
Trung vị giá máy mới 29,5 triệu so với 11,4 triệu của máy cũ (gấp 2,6 lần). Khi giữ nguyên RAM, khoảng cách vẫn còn: RAM 8GB gấp 2,5 lần, RAM 16GB gấp 1,9 lần. Hệ quả cho mô hình: `condition_type` là đặc trưng chính, nên báo cáo sai số riêng cho hai nhóm.

**Insight 2 – RAM và SSD giải thích giá tốt nhất, HDD gần như không liên quan.**
Tương quan Spearman với log giá: RAM 0,69; SSD 0,66; độ rộng màn hình 0,48; VRAM 0,31; HDD −0,08. Ở máy mới, mỗi lần gấp đôi RAM, giá trung vị tăng 1,5× (8→16GB), 1,9× (16→32GB), 2,2× (32→64GB): quan hệ có dạng nhân, nên huấn luyện trên log giá hoặc dùng mô hình cây.

**Insight 3 – So sánh giá giữa các hãng phải tách new/used.**
Nếu gộp chung, Dell có trung vị chỉ 14,4 triệu vì 61% mẫu Dell là máy cũ; riêng máy mới, trung vị Dell là 24,9 triệu. Ở máy mới, thứ hạng trung vị: Apple 50,9; Gigabyte 36,0; MSI 34,5; Lenovo 32,9; ASUS 28,0; Acer 28,0; HP 27,7; Dell 24,9 (triệu đồng).

**Insight 4 – Dữ liệu thiếu không ngẫu nhiên và nhiều cột chữ bị lỗi chuẩn hóa.**
Trong các dòng thiếu `gpu_model`, 78% là máy cũ; thiếu `gpu_vram_gb`: 68%; thiếu độ phân giải màn hình: 75% (trong khi máy cũ chỉ chiếm 39% train). Riêng `ssd_gb` thiếu đều ở hai nhóm. Khoảng 1.180 dòng có CPU/GPU chưa chuẩn hóa đúng. Vì vậy không nên điền khuyết bằng trung bình toàn cục.

## 7. Đề xuất cho bước tiền xử lý

1. Dùng `log10(price_vnd)` làm mục tiêu; đánh giá lại trên thang tiền thật.
2. Thống nhất chính sách xử lý 260 dòng trùng; áp dụng cùng chính sách cho valid/test.
3. Sửa hoặc loại các lỗi rõ ràng: giá 1.000.000đ, máy mới giá quá thấp, HDD nghi là SSD, `brand` = "intel".
4. Chuẩn hóa CPU/GPU: tách hãng – dòng – mã; loại ký tự lạ; tách số nhân của chip Apple thành đặc trưng riêng.
5. Với giá trị thiếu: thêm cờ `*_is_missing`, điền theo nhóm (new/used, hãng) bằng thống kê học trên train.
6. Đặc trưng nên thử: `is_new`, `cosmetic_condition_group`, tổng dung lượng lưu trữ, PPI màn hình, loại GPU, tương tác `brand × condition_type`.

## 8. Hạn chế cần lưu ý

- Các luật phát hiện bất thường là **heuristic** (ngưỡng IQR, danh sách dung lượng "phổ biến", từ khóa CPU/GPU); nên rà soát thủ công một mẫu trước khi xóa hàng loạt.
- Dòng trùng có thể là hai tin đăng khác nhau vì dữ liệu không có id/link.
- Cách gom loại GPU ở biểu đồ 8 là thô (dựa từ khóa), chỉ để xem xu hướng.
- Nhóm máy cũ có `cosmetic_condition_group` không đơn điệu theo giá (scratched > like_new > dented) do khác nhau về cấu hình; không nên diễn giải như quan hệ nhân quả.
- Kết luận chỉ phản ánh tập train; cần kiểm tra lại khi đánh giá trên valid/test mà không dùng chúng để điều chỉnh quy trình EDA.
