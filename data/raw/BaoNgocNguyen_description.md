# Báo cáo dữ liệu laptop

## 1. Tổng quan dữ liệu

- Nguồn dữ liệu: 2 nguồn — chotot (4.181), philong (207)
- Số bản ghi hợp lệ & không trùng lặp: 4.388

## 2. Phân bố theo tình trạng máy (condition_type)

| condition_type | Số lượng | Tỷ lệ |
| --- | --- | --- |
| new (máy mới) | 360 | 8,20% |
| used (máy đã qua sử dụng) | 4.028 | 91,80% |
| **Tổng cộng** | **4.388** | **100,00%** |

## 3. Thống kê giá trị bị thiếu (null / rỗng) theo từng cột

| Cột | Nhóm cột | Số ô thiếu | Tỷ lệ thiếu | Ghi chú |
| --- | --- | --- | --- | --- |
| `price_vnd` | Nhãn dự đoán | 0 | 0,00% | Trường bắt buộc |
| `brand` | Đầu vào | 0 | 0,00% | Trường bắt buộc |
| `cpu_model` | Đầu vào | 134 | 3,05% |  |
| `ram_gb` | Đầu vào | 55 | 1,25% |  |
| `ssd_gb` | Đầu vào | 302 | 6,88% |  |
| `hdd_gb` | Đầu vào | 427 | 9,73% |  |
| `gpu_model` | Đầu vào | 3.419 | 77,92% |  |
| `screen_size_in` | Đầu vào | 1.098 | 25,02% |  |
| `screen_width_px` | Đầu vào tùy chọn | 2.324 | 52,96% |  |
| `screen_height_px` | Đầu vào tùy chọn | 2.324 | 52,96% |  |
| `condition_type` | Đầu vào bắt buộc | 0 | 0,00% | Trường bắt buộc |
| `cosmetic_condition` | Đầu vào tùy chọn | 4.388 | 100,00% | Để trống với 360 máy new; 4.028 máy used thiếu mô tả |