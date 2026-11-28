# Báo cáo làm sạch dữ liệu laptop

Quy trình bắt đầu với **17.064 dòng và 12 cột** trong [laptops.csv](../data/processed/laptops.csv). Sau khi làm sạch và chuẩn hóa, [laptops_normalized.csv](../data/processed/laptops_normalized.csv) có **16.971 dòng và 15 cột**.

## 1. Kiểm tra cấu trúc và chuẩn hóa định dạng

- Kiểm tra tên cột, số trường trên từng dòng và ba trường bắt buộc. `price_vnd` phải là số nguyên dương, `brand` phải có giá trị và `condition_type` phải là `new` hoặc `used`.
- Chuẩn hóa Unicode và khoảng trắng cho tên hãng, CPU và GPU. Gộp cách viết tên hãng chỉ khác hoa thường, chẳng hạn `Lenovo` và `LENOVO`. Chuyển tình trạng máy về chữ thường và thống nhất cách ghi các cột số.
- Kiểm tra dòng trùng trên cả 12 cột sau khi chuẩn hóa định dạng. Kết quả có **0 dòng trùng hoàn toàn**.

## 2. Loại sản phẩm ngoài phạm vi và xử lý thông số sai

- Đối chiếu dữ liệu thu thập và loại **21 dòng** được xác nhận là iMac hoặc Apple Studio Display. Còn lại **17.043 dòng** sau lần làm sạch đầu tiên.
- Đặt **8 kích thước màn hình dưới 10 inch**, **3 giá trị RAM 512 GB** và **1 giá trị SSD 512.000 GB** thành thiếu vì chưa xác minh được giá trị đúng.
- Kiểm tra tính hợp lệ của các cột số tùy chọn. Nếu một chiều độ phân giải thiếu hoặc sai, đặt cả chiều ngang và chiều dọc thành thiếu. Xuất các ô thiếu dưới dạng `NaN`.

Các dòng bị loại, thông số đã sửa và lý do được ghi trong [nhật ký làm sạch](../data/processed/laptops_cleaning_audit.csv).

## 3. Xử lý dung lượng SSD và HDD

Xử lý theo cặp sau khi kiểm tra từng giá trị dung lượng.

| SSD và HDD trước khi xử lý | Kết quả |
| --- | --- |
| Một ổ có dung lượng dương, ổ kia bị thiếu | Giữ dung lượng đã biết và điền `0` cho ổ còn lại |
| Cả hai cột có giá trị và ít nhất một giá trị dương | Giữ cả hai giá trị |
| Cả hai cột chỉ có `0` hoặc giá trị thiếu | Ghi `NaN` ở cả hai cột |

Ví dụ, `512,NaN` thành `512,0`, còn `NaN,0` và `0,0` đều thành `NaN,NaN`.

## 4. Loại 72 dòng có giá trị khác thường

Sau khi rà soát [báo cáo bất thường](laptops_data_quality_review.md), loại thêm các dòng sau khỏi [laptops_cleaned.csv](../data/processed/laptops_cleaned.csv).

| Nhóm bị loại | Số dòng |
| --- | ---: |
| Máy cũ có giá dưới 1.000.000 đồng | 65 |
| Máy MSI ghi SSD từ 10.240 đến 12.000 GB | 4 |
| Ba dòng có giá cao nhất, từ 281.990.000 đến 396.990.000 đồng | 3 |
| **Tổng** | **72** |

File còn **16.971 dòng**. Bước lọc này được áp dụng trực tiếp vào CSV sau lần chạy script làm sạch đầu tiên. Chạy lại script đó sẽ tạo lại bản **17.043 dòng**, vì vậy cần áp dụng lại bước lọc để tái tạo bản **16.971 dòng**.

## 5. Chuẩn hóa CPU, GPU và tình trạng ngoại hình

Từ bản 16.971 dòng, tạo CSV mới và bổ sung ba cột sau.

| Cột bổ sung | Cách xử lý |
| --- | --- |
| `cpu_model_normalized` | Thống nhất cách viết tên và mã CPU, giữ các hậu tố phân biệt phiên bản như `H`, `HX` và `Max`. Ví dụ, `AMD Ryzen 7 - 7735HS` thành `AMD Ryzen 7 7735HS`. Số giá trị khác nhau giảm từ **2.389** xuống **1.271**, không tính `NaN`. |
| `gpu_model_normalized` | Thống nhất tên và mã GPU, giữ các biến thể như `Ti` và `SUPER`. Ví dụ, `NVIDIA GeForce RTX 3050 6GB GDDR6` thành `NVIDIA GeForce RTX 3050`. Số giá trị khác nhau giảm từ **1.539** xuống **727**, không tính `NaN`. |
| `cosmetic_condition_group` | Gán `new` cho máy mới. Với máy cũ, phân theo mô tả ngoại hình thành `dented` (cấn móp), `scratched` (trầy xước) hoặc `like_new` (như mới). Khi một máy có cả vết cấn móp và trầy xước, ưu tiên `dented`. |

Trong cột nhóm ngoại hình, có **10.403** dòng `new`, **1.048** dòng `scratched`, **379** dòng `dented`, **375** dòng `like_new` và **4.766** dòng `NaN`. Trong số các dòng `NaN`, **4.545** dòng máy cũ vốn thiếu mô tả và **221** dòng có mô tả chưa đủ rõ. Với 221 dòng này, cả `cosmetic_condition` và `cosmetic_condition_group` đều được đặt thành `NaN` trong CSV mới. Mô tả ban đầu vẫn có trong [nhật ký chuẩn hóa](../data/processed/laptops_normalization_audit.csv).
