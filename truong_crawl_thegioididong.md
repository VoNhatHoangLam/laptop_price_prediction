# Trường dữ liệu cần crawl từ Thế Giới Di Động

Quy tắc dưới đây áp dụng cho cả 8 nhà bán lẻ. Dự đoán **giá bán công khai của laptop mới và đã qua sử dụng** từ cấu hình và tình trạng máy. Bảng dùng nhãn Thế Giới Di Động để minh họa cách lấy dữ liệu.

| Trường | Vai trò | Nơi lấy và cách lưu |
| --- | --- | --- |
| `price_vnd` | Nhãn dự đoán | Giá bán công khai, lưu số nguyên VND. Với máy cũ Thế Giới Di Động, lấy giá hiện tại trên trang chi tiết của từng chiếc. Dùng cùng một địa phương khi thu thập. |
| `brand` | Đầu vào | Hãng từ tên sản phẩm hoặc đường dẫn danh mục, ví dụ `ASUS`. |
| `cpu_model` | Đầu vào | Bộ xử lý → Công nghệ CPU. Giữ đầy đủ mã và hậu tố, ví dụ `Intel Core 5 210H`. |
| `ram_gb` | Đầu vào | Bộ nhớ RAM, Ổ cứng → RAM. Lưu dung lượng lắp sẵn theo GB. |
| `ssd_gb`, `hdd_gb` | Đầu vào | Bộ nhớ RAM, Ổ cứng → Ổ cứng. Tách dung lượng lắp sẵn theo loại ổ, tính bằng GB. |
| `gpu_model` | Đầu vào | Đồ họa → Card màn hình. Chọn GPU rời chính nếu máy có cả GPU rời và tích hợp. |
| `screen_size_in` | Đầu vào | Màn hình → Kích thước màn hình, tính bằng inch. |
| `screen_width_px`, `screen_height_px` | Đầu vào tùy chọn | Màn hình → Độ phân giải. Tách chiều ngang và chiều dọc theo pixel. |
| `condition_type` | Đầu vào bắt buộc | Chuẩn hóa nhãn của tin bán hoặc bộ lọc danh mục thành `new` cho máy mới, `used` cho máy đã qua sử dụng. |
| `cosmetic_condition` | Đầu vào tùy chọn | Lưu nguyên văn phần mô tả sau nhãn **Tình trạng sản phẩm** trên cùng trang chi tiết với giá của chiếc máy cũ. Để trống với máy mới hoặc khi nguồn thiếu mô tả. |

Bắt buộc có `price_vnd`, `brand` và `condition_type`. Với laptop cũ Thế Giới Di Động, dùng bộ lọc **Đã sử dụng** để tìm các mẫu, sau đó mở từng chiếc. Lưu một dòng cho mỗi chiếc theo mã `oldid` trong checkpoint. GPU tích hợp hợp lệ khi xác định được model.

`cpu_model`, `gpu_model`, `ram_gb`, `ssd_gb`, `hdd_gb`, `screen_size_in`, `screen_width_px` và `screen_height_px` có thể thiếu. Nếu không xác định được độ phân giải, để trống cả hai chiều. Lưu dữ liệu thiếu thành `null` trong checkpoint và ô trống trong CSV. Chỉ ghi `0` cho SSD hoặc HDD khi xác định máy không có loại ổ đó. Với giá bán, bỏ qua giá trả góp, thu cũ và ưu đãi yêu cầu điều kiện riêng.

Nguồn đối chiếu. [Danh mục laptop](https://www.thegioididong.com/laptop), [ASUS Vivobook S14](https://www.thegioididong.com/laptop/asus-vivobook-s14-s3407va-core-5-210h-ly146w), [ASUS TUF Gaming A15](https://www.thegioididong.com/laptop/asus-tuf-gaming-a15-fa506ncg-r7-155-hn396w).
