# Dự đoán giá laptop từ cấu hình và tình trạng máy

## Mục tiêu và phạm vi

Xây dựng hệ thống hồi quy dự đoán giá laptop dựa trên cấu hình và tình trạng máy do người dùng nhập. Web trả về giá ước tính, khoảng dự đoán và các đặc trưng ảnh hưởng nhiều nhất đến kết quả. Nhóm 4–5 người thực hiện trong 2 tháng, từ tự thu thập dữ liệu đến triển khai và đánh giá ứng dụng.

Phạm vi phiên bản đầu gồm laptop **mới** và **đã qua sử dụng** do các nhà bán lẻ tại Việt Nam chào bán. Biến mục tiêu `price_vnd` là giá bán công khai bằng VND tại thời điểm thu thập, áp dụng thống nhất cho toàn bộ nguồn và loại trừ giá trả góp, giá thu cũ đổi mới hoặc giá yêu cầu mã ưu đãi riêng. Với laptop cũ Thế Giới Di Động, mỗi dòng đại diện cho một chiếc, với giá và mô tả ngoại hình từ cùng trang chi tiết. Cùng cấu hình và tình trạng có thể có nhiều giá niêm yết, vì vậy kết quả là ước tính theo dữ liệu thị trường đã thu thập.

## Các trường nhập trên web

Người dùng chọn tình trạng máy trước, sau đó nhập cấu hình thực tế. Frontend và FastAPI dùng cùng tên trường, đơn vị và quy tắc kiểm tra. Kiểm tra độ đầy đủ của dữ liệu thu thập trước khi đưa các trường tùy chọn vào biểu mẫu và mô hình.

| Nhãn trên web | Trường API | Kiểu nhập | Bắt buộc | Ví dụ hoặc quy tắc |
| --- | --- | --- | --- | --- |
| Tình trạng máy | `condition_type` | Chọn một | Có | Mới (`new`), Đã qua sử dụng (`used`). |
| Hãng laptop | `brand` | Danh sách có tìm kiếm | Có | Lenovo, ASUS, Dell |
| Model CPU | `cpu_model` | Danh sách có tìm kiếm | Có | Intel Core i5-12450H, AMD Ryzen 5 7530U. Hiển thị mã CPU đầy đủ để phân biệt thế hệ và hậu tố. |
| Dung lượng RAM (GB) | `ram_gb` | Số nguyên dương hoặc danh sách | Có | 8, 16, 32 |
| Dung lượng SSD (GB) | `ssd_gb` | Số nguyên không âm | Có | 512. Nhập `0` khi máy không có SSD. |
| Dung lượng HDD (GB) | `hdd_gb` | Số nguyên không âm | Có | `0` khi máy không có HDD. Với máy có cả SSD và HDD, nhập dung lượng từng loại. |
| Model GPU | `gpu_model` | Danh sách có tìm kiếm | Có | NVIDIA GeForce RTX 4050 Laptop GPU, Intel UHD Graphics. Nếu có GPU rời, chọn GPU rời chính. |
| Kích thước màn hình (inch) | `screen_size_in` | Số thập phân dương | Có | 14, 15.6, 16 |
| Độ phân giải màn hình (pixel) | `screen_width_px`, `screen_height_px` | Một danh sách trên web, hai số nguyên dương trong API | Không | `1920 × 1080`. Gửi cả hai giá trị hoặc để trống cả hai. |
| Ngoại hình | `cosmetic_condition` | Chọn một | Không | Chỉ hiện cho máy đã qua sử dụng. Ví dụ Gần như mới, Xước nhẹ, Xước hoặc cấn rõ, Không rõ. CSV thô giữ mô tả ngoại hình nguyên văn trong `cosmetic_condition`. Quy đổi mô tả về các mức dùng trên biểu mẫu ở bước tiền xử lý. |

Khi chọn máy mới, web ẩn trường Ngoại hình và gửi `cosmetic_condition` dưới dạng `null`.

Backend kiểm tra `ssd_gb + hdd_gb > 0` trong phạm vi máy có SSD hoặc HDD. Với trường tùy chọn, trạng thái “Không rõ” được gửi dưới dạng `null` và xử lý bằng cùng pipeline đã dùng khi huấn luyện. Chỉ hiển thị trường tùy chọn nếu dữ liệu đủ để sử dụng. Danh sách hãng, CPU và GPU lấy từ danh mục đã chuẩn hóa của bộ dữ liệu. Khi gặp cấu hình ngoài phạm vi huấn luyện, giao diện hiển thị thông báo và hướng dẫn chọn giá trị được hỗ trợ. Mẫu huấn luyện dùng giá bán làm nhãn nên biểu mẫu không yêu cầu giá bán.

## Dữ liệu và huấn luyện

1. **Thu thập.** Tự thu thập tối thiểu 1.000 quan sát thực tế và ít nhất 5 đặc trưng có ý nghĩa từ các trang bán lẻ hoặc API công khai. Lưu mã thu thập tại `data/collection/`. Ghi URL nguồn, thời điểm thu thập và SKU nếu có để truy vết và nhận diện sản phẩm trùng. Đề bài không cho phép dùng bộ dữ liệu có sẵn từ Kaggle, UCI hoặc Hugging Face.
2. **Khám phá.** Tạo ít nhất 5 biểu đồ, chẳng hạn phân phối giá, boxplot giá theo hãng, scatter giá theo RAM, heatmap tương quan biến số và giá theo nhóm GPU. Rút ra ít nhất 3 nhận xét từ dữ liệu và giải thích ảnh hưởng của chúng đến lựa chọn đặc trưng hoặc thuật toán.
3. **Tiền xử lý.** Chuẩn hóa tên linh kiện, đơn vị và giá. Xử lý dữ liệu thiếu và ngoại lai, mã hóa biến danh mục, co giãn biến số khi thuật toán cần. Thử đặc trưng dẫn xuất như tổng dung lượng lưu trữ, số pixel và mật độ điểm ảnh. Lưu các bước biến đổi cùng mô hình trong pipeline để web chỉ cần gửi dữ liệu gốc. Fit các bước học từ dữ liệu trên phần train của từng lần chia.
4. **Huấn luyện và đánh giá.** Dùng `DummyRegressor` dự đoán giá trung vị làm baseline. So sánh Linear Regression, Random Forest và XGBoost hoặc LightGBM trên cùng phương pháp chia dữ liệu. Nếu có nhiều tin đăng cùng SKU hoặc biến thể phần cứng tương đương, chia theo nhóm sản phẩm để tránh rò rỉ. Nếu mục tiêu là dự đoán cho đợt thu thập sau, ưu tiên đánh giá theo thời gian. Ghi lý do chọn cách chia trong notebook và báo cáo. Dùng MAE và RMSE theo VND, với MAE làm chỉ số chính và RMSE để theo dõi các sai số lớn.
5. **Tinh chỉnh.** Dùng RandomizedSearchCV, GridSearchCV hoặc Optuna cho mô hình tiềm năng. Lập bảng MAE và RMSE trước và sau tinh chỉnh trên cùng tập đánh giá. Giữ tập test riêng đến khi chốt mô hình.
6. **Giải thích và phân tích sai số.** Dùng SHAP hoặc LIME để trình bày ảnh hưởng tổng thể của các đặc trưng và giải thích ít nhất một dự đoán trên tập test. Báo cáo MAE, RMSE và số quan sát theo `condition_type` để đánh giá riêng máy mới và máy đã qua sử dụng. Dùng residual plot và thống kê sai số theo phân khúc giá, hãng hoặc nhóm phần cứng để tìm các trường hợp mô hình thường dự đoán lệch. Ghi kết quả thực nghiệm trong notebook và báo cáo theo dạng bài báo khoa học.

## Triển khai và kết quả hiển thị

- **Backend FastAPI.** Nạp `best_model.joblib` chứa pipeline đã huấn luyện. `GET /health` báo API và mô hình đã sẵn sàng. `POST /predict` kiểm tra dữ liệu qua Pydantic rồi trả JSON gồm `prediction` (giá theo VND), `currency`, `confidence` (cận dưới, cận trên và mức bao phủ mục tiêu) và `top_features` (tên đặc trưng và chiều tác động lên giá).
- **Khoảng dự đoán.** Với bài toán hồi quy, đề xuất khoảng dự đoán có mức bao phủ mục tiêu 90%, hiệu chỉnh trên tập riêng ngoài tập huấn luyện và kiểm tra tỷ lệ bao phủ thực tế trên tập test. Hiển thị mức bao phủ mục tiêu cùng khoảng giá để người dùng hiểu chỉ số `confidence`.
- **Frontend.** Đề xuất dùng Streamlit cho biểu mẫu. Khi bấm **Dự đoán giá**, web gửi HTTP request đến FastAPI và hiển thị tình trạng máy đã chọn, giá bằng VND, khoảng dự đoán và các yếu tố làm giá tăng hoặc giảm theo mô hình. Hiển thị lỗi ngay cạnh trường sai và thông báo khi API chưa sẵn sàng. Đo thời gian từ lúc gửi biểu mẫu đến lúc hiện kết quả, với yêu cầu tối đa 10 giây.
