XÂY DỰNG HỆ THỐNG MACHINE LEARNING THỰC CHIẾN (END-TO-END ML PIPELINE)
Thời lượng: 2 tháng
Hình thức: Làm việc nhóm (4 – 5 học viên / nhóm)
Bộ công cụ bắt buộc: Python (Scikit-Learn, Pandas, NumPy, XGBoost/LightGBM), FastAPI (Backend REST API), Streamlit / Gradio / React (Frontend UI).
1. MỤC TIÊU ĐỒ ÁN (Learning Outcomes)
Vận hành trọn vẹn chuỗi giá trị ML thực tế (End-to-End Pipeline): Trải nghiệm thực tế từ thu thập dữ liệu thô, làm sạch, kỹ nghệ đặc trưng, huấn luyện nhiều thuật toán cho đến triển khai mô hình thành sản phẩm phần mềm.
Tư duy thực nghiệm & Khoa học Dữ liệu: Không chạy mô hình mù quáng; biết khám phá dữ liệu (EDA), phân tích phân phối, xử lý rò rỉ dữ liệu (Data Leakage) và biện luận phương pháp đánh giá mô hình phù hợp.
Kiến trúc phần mềm phân tầng (2-Tier Architecture): Tách bạch hoàn toàn giữa Backend API (FastAPI phục vụ suy luận mô hình) và Frontend UI (giao diện tương tác cho người dùng cuối).
Khả năng giải thích mô hình (Explainability) & Tư duy Nghiên cứu: Hiểu lý do mô hình đưa ra quyết định (SHAP / LIME), biết phân tích sai số (Error Analysis) và trình bày báo cáo theo chuẩn bài báo khoa học.
2. YÊU CẦU KỸ THUẬT CHI TIẾT
2.1. Thu Thập Dữ Liệu Thực Tế (Data Collection)
Quy định bắt buộc về Dữ liệu: BẮT BUỘC TỰ THU THẬP. Tuyệt đối KHÔNG sử dụng dataset có sẵn từ Kaggle, UCI Machine Learning Repository hay Hugging Face.
Phương pháp chấp nhận: Web Scraping (BeautifulSoup / Selenium / Playwright), gọi Public API, khảo sát biểu mẫu thực tế (Google Forms 
≥
1.000
≥1.000 phiếu) hoặc trích xuất từ cảm biến IoT / System Log.
Quy mô tối thiểu: Ít nhất 
1.000
1.000 quan sát (rows) và 
≥
5
≥5 đặc trưng (features) mang ý nghĩa nghiệp vụ. Mã nguồn thu thập phải lưu tại thư mục data/collection/.
2.2. Khám Phá Dữ Liệu (EDA - Exploratory Data Analysis)
Trực quan hóa đa chiều: Thực hiện tối thiểu 5 biểu đồ trực quan hóa đa dạng (Distribution, Heatmap tương quan, Boxplot, Scatter...).
Rút trích Insight: Kèm nhận xét rút ra ít nhất 3 insights quan trọng ảnh hưởng trực tiếp đến việc lựa chọn đặc trưng và thuật toán mô hình.
2.3. Tiền Xử Lý Dữ Liệu & Kỹ Nghệ Đặc Trưng (Preprocessing & Feature Engineering)
Làm sạch dữ liệu: Xử lý triệt để giá trị khuyết thiếu (missing values), phát hiện và xử lý ngoại lai (outliers), mã hóa biến danh mục (encoding) và co giãn biến số (scaling).
Tạo đặc trưng mới: Tạo thêm ít nhất các đặc trưng mới dựa trên domain knowledge hoặc tương tác giữa các biến có sẵn.
Chống rò rỉ dữ liệu (No Data Leakage): Tuyệt đối tuân thủ nguyên tắc không rò rỉ thông tin từ tập test vào tập train
2.4. Thử Nghiệm & Huấn Luyện Đa Mô Hình (Model Training & Baseline)
Baseline đối chứng: Xây dựng mô hình Baseline đơn giản làm chuẩn so sánh.
Thử nghiệm đa thuật toán: Thử nghiệm và so sánh có hệ thống ít nhất 3 thuật toán ML khác nhau đã học (ví dụ: Linear/Logistic Regression, Random Forest, XGBoost / LightGBM, SVM...).
2.5. Phương Pháp Đánh Giá Có Biện Luận (Model Evaluation)
Lựa chọn phương pháp phù hợp: Không bắt buộc cứng nhắc dùng Cross-Validation. Nhóm tự phân tích đặc tính dữ liệu (cỡ mẫu, mức độ mất cân bằng nhãn, tính chuỗi thời gian) để chọn phương pháp phù hợp, giải thích lý do lựa chọn phương pháp đánh giá trong cả Notebook và Báo cáo.
Lựa chọn Metric đánh giá: Lựa chọn hệ metric đánh giá phản ánh đúng bản chất bài toán (F1-Score, PR-AUC, ROC-AUC, RMSE, MAE...).
2.6. Tinh Chỉnh Siêu Tham Số (Hyperparameter Tuning)
Tối ưu hóa mô hình tốt nhất: Áp dụng GridSearchCV, RandomizedSearchCV hoặc Optuna cho mô hình tiềm năng nhất.
Đối sánh kết quả: Lập bảng đối sánh định lượng các chỉ số đánh giá trước và sau khi tinh chỉnh siêu tham số.
2.7. Giải Thích Mô Hình & Phân Tích Sai Số (Explainability & Error Analysis)
Ứng dụng XAI (SHAP / LIME):
Toàn cục (Global): Đồ thị mức độ quan trọng tổng thể của các đặc trưng (Feature Importance / Summary Plot).
Cục bộ (Local): Giải thích cụ thể nguyên nhân mô hình đưa ra dự báo cho ít nhất 1 quan sát thử nghiệm (Force Plot / Waterfall Plot).
Phân tích sai số (Error Analysis): Sử dụng ma trận nhầm lẫn (Confusion Matrix) hoặc Residual Plot để chỉ ra các trường hợp mô hình thường xuyên đoán sai và nguyên nhân.
2.8. Triển Khai Kiến Trúc 2 Lớp (FastAPI Backend + Frontend UI)
Ứng dụng bắt buộc triển khai theo mô hình 2 tầng tách biệt:

Tầng 1 — Backend API (FastAPI):
Nạp file mô hình đã tuần tự hóa (best_model.joblib).
Endpoint GET /health: Kiểm tra trạng thái hoạt động của server và mô hình.
Endpoint POST /predict: Tiếp nhận dữ liệu đầu vào chuẩn hóa qua Pydantic schema, trả về kết quả dự đoán (prediction), độ tin cậy (confidence/probability) và top features đóng góp dưới định dạng JSON.
Tầng 2 — Giao diện Người dùng (Frontend):
Xây dựng giao diện web bằng Streamlit, Gradio, React, Next.js hoặc Django.
Giao diện gửi HTTP request đến Backend API; cho phép người dùng nhập dữ liệu mẫu và nhận kết quả trực quan trên màn hình trong vòng 
≤
10
≤10 giây.