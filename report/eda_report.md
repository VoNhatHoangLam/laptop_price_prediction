# Báo cáo EDA trên tập train: dự đoán giá laptop

Notebook: `notebooks/eda_train.ipynb` | Dữ liệu: `data/processed/dataset/train.csv` (11.877 dòng, 16 cột) | Bất thường: `data/processed/train_anomalies.csv` | Biểu đồ: `report/figures/`

Biến mục tiêu là `price_vnd`. Báo cáo này không chỉ ghi kết quả mà còn giải thích **vì sao** làm từng bước và **kết quả đó cho biết điều gì**, để người đọc kiểm tra được từng kết luận.

---

## 1. Nguyên tắc: chỉ làm trên train, và vì sao

Toàn bộ phân tích chỉ đọc `train.csv`. Notebook không nạp `valid.csv` và `test.csv` ở bất kỳ bước nào.

Lý do nằm ở bản chất của việc đánh giá mô hình. Valid dùng để chọn tham số, test dùng làm bài kiểm tra cuối, nên cả hai phải đóng vai "dữ liệu mô hình chưa từng thấy".
Nếu trong EDA mình nhìn vào valid/test để quyết định cách xử lý outlier, cách điền giá trị thiếu hay chọn đặc trưng nào, thì thông tin của hai tập đó đã ảnh hưởng đến quy trình xử lý,
và điểm số trên chúng sẽ đẹp hơn thực tế (data leakage). Vì vậy mọi thống kê dùng để *ra quyết định* (trung vị, tứ phân vị, ngưỡng, tỉ lệ thiếu) đều tính từ train.
Khi sang bước mô hình hóa, các giá trị này được lưu lại (fit trên train) rồi áp dụng nguyên xi (transform) cho valid/test.

---

## 2. Quy trình đã làm và lý do của từng bước

| Bước | Làm gì | Vì sao làm bước này |
|---|---|---|
| 1. Tổng quan | Kích thước, kiểu dữ liệu, số giá trị khác nhau, thống kê mô tả, dòng trùng, skewness | Biết dữ liệu trông thế nào trước khi vẽ; cột có quá nhiều giá trị khác nhau (CPU, GPU) báo hiệu chữ chưa chuẩn hóa |
| 2. Giá trị thiếu | Tỉ lệ thiếu theo cột và theo new/used; so giá trung vị giữa nhóm có và nhóm thiếu | Để biết thiếu có ngẫu nhiên không. Nếu không ngẫu nhiên thì "bị thiếu" mang thông tin về giá và cách điền khuyết phải khác |
| 3. Bất thường | 22 luật kiểm tra (cấu hình, văn bản, trùng lặp, giá theo cấu hình và phân khúc CPU), chia 3 mức `error` / `mild` / `watch`, lưu CSV | Không phải dòng nào lạ cũng là dòng sai; tách mức để quyết định xử lý đúng |
| 4. Biến mục tiêu | Histogram giá gốc và `log1p(giá)`, skewness | Chọn phép biến đổi giúp mô hình học sai số đều hơn |
| 5. Đặc trưng | Phân phối RAM, SSD, màn hình; số máy new/used theo hãng | Hiểu cơ cấu dữ liệu, phát hiện nhiễu khi so sánh giữa các hãng |
| 6. Quan hệ với giá | Giá theo tình trạng, RAM, SSD, hãng (đã tách new/used), loại GPU, phân khúc/thế hệ/công suất CPU, tương quan, vị trí các điểm bất thường | Tìm yếu tố quyết định giá và kiểm chứng từng giả thuyết |
| 7. Insights và tiền xử lý | Tổng hợp thành 6 phát hiện có số liệu | Chuyển kết quả EDA thành quyết định cho bước mô hình hóa |

---

## 3. Tổng quan dữ liệu

- 11.877 dòng, 16 cột. Máy mới (`new`) 7.282 mẫu (61,3%), máy cũ (`used`) 4.595 mẫu (38,7%).
- Giá: nhỏ nhất 1.000.000đ, trung vị 22.590.000đ, trung bình 27.958.067đ, lớn nhất 269.990.000đ. Trung bình cao hơn trung vị nhiều, dấu hiệu của phân phối lệch phải.
- Có 260 dòng trùng hoàn toàn cả 16 cột (2,19%).
- `cpu_model` có khoảng 1.900 giá trị khác nhau (`cpu_model_normalized` còn 1.063 giá trị), `gpu_model` khoảng 1.200: nhiều hơn rất nhiều so với số dòng CPU/GPU thật, nên chữ chưa được chuẩn hóa (phần 5 và phần 7.5 phân tích chi tiết).
- Đọc file bằng `encoding="utf-8-sig"` để bỏ ký tự BOM ở đầu file; nếu không, tên cột đầu bị dính ký tự lạ.

---

## 4. Giá trị thiếu

![Tỉ lệ thiếu](figures/01_missing_overview.png)

![Giá khi có và khi thiếu](figures/02_missing_vs_price.png)

| Cột | Số dòng thiếu | % máy cũ trong các dòng thiếu | Giá trung vị khi có | Giá trung vị khi thiếu |
|---|---:|---:|---:|---:|
| `gpu_model_normalized` | 2.935 | 78,1% | 25,5 triệu | 10,0 triệu |
| `gpu_vram_gb` | 4.571 | 67,9% | 26,0 triệu | 14,7 triệu |
| `screen_width_px` | 2.097 | 75,2% | 23,9 triệu | 12,0 triệu |
| `screen_size_in` | 1.004 | 77,3% | 23,4 triệu | 10,0 triệu |
| `ssd_gb` | 702 | 40,2% | 22,7 triệu | 21,5 triệu |
| `cosmetic_condition_group` | 3.318 | 100% | 27,0 triệu | 10,0 triệu |

**Cách đọc.** Máy cũ chỉ chiếm 38,7% tập train. Nếu một cột thiếu hoàn toàn ngẫu nhiên thì trong các dòng thiếu, máy cũ cũng phải chiếm khoảng 38,7%.

- `ssd_gb` đúng như vậy (40,2%, giá gần như không đổi): thiếu gần ngẫu nhiên.
- `gpu_model`, `gpu_vram_gb`, `screen_*` thì máy cũ chiếm 68% đến 78% các dòng thiếu và giá nhóm thiếu chỉ bằng khoảng một nửa: thiếu **không ngẫu nhiên**, nó đi cùng kiểu sản phẩm rẻ, ít mô tả.
- `cosmetic_condition_group` thiếu 100% ở máy cũ không có mô tả và không bao giờ thiếu ở máy mới. Điều này hợp lý vì máy mới không có "ngoại hình trầy xước".
- Riêng cột CPU có xu hướng ngược lại (xem phần 7.5): các dòng CPU bị thiếu hoặc crawl lỗi lại rơi nhiều vào máy mới tầm trung–cao (trung vị 28,0–38,0 triệu), nên càng không được xóa mà cần giữ lại kèm cờ `cpu_is_missing`.

**Hệ quả.** Với các cột thiếu không ngẫu nhiên, điền bằng trung vị toàn cục sẽ xóa mất thông tin "bị thiếu thì thường là máy rẻ" (hoặc máy mới ở nhóm lỗi CPU). Cần tạo cột cờ `*_is_missing`.
Với `gpu_vram_gb`, **không được điền 0**: trong 4.571 dòng thiếu VRAM có 1.168 dòng là máy có GPU rời (RTX/GTX/Radeon RX theo tên `gpu_model`, giá trung vị khoảng 25,9 triệu);
điền 0 sẽ nói với mô hình rằng các máy này không có GPU rời.

---

## 5. Mẫu bất thường

Kết quả: **1.804 dòng bị gắn cờ (15,2% train)**, mỗi mẫu đúng một dòng trong `train_anomalies.csv`, giữ đủ 16 cột gốc, kèm 5 cột siêu dữ liệu `train_row_index`, `severity`, `anomaly_types`, `note`, `suggested_action` (tổng 21 cột).
`train_row_index` bắt đầu từ 0: dòng N trong PyCharm/Excel ứng với chỉ số N-1 (vì có dòng tiêu đề).

**Quan trọng:** 15,2% là số dòng *bị gắn cờ*, không phải số dòng sai. Ba mức có ý nghĩa rất khác nhau:

| `severity` | Số dòng | Ý nghĩa | Xử lý gợi ý |
|---|---:|---|---|
| `error` | 795 | Nhiều khả năng sai hoặc vô nghĩa | Sửa nếu biết giá trị đúng, nếu không thì loại hoặc để NaN |
| `mild` | 876 | Ý nghĩa còn đúng nhưng ghi không chuẩn, thiếu nhiều hoặc lệch giá nhẹ theo phân khúc CPU | Chuẩn hóa ở bước tiền xử lý; giữ lại và theo dõi sai số |
| `watch` | 133 | Cực đoan nhưng nhiều khả năng đúng với cấu hình/đời máy | Giữ lại, chỉ theo dõi |

Một dòng có thể dính nhiều luật; `severity` của dòng là mức cao nhất. Trong 795 dòng `error`, phần lớn là lỗi chữ CPU/GPU và dòng trùng; chỉ có **38 dòng** có giá mâu thuẫn với cấu hình hoặc phân khúc CPU (giá 1 triệu, máy mới giá quá thấp, RAM từ 32GB mà giá dưới 8 triệu, và 7 máy mới giá quá thấp so với phân khúc CPU dù RAM và đời chip không thấp). Vì vậy không nên đọc "795 dòng error" thành "795 dòng giá sai".

### 5.1 Tầng `error`: từng loại bị gì

| Loại | Số dòng | Dòng này bị gì (cụ thể) | Vì sao nghi là sai | Ví dụ |
|---|---:|---|---|---|
| `cpu_colon_codename` | 383 | `cpu_model` bắt đầu bằng dấu `:` và chỉ có tên kiến trúc hoặc dòng chip, không có mã model | Crawl lấy dư dấu `:` và bỏ sót mã CPU (225H, 13420H...); `cpu_model` gốc cũng y hệt, nên lỗi nằm ở bước crawl, không phải bước chuẩn hóa. Có 86 dòng `: Arrow Lake`, 45 dòng `: Meteor Lake`, 46 dòng `: Core i5 Raptor Lake`, 37 dòng `: AMD Ryzen 7/5`... | dòng 6455: `: Panther Lake` |
| `duplicate_row` | 260 | Trùng 100% cả 16 cột với một dòng đứng trước | Không có id/link nên có thể là hai tin đăng khác nhau; nhưng giữ cả hai thì cùng một mẫu có thể rơi vào cả fold train lẫn fold validation khi cross-validation | note ghi rõ trùng với dòng nào |
| `sparse_row_severe` | 42 | Thiếu từ 5/6 trường cấu hình chính (cpu, ram, ssd, gpu, kích thước và độ phân giải màn hình) | Quá ít thông tin để dùng | dòng 10172: giá 3,2 triệu, thiếu ram, ssd, gpu, màn hình |
| `cpu_ui_label` | 33 | `cpu_model` là chữ `AI Đề xuất` | Đây có vẻ là chữ trên giao diện trang bán hàng (mục đề xuất) bị crawl nhầm vào cột CPU, không phải tên CPU | dòng 5714 |
| `gpu_invalid_name` | 29 | Tên GPU không tồn tại: `RTX 6144` (18 dòng), `RTX 1650` (5), `GTX 3050/3060/3000` (6) | 6144 nhiều khả năng là VRAM 6144MB bị nhầm thành số hiệu; RTX 1650 và GTX 30xx không có trên thực tế (có lẽ là GTX 1650 và RTX 30xx) | note ghi gợi ý cho từng dòng |
| `new_price_too_low` | 15 | Máy mới giá dưới 5 triệu nhưng CPU không phải dòng rẻ | Giá quá thấp so với cấu hình, nhiều khả năng là giá trả góp/trả trước | note ghi CPU, RAM, SSD của dòng |
| `price_placeholder` | 14 | Giá đúng 1.000.000đ | Là mức thấp nhất toàn bộ dữ liệu và quá tròn; 13/14 dòng là máy cũ | note ghi tình trạng, RAM, SSD |
| `cpu_norm_lost` | 10 | Có `cpu_model` nhưng `cpu_model_normalized` bị trống | Bước chuẩn hóa không nhận ra mã nên làm mất giá trị | note ghi `cpu_model` gốc |
| `price_low_vs_cpu_tier` | 7 | Máy mới có giá dưới ngưỡng `Q1 - 1.5×IQR` (trên log giá) của phân khúc CPU, đồng thời không được giải thích bởi RAM thấp hay đời chip cũ | Giá quá thấp so với phân khúc CPU và RAM thực tế (trong 7 dòng có 2 máy Ryzen 7 5700U đời cũ hơn nhóm, cần rà tay trước khi xóa) | dòng 3799, 6779 |
| `high_ram_low_price` | 5 | RAM từ 32GB nhưng giá dưới 8 triệu | RAM lớn đi kèm giá thấp là mâu thuẫn | |
| `hdd_likely_ssd` | 5 | `hdd_gb` = 512 hoặc 1280 | Ổ HDD 512GB/1280GB gần như không tồn tại, nhiều khả năng SSD bị ghi nhầm vào cột HDD | |

### 5.2 Tầng `mild`: ghi chưa chuẩn nhưng còn dùng được

| Loại | Số dòng | Dòng này bị gì | Vì sao quan trọng | Ví dụ |
|---|---:|---|---|---|
| `gpu_apple_core_text` | 404 | `gpu_model_normalized` ghi số nhân GPU của chip Apple (`10 nhân GPU`, `GPU 10 lõi`...) thay vì tên GPU | Cột không phân biệt được GPU; nhưng số nhân là thông tin hữu ích nếu tách ra cột riêng | dòng 3814 |
| `cpu_missing_brand` | 321 | CPU thiếu tên hãng (`Ultra 5 225H`, `i5-13420H`, `Ryzen 7...`) | Ý nghĩa rõ nhưng khi mã hóa, `Ultra 5 225H` và `Intel Core Ultra 5 225H` thành hai giá trị khác nhau; note ghi sẵn cách viết đúng | dòng 25, dòng 39 |
| `sparse_row` | 141 | Thiếu đúng 4/6 trường cấu hình chính | Ít thông tin nhưng chưa vô dụng; xử lý bằng cờ missing | |
| `price_low_vs_cpu_tier` / `price_high_vs_cpu_tier` | 71 | Giá lệch ngoài ngưỡng 1.5×IQR (trên log giá) của phân khúc CPU (34 máy mới, 37 máy cũ) nhưng có thể giải thích một phần bởi cấu hình phụ, tình trạng máy cũ hoặc giá trần cao | Không đủ cơ sở kết luận sai giá; nên giữ khi huấn luyện và theo dõi residual để kiểm tra thêm | note ghi rõ ngưỡng nhóm CPU và đối chiếu RAM/đời chip |
| `ssd_nonstandard` | 34 | Dung lượng SSD lẻ (264, 528, 640, 1040, 4608...) | Nhiều giá trị là tổng hai ổ hoặc ổ cộng bộ nhớ đệm (528 = 512 + 16; 640 = 512 + 128; 4608 = 4096 + 512); note ghi cách giải thích | dòng 3814: 520GB |
| `brand_label_issue` | 6 | `brand` là `intel` (1 dòng) hoặc `Hãng khác` (5 dòng) | `intel` là hãng CPU chứ không phải hãng laptop | dòng 4323 |

### 5.3 Tầng `watch`: cực đoan nhưng có thể đúng

| Loại | Số dòng | Dòng này bị gì | Vì sao giữ lại |
|---|---:|---|---|
| `hardware_extreme` | 91 | RAM từ 128GB, SSD từ 4TB hoặc VRAM từ 24GB | Cấu hình workstation/flagship; giá tương xứng |
| `price_low_vs_cpu_tier` / `price_high_vs_cpu_tier` | 58 | Giá lệch ngoài ngưỡng phân khúc CPU (22 máy mới, 36 máy cũ) nhưng nằm trong ngưỡng bình thường khi xét đúng nhóm `CPU × RAM` hoặc khớp với đời chip (đời cũ giá rẻ / đời cao giá đắt) | Phản ánh đúng giá thị trường theo đời chip và dung lượng RAM |
| `price_extreme_high` | 47 | Giá vượt Q3 + 2×IQR (trên log giá) của nhóm new/used | Cấu hình tương xứng với giá |
| `ram_rare_value` | 15 | RAM 2, 6 hoặc 20GB | Có thể là máy rất cũ hoặc RAM cộng gộp onboard + khe rời |
| `new_price_low_entry_cpu` | 3 | Máy mới dưới 5 triệu nhưng CPU là Celeron/Pentium/dòng N | Dòng rẻ nên giá có thể thật |
| `screen_size_odd` | 3 | Màn hình 10 hoặc 20 inch | Ít gặp, có thể không phải laptop thông thường; chưa đủ cơ sở kết luận sai |

### 5.4 Phát hiện bất thường giá theo phân khúc CPU

Sau khi tách tên CPU thành phân khúc chuẩn `cpu_line_tier` (ví dụ `Core i5`, `Core i7`, `Core Ultra 7`, `Ryzen 7`, `Apple M3`...), với mỗi nhóm `(cpu_line_tier, condition_type)` có ít nhất 8 mẫu, ta tính ngưỡng Tukey `Q1 - 1.5×IQR` (`price_low_vs_cpu_tier`) và `Q3 + 1.5×IQR` (`price_high_vs_cpu_tier`) trên `log1p(price_vnd)`.

Vì một phân khúc CPU chứa nhiều đời chip và mức RAM khác nhau, các dòng vượt ngưỡng không bị gán `error` ngay mà được đối chiếu thêm hai lớp: (1) xem giá có nằm trong ngưỡng của nhóm con `(cpu_line_tier, condition_type, ram_gb)` không, và (2) so đời chip `cpu_gen` với trung vị đời chip của nhóm đó. Kết quả phát hiện **136 dòng** (68 giá thấp, 68 giá cao; 63 máy mới, 73 máy cũ) và phân tầng rõ ràng: **7 dòng `error`** (đều là máy mới giá thấp bất thường mà RAM/đời chip không giải thích được), **71 dòng `mild`**, và **58 dòng `watch`**.

### 5.5 Vì sao dùng IQR trên log giá cho tầng `watch`

Giá laptop có tính nhân: máy 50 triệu gấp đôi máy 25 triệu, chứ không "hơn 25 triệu". Đo ngoại lai trên giá gốc (Q3 + 3×IQR) sẽ coi cả một vùng cấu hình cao là ngoại lai.
Mình đã so sánh: cách đó gắn cờ 227 máy mới trên 105,99 triệu và 37 máy cũ trên 49,63 triệu; các máy mới bị cờ có RAM trung vị 64GB, SSD trung vị 2TB (chủ yếu ASUS 72, Apple 59, MSI 42), tức cấu hình tương xứng giá.
Trên log giá (2×IQR) chỉ còn 47 dòng. Ngưỡng này vẫn là một phán đoán và không có đáp án tuyệt đối; vì vậy phần này luôn ở mức `watch`, không bao giờ loại tự động.

### 5.6 Các kiểm tra cho kết quả 0 dòng

Kết quả bằng 0 cũng là thông tin: những mặt này của dữ liệu là sạch.
Máy mới nhưng ngoại hình trầy/móp, hoặc máy cũ nhưng nhãn ngoại hình là `new`: 0 dòng. Chiều cao màn hình lớn hơn chiều rộng: 0 dòng. Máy mới có RAM dưới 4GB: 0 dòng. Cả `ssd_gb` và `hdd_gb` đều bằng 0: 0 dòng. GPU rời nhưng VRAM bằng 0: 0 dòng.

![Vị trí các mẫu bất thường](figures/13_anomalies_overlay.png)

Hình trên chỉ tô màu các lỗi có ý nghĩa về vị trí (lỗi chữ và dòng trùng không làm giá lệch nên để xám). Điểm cam (`watch`) nằm ở góc trên bên phải: cấu hình cao, giá cao, đúng xu hướng chung.
Điểm đỏ (giá mâu thuẫn cấu hình/CPU, 38 dòng) nằm sát đáy trục giá trong khi RAM/SSD/VRAM hoặc phân khúc CPU không thấp, lệch khỏi xu hướng. Đây là lý do cần tách `error` khỏi `watch`.

---

## 6. Biến mục tiêu `price_vnd`

![Phân phối giá](figures/03_price_distribution.png)

Skewness của giá gốc là 2,84 (lệch phải mạnh), sau `log1p` còn -0,56: phân phối gần dạng chuông. Vì vậy dùng `log1p(price_vnd)` làm biến mục tiêu.
Lý do không phải chỉ là "cho đẹp": với giá gốc, vài máy 270 triệu chiếm rất nhiều trọng số trong hàm mất mát bình phương; trên log, mô hình quan tâm sai số *tương đối* (sai 10% ở máy 10 triệu quan trọng như sai 10% ở máy 100 triệu).
Biểu đồ log vẫn còn một "vai" bên trái khoảng 3 đến 10 triệu; vai này là máy cũ giá thấp trộn với máy mới (kiểm chứng ở phần 7.1).

---

## 7. Quan hệ giữa đặc trưng và giá

### 7.1 Tình trạng máy và ngoại hình

![Giá theo tình trạng](figures/06_price_by_condition.png)

Máy mới và máy cũ lệch nhau rõ rệt (trung vị 29,5 so với 11,4 triệu, gấp 2,59 lần), dù vẫn chồng lấn ở vùng giá giữa.

Ở máy cũ, thứ tự giá theo ngoại hình không đúng trực giác: `scratched` (15,9 triệu) cao hơn `like_new` (13,6 triệu), rồi tới `dented` (9,4 triệu). Kiểm tra cấu hình theo nhóm cho thấy lý do:

| Nhóm ngoại hình (máy cũ) | RAM trung vị | SSD trung vị | Giá trung vị |
|---|---:|---:|---:|
| `scratched` | 16GB | 512GB | 15,9 triệu |
| `like_new` | 16GB | 512GB | 13,6 triệu |
| `dented` | 8GB | 512GB | 9,4 triệu |
| không rõ | 16GB | 256GB | 10,0 triệu |

Các nhóm khác nhau về **cấu hình**: `dented` có RAM chỉ 8GB, nhóm "không rõ" có SSD thấp nhất. Đây là hiện tượng nhiễu (confounding): ngoại hình bị trộn với cấu hình.
Kết luận thận trọng: `cosmetic_condition_group` hữu ích để phân nhóm máy cũ, nhưng chưa thể nói ngoại hình tự nó làm giá tăng hay giảm bao nhiêu khi chưa kiểm soát cấu hình.

### 7.2 RAM và SSD

![RAM và SSD](figures/07_ram_ssd_vs_price.png)

Ở máy mới, giá trung vị theo RAM 8, 16, 32, 64GB lần lượt là 19,0; 29,3; 55,0; 120,3 triệu. Mỗi lần gấp đôi RAM, giá nhân thêm 1,55; 1,88; 2,19 lần: quan hệ có dạng nhân.
Điều này củng cố việc dùng log giá hoặc mô hình dạng cây. Biểu đồ SSD cùng xu hướng nhưng phân tán hơn nhiều (cùng 512GB mà giá có thể chênh cả chục lần do CPU/GPU khác nhau), nên SSD có ích nhưng không giải thích hết giá.

### 7.3 Hãng, sau khi tách new/used

![Hãng theo tình trạng](figures/08_brand_median_by_condition.png)

Tỉ lệ máy cũ khác nhau rất nhiều giữa các hãng (Dell 61%, Apple 48%, ASUS 32%, Gigabyte 11%) nên so giá khi chưa tách nhóm sẽ sai. Ví dụ Dell: gộp chung trung vị 14,4 triệu; riêng máy mới 24,9 triệu.
Máy mới, trung vị theo hãng (triệu đồng): Apple 50,9; Gigabyte 36,0; MSI 34,5; Lenovo 32,9; ASUS 28,0; Acer 28,0; HP 27,7; Dell 24,9.
Apple có khoảng cách mới/cũ lớn nhất (50,9 so với 13,5 triệu, gấp 3,8 lần).

### 7.4 Loại GPU

![Loại GPU](figures/09_price_by_gpu_type.png)

GPU rời (NVIDIA) kéo giá lên rõ rệt so với GPU tích hợp ở cả máy mới lẫn máy cũ; nhóm "không thông tin" có giá thấp, khớp với phần 4. Cách gom loại GPU dựa trên từ khóa nên là thô, chỉ dùng để xem xu hướng.

### 7.5 Phân khúc, thế hệ và đóng góp của CPU

`cpu_model_normalized` có tới 1.063 giá trị khác nhau (1.900 ở cột gốc). Áp dụng hàm tách bằng regex thuần (không dùng nhãn giá) rút gọn thành 6 hãng CPU (`cpu_brand`), 18 dòng (`cpu_line`) và 45 phân khúc (`cpu_line_tier`), đồng thời tách được thế hệ (`cpu_gen`) và hậu tố công suất (`cpu_power_class`: U/P/H/HX...). Kết quả phân loại chất lượng chuỗi CPU: `ok` 11.148 dòng (93,9%), `inferred` 197 (1,7% — suy ra dòng chip từ codename như `: Arrow Lake`, `: Meteor Lake`), `partial` 100 (0,8%), `junk` 61 (0,5% — như `AI Đề xuất`) và `missing` 371 (3,1%). Đáng chú ý, các nhóm lỗi/thiếu CPU lại có giá trung vị cao hơn nhóm `ok` (`ok` 22,0 triệu, 39,8% máy cũ; `missing` 28,0 triệu, 27,5% máy cũ; `junk` 31,0 triệu, 0% máy cũ; `inferred` 38,0 triệu, 1,5% máy cũ) — ngược hẳn với GPU và màn hình.

![Giá theo phân khúc và thế hệ CPU](figures/10_price_by_cpu_tier_gen.png)

- **Phân khúc CPU (`cpu_line_tier`) tách giá rõ rệt ngay cả khi cố định RAM = 16GB (máy mới):**
  - `Core i5` 23,7 → `Core i7` 32,4 → `Core i9` 39,3 triệu.
  - `Core Ultra 5` 29,2 → `Core Ultra 7` 35,0 → `Core Ultra 9` 47,0 triệu.
  - `Ryzen 5` 21,5 → `Ryzen 7` 28,0 → `Ryzen 9` 55,0 triệu.
- **Thế hệ CPU (`cpu_gen`) quyết định mạnh giá máy cũ:** riêng dòng `Core i` cũ, giá trung vị tăng liên tục theo đời chip: Gen 2 = 1,5 → Gen 7 = 3,9 → Gen 8 = 6,4 → Gen 12 = 12,0 → Gen 13 = 16,6 → Gen 14 = 35,0 triệu. Vì vậy cùng nhãn `Core i5` hay `Core i7` mà không có thế hệ sẽ làm mô hình lẫn máy cũ đời sâu với máy mới.

![Hậu tố công suất và đóng góp R² của CPU](figures/11_cpu_power_and_r2.png)

- **Hậu tố công suất (`U / P / H / HX`) là tín hiệu phân khúc máy:** máy mới có trung vị `U` 22,0 → `P` 22,5 → `H` 28,9 → `HX` 51,3 triệu (`HX` gấp 2,3 lần `U`); máy cũ là `U` 8,3 → `P` 12,2 → `H` 15,0 → `HX` 30,3 triệu (`HX` gấp 3,7 lần `U`).
- **Kiểm chứng định lượng bằng Ridge (`alpha=3.0`, 5-fold `GroupKFold` trên `log1p(price_vnd)`, không rò rỉ dữ liệu trùng):**

| Tổ hợp đặc trưng | R² máy mới | R² máy cũ | Mức tăng so với nhóm A |
|---|---:|---:|---|
| A. Chỉ cấu hình (RAM, SSD, màn hình, GPU rời) | 0,654 | 0,519 | — |
| B. A + hãng CPU (`cpu_brand`) | 0,659 | 0,609 | +0,005 mới / +0,090 cũ |
| C. A + dòng + bậc CPU (`cpu_line_tier`) | 0,733 | 0,646 | +0,079 mới / +0,127 cũ |
| D. A + dòng + bậc + công suất + đời (`cpu_power_class`, `cpu_line_gen`) | 0,767 | 0,722 | **+0,113 mới / +0,203 cũ** |
| E. D + hãng laptop (`brand`) | 0,773 | 0,731 | +0,119 mới / +0,212 cũ |
| F. Chỉ riêng CPU | 0,646 | 0,660 | Vượt toàn bộ phần cứng còn lại ở máy cũ |

Chỉ lấy tên hãng CPU giúp rất ít ở máy mới (+0,005), nhưng khi tách đủ **dòng, bậc, công suất và đời chip**, R² tăng mạnh (+0,113 ở máy mới và +0,203 ở máy cũ). Đáng chú ý, riêng thông tin CPU (nhóm F, R² = 0,660) dự đoán giá máy cũ tốt hơn cả toàn bộ RAM + SSD + màn hình + GPU rời cộng lại (nhóm A, R² = 0,519).

### 7.6 Tương quan

![Tương quan](figures/12_correlation.png)

Spearman với giá: RAM 0,69; SSD 0,66; độ phân giải tổng (`screen_megapixels` = rộng × cao / 1 triệu) 0,64; VRAM 0,31; kích thước màn hình theo inch 0,23; HDD -0,08.
Spearman đo mức "tăng cùng nhau" theo thứ hạng nên ít bị cực đoan làm lệch; Pearson nhạy với outlier. Hai giá trị lệch nhau chính là bằng chứng: Pearson của RAM (0,77) cao hơn Spearman (0,69) còn Pearson của độ phân giải (0,54) thấp hơn Spearman (0,64), tức Pearson bị kéo bởi các máy cấu hình rất cao.

![Phân phối đặc trưng](figures/04_feature_distributions.png)

![Số máy theo hãng](figures/05_brand_counts.png)

---

## 8. Insights quan trọng

**Insight 1: Tình trạng máy là yếu tố tách giá mạnh nhất.**
Trung vị máy mới 29,5 triệu, máy cũ 11,4 triệu (gấp 2,59 lần). Cố định RAM thì khoảng cách vẫn còn (8GB: 2,5 lần; 16GB: 1,9; 32GB: 2,2; 64GB: 3,0), nên đó không phải do máy mới có RAM cao hơn mà là hiệu ứng riêng của tình trạng máy.
*Ý nghĩa:* `condition_type` là đặc trưng chính; báo cáo sai số mô hình riêng cho máy mới và máy cũ.

**Insight 2: RAM, SSD và độ phân giải giải thích giá tốt nhất trong nhóm biến số; HDD gần như không liên quan.**
Spearman 0,69 / 0,66 / 0,64; độ phân giải tổng vượt hẳn kích thước inch (0,23), tức độ phân giải quyết định giá nhiều hơn kích thước vật lý. HDD gần như biến mất: 93,4% mẫu có `hdd_gb` = 0, 5,9% thiếu, chỉ 83 mẫu (0,7%) có HDD thật.
*Ý nghĩa:* huấn luyện trên log giá hoặc dùng mô hình dạng cây; thêm `screen_megapixels`; thay `hdd_gb` bằng `has_hdd` và `total_storage_gb = ssd_gb + hdd_gb`.

**Insight 3: So sánh giá giữa các hãng phải tách new/used.**
Dell gộp chung 14,4 triệu nhưng máy mới 24,9 triệu vì 61% mẫu Dell là máy cũ. Apple dẫn đầu máy mới (50,9 triệu) và có khoảng cách mới/cũ lớn nhất.
*Ý nghĩa:* mô hình cần tương tác `brand` x `condition_type` (mô hình cây tự học được, mô hình tuyến tính phải tạo thủ công).

**Insight 4: Dữ liệu thiếu không ngẫu nhiên và nhiều cột chữ CPU/GPU bị lỗi.**
Thiếu `gpu_model`, `gpu_vram_gb`, `screen_*` tập trung ở máy cũ giá rẻ (xem bảng phần 4), trong khi thiếu/lỗi CPU lại rơi nhiều vào máy mới tầm trung–cao (28–38 triệu). Ngoài ra có 383 dòng CPU chỉ có tên kiến trúc (bắt đầu bằng `:`), 33 dòng `AI Đề xuất`, 321 dòng thiếu tên hãng, 404 dòng GPU Apple ghi số nhân, 29 dòng tên GPU không tồn tại.
*Ý nghĩa:* thêm cờ `*_is_missing` (gồm cả `cpu_is_missing`), không điền 0 cho VRAM, chuẩn hóa chữ CPU/GPU trước khi mã hóa.

**Insight 5: 260 dòng trùng và 38 dòng có giá mâu thuẫn với cấu hình/phân khúc CPU.**
260 dòng trùng (2,19%): nếu không khử trùng hoặc dùng `GroupKFold`, cùng một mẫu có thể nằm ở cả fold train và validation, làm điểm cross-validation lạc quan. Ngoài ra có 38 dòng tầng `error` có giá mâu thuẫn rõ với cấu hình hoặc phân khúc CPU (gồm 7 dòng từ quy tắc giá theo phân khúc CPU).
*Ý nghĩa:* khử trùng và xử lý tầng `error` (rà tay 7 dòng giá thấp theo CPU trước khi xóa) trước khi huấn luyện; giữ tầng `watch`.

**Insight 6: Chuẩn hóa CPU theo phân khúc, công suất và thế hệ là đòn bẩy mô hình hóa mạnh nhất.**
Từ 1.063 chuỗi CPU thô, việc tách thành `cpu_line_tier`, `cpu_power_class` và `cpu_line_gen` giúp Ridge 5-fold `GroupKFold` tăng R² từ 0,654 → 0,767 (+0,113) ở máy mới và từ 0,519 → 0,722 (+0,203) ở máy cũ. Riêng CPU còn dự đoán giá máy cũ tốt hơn toàn bộ phần cứng còn lại (0,660 so với 0,519).
*Ý nghĩa:* đưa hàm regex chuẩn hóa CPU trực tiếp vào pipeline tiền xử lý để tạo đủ 3 chiều thông tin (phân khúc, công suất, thế hệ) thay vì dùng chuỗi `cpu_model` thô.

---

## 9. Đề xuất cho bước tiền xử lý

1. Biến mục tiêu: `log1p(price_vnd)`, đánh giá lại trên thang tiền thật (MAE, MAPE).
2. Khử trùng 260 dòng (giữ 1 bản hoặc `GroupKFold`), áp dụng cùng chính sách cho valid/test.
3. Tầng `error`: sửa nếu biết giá trị đúng (tên GPU, `hdd_gb` nhầm SSD), rà tay 7 dòng `price_low_vs_cpu_tier` (đặc biệt 2 máy Ryzen 7 5700U) trước khi loại, các lỗi vô nghĩa còn lại loại hoặc để NaN.
4. Tầng `mild`: chuẩn hóa chuỗi CPU bằng regex (`cpu_brand`, `cpu_line`, `cpu_line_tier`, `cpu_power_class`, `cpu_gen`, `cpu_line_gen`), tách số nhân GPU Apple ra cột riêng, chuẩn hóa `brand`; giữ lại các dòng lệch giá nhẹ theo CPU để theo dõi residual.
5. Tầng `watch`: giữ lại.
6. Giá trị thiếu: cờ `*_is_missing` (bao gồm `cpu_is_missing`), điền theo nhóm (new/used, hãng) bằng thống kê học trên train; không điền 0 cho VRAM.
7. Đặc trưng nên thử: `is_new`, `cosmetic_condition_group` (giữ "Missing" làm nhóm riêng), `screen_megapixels`, `has_hdd`, `total_storage_gb`, loại GPU, nhóm đặc trưng CPU đã tách (`cpu_line_tier`, `cpu_power_class`, `cpu_line_gen`), tương tác `brand` x `condition_type`.
8. Đánh giá: báo cáo sai số riêng cho máy mới và máy cũ.

---

## 10. Hạn chế và những điều chưa chắc chắn

- Các luật bất thường là heuristic. Ngưỡng 1.5×IQR (toàn cục và theo từng phân khúc CPU), danh sách dung lượng SSD "phổ biến", từ khóa CPU/GPU đều là lựa chọn có lý do nhưng không phải chân lý; nên rà thử một mẫu trước khi xóa hàng loạt.
- Một số giải thích mình suy luận chứ chưa kiểm chứng với nguồn crawl: `AI Đề xuất` là nhãn giao diện web; `RTX 6144` là VRAM bị nhầm; lỗi CPU `:` xuất hiện ở bước crawl (điều này kiểm chứng được vì `cpu_model` gốc cũng có dấu `:`).
- 260 dòng trùng chưa chắc là lỗi vì dữ liệu không có id hay link.
- Cách đánh số thế hệ AMD Ryzen thay đổi theo đời (7000/8000/AI 300) không tuyến tính hoàn toàn như Intel `Core i`, nên cần giữ `cpu_line_gen` dưới dạng kết hợp dòng + đời thay vì coi `cpu_gen` là một trục số chung cho mọi hãng.
- Thử nghiệm Ridge ở phần 7.5 là phép đo chẩn đoán nhanh (diagnostic) để lượng hóa mức đóng góp tương đối của đặc trưng CPU trên tập train, không phải mô hình cuối cùng.
- Cách gom loại GPU (phần 7.4) dựa trên từ khóa nên chỉ để xem xu hướng.
- Ngoại hình (`cosmetic_condition_group`) đang bị trộn với cấu hình, chưa nên diễn giải như quan hệ nhân quả.
- Mọi kết luận chỉ phản ánh tập train; cần kiểm tra lại khi đánh giá trên valid/test, mà không dùng chúng để điều chỉnh lại quy trình EDA.
