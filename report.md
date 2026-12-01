# Day 17 · Kiến trúc mạng nơ-ron trên MNIST

Nguyễn Hữu Mạnh · 2A202604015. Mỗi lượt phân loại dùng 20.000 ảnh huấn luyện trên CPU. Các giá trị độ chính xác trong báo cáo tính theo phần trăm. Số liệu lấy từ `results.csv`.

## 1. MLP và CNN

Qua seed 0, 1, 2, MLP đạt độ chính xác validation **92,50 ± 0,93%** với 50.890 tham số. CNN gốc đạt **97,17 ± 0,19%** với 9.098 tham số, ít hơn khoảng 5,6 lần. MLP nối riêng từng pixel với từng nút ẩn. CNN học một bộ trọng số cho mỗi kernel rồi áp dụng cùng bộ đó tại mọi vị trí, nên có thể phát hiện lại một nét ở nhiều nơi trên ảnh với ít tham số hơn.

Trong MLP, cross-entropy lấy log-sum-exp trừ logit của nhãn đúng rồi tính trung bình theo batch. Autograd tính gradient qua `backward()`, sau đó SGD trừ gradient nhân với tốc độ học và xóa gradient. Trong CNN, `unfold` đưa mỗi vùng ảnh cục bộ thành một cột để cùng ma trận kernel xử lý mọi vị trí.

## 2. Xáo pixel và dịch ảnh

| Model, seed 0 | Val gốc (%) | Val xáo (%) | Thay đổi (điểm %) |
|---|---:|---:|---:|
| MLP | 91.56 | 92.80 | +1.24 |
| CNN | 97.38 | 92.24 | −5.14 |

Một hoán vị cố định trên cả ba tập giữ nguyên thông tin từng pixel nhưng phá quan hệ lân cận. Lớp kết nối đầy đủ của MLP vẫn có thể học theo thứ tự mới. Kernel CNN mất lợi thế nhận dạng nét liền nhau trong các vùng 3×3. Khi dịch ảnh sang phải 4 pixel ở seed 0, CNN gốc giảm từ 97,38% xuống 49,10% trên validation. Hai lớp pooling vẫn để lại thông tin vị trí mà lớp flatten dùng khi phân loại.

## 3. So sánh các thay đổi ở seed 0

| Model · config | Val gốc (%) | Val dịch 4 px (%) | Tham số | p95 (ms/ảnh) | Train (s) |
|---|---:|---:|---:|---:|---:|
| CNN · `w8-flatten` | 97.38 | 49.10 | 9.098 | 0.136 | 6.2 |
| CNN · `w8-flatten-aug2` | 97.00 | 84.60 | 9.098 | 0.216 | 6.0 |
| CNN · `w8-flatten-bn` | 97.36 | 49.34 | 9.146 | 0.285 | 7.1 |
| LSTM · `default` | 93.36 | 42.08 | 24.714 | 0.146 | 2.1 |
| Mamba · `default` | 82.02 | 36.06 | 18.474 | 2.791 | 35.2 |

LSTM đọc từng hàng và phân loại từ trạng thái cuối. Ở phép đo này, LSTM huấn luyện nhanh hơn CNN gốc (2,1 so với 6,2 giây) với p95 gần nhau, nhưng tốn khoảng 2,7 lần số tham số và kém 7,02 điểm phần trăm trên validation dịch. Mamba cũng đọc theo hàng và cập nhật trạng thái tuần tự bằng vòng lặp Python, với p95 cao nhất trong các lượt đo. BatchNorm giữ độ chính xác validation gốc nhưng chỉ cải thiện 0,24 điểm phần trăm khi dịch ảnh.

## 4. Cấu hình chọn và kết quả ba seed

Ngưỡng validation gốc là 96,88% (97,38% trừ 0,50 điểm phần trăm). Trong các lượt thử đạt ngưỡng, CNN `w8-flatten-aug2` có `val_shift4` cao nhất (84,60%). Khi huấn luyện, dịch độc lập từng ảnh tối đa 2 pixel trên mỗi trục giúp mô hình gặp nhiều vị trí ngay trong một batch. Vùng trống dùng giá trị pixel đen sau chuẩn hóa để mép ảnh giữ cùng màu nền.

| Config CNN | Test gốc (%) | Test dịch 2 px (%) | Test dịch 4 px (%) |
|---|---:|---:|---:|
| `w8-flatten` | 97.60 ± 0.12 | 91.70 ± 0.47 | 52.39 ± 1.78 |
| `w8-flatten-aug2` | 97.59 ± 0.16 | 96.29 ± 0.21 | 86.32 ± 0.85 |

Ở seed 0, 1, 2, test dịch 4 pixel của CNN gốc lần lượt đạt 51,02%, 54,41%, 51,75%. Cấu hình chọn đạt 86,00%, 87,28%, 85,68% trên cùng các seed.

Bảng dùng trung bình ± độ lệch chuẩn mẫu qua seed 0, 1, 2. Augmentation tăng 33,93 điểm phần trăm trên test dịch 4 pixel, giữ 9.098 tham số và độ chính xác test gốc gần bằng baseline. Thời gian huấn luyện trung bình là 6,0 giây so với 6,2 giây. Trung vị p95 qua ba lượt là 0,155 ms so với 0,136 ms trên CPU. Rủi ro thực tế là chữ số sát mép có thể mất nét khi bị cắt, nhất là với độ dịch lớn hơn mức đã đánh giá.

## Bonus · Diffusion

U-Net (349.633 tham số) huấn luyện 3 epoch trên 20.000 ảnh, mất 298,4 giây trên CPU. DDIM với `eta=1` và seed 0 sinh 64 ảnh ở mỗi mức. Thời gian lấy từ `diffusion.csv`.

| Số lần gọi mạng | Giây / 64 ảnh | Nhận xét từ lưới ảnh |
|---:|---:|---|
| 200 | 12.93 | Nền sạch, nét rõ hơn mức 5 bước, vẫn có chữ số khó nhận. [Ảnh mẫu](samples_200.png) |
| 20 | 1.31 | Nền vẫn khá sạch và nhiều chữ số còn dễ nhận, nhanh hơn khoảng 9,9 lần. [Ảnh mẫu](samples_20.png) |
| 5 | 0.29 | Nhiều đốm và nét đứt, khó đọc hơn, nhanh hơn khoảng 44,6 lần. [Ảnh mẫu](samples_5.png) |
