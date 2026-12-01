# Báo cáo Day 17 · VuVanTruong · 2A202603910

## 1. MLP thô vs CNN — dùng chung kernel

Trên cùng seed 0, MLP thô (`raw_mlp/default`) có **50,890 tham số**, `val_acc = 0.9490` và `p95_ms = 0.017`; CNN (`cnn/w8-flatten`) chỉ có **9,098 tham số** (ít hơn 5.6 lần) nhưng `val_acc = 0.9824` và `p95_ms = 0.241`. CNN thắng nhờ **dùng chung kernel**: `conv2d` dùng `F.unfold` cắt ảnh thành các ô 3×3 rồi nhân **cùng một** bộ trọng số với mọi vị trí, thay vì mỗi vị trí ảnh có một bộ trọng số riêng như ma trận `784→hidden` của MLP. Điều này vừa giảm tham số, vừa mã hóa giả định "nét chữ ở đâu cũng được nhận bằng cùng một bộ lọc". Đổi lại, CNN chậm hơn khi dự đoán trên CPU (0.241 ms so với 0.017 ms) và huấn luyện lâu hơn (17.9 s so với 1.3 s).

## 2. Xáo pixel (seed 0)

| Model | Ảnh thường val_acc | Xáo pixel val_acc | Δ |
|---|---|---|---|
| `raw_mlp` | 0.9490 | 0.9528 | +0.0038 |
| `cnn` | 0.9824 | 0.9452 | −0.0372 |

MLP gần như không đổi vì nó duỗi ảnh thành vector 784 số rồi học trọng số riêng cho từng tọa độ: khi train và test dùng **cùng một hoán vị**, quan hệ tọa độ−nhãn vẫn nhất quán. CNN giảm 3.72 điểm phần trăm vì kernel 3×3 giả định các pixel lân cận tạo thành nét liên tục; xáo pixel phá vỡ cấu trúc không gian cục bộ đó, trong khi weight sharing thì vẫn áp dụng bộ lọc cũ. Kết quả này cho thấy CNN nhạy với **vị trí tương đối giữa các pixel**, còn MLP thì không.

## 3. Ba thay đổi riêng lẻ ở seed 0

Ngưỡng chọn: CNN gốc `val_acc = 0.9824`, ngưỡng `0.9824 − 0.005 = 0.9774`. Giữ cấu hình có `val_acc ≥ 0.9774`, rồi chọn `val_shift4` cao nhất.

| Model / config | val_acc | val_shift4 | params | p95 (ms) | train (s) | Đạt ngưỡng? |
|---|---|---|---|---|---|---|
| `cnn w8-flatten` (gốc) | 0.9824 | 0.6158 | 9,098 | 0.241 | 17.9 | — (mốc so sánh) |
| `cnn w8-flatten-aug2` | 0.9782 | **0.9148** | 9,098 | 0.249 | 19.7 | ✅ |
| `cnn w8-flatten-bn` | 0.9812 | 0.6388 | 9,146 | 0.285 | 19.8 | ✅ |
| `lstm default` (kiến trúc khác) | 0.9688 | 0.4716 | 24,714 | 0.277 | 5.8 | ❌ |
| `vit default` (kiến trúc khác) | 0.9338 | 0.5258 | 19,594 | 0.741 | 17.5 | ❌ |

- **Augmentation** (`random_shift`, ±2 px lúc train): val_acc chỉ giảm 0.42 điểm (vẫn qua ngưỡng) nhưng `val_shift4` tăng từ 0.6158 lên 0.9148 — mô hình đã học được chữ số lệch ngay trong lúc huấn luyện.
- **BatchNorm**: val_acc 0.9812 (gần gốc), shift4 0.6388 (cải thiện nhẹ), nhưng tốn thêm 48 tham số và p95 cao hơn (0.285 ms).
- **LSTM** đọc ảnh từng hàng 28 bước: 24,714 tham số (2.7× CNN), train nhanh hơn (5.8 s) nhưng val_acc 0.9688 và shift4 0.4716 đều thua CNN, đồng thời p95 0.277 ms cao hơn. **ViT** (49 patch 4×4, 2 block attention) yếu hơn rõ ở 2 epoch (0.9338) và chậm nhất (p95 0.741 ms).
- **Đánh đổi:** augmentation đổi khoảng 2 giây train mỗi lượt lấy khả năng chịu dịch rất lớn mà không tăng tham số hay độ trễ; trong khi đổi kiến trúc sang recurrence/Transformer vừa tăng tham số, vừa tăng độ trễ mà không cải thiện val_acc.

## 4. Cấu hình chọn và kết quả 3 seed

**Chọn:** `cnn`, config `w8-flatten-aug2` — lý do: đạt ngưỡng val_acc (0.9782 ≥ 0.9774) và có `val_shift4` cao nhất (0.9148) trong các cấu hình đạt ngưỡng.

| Seed | val_acc | val_shift4 | test_acc | shift2_acc | shift4_acc | p95 (ms) | train (s) |
|---|---|---|---|---|---|---|---|
| 0 | 0.9782 | 0.9148 | 0.9861 | 0.9788 | 0.9231 | 0.249 | 19.7 |
| 1 | 0.9802 | 0.9064 | 0.9840 | 0.9769 | 0.9143 | 0.224 | 20.6 |
| 2 | 0.9786 | 0.8902 | 0.9829 | 0.9764 | 0.9035 | 0.229 | 20.8 |
| **TB ± SD** | **0.9790 ± 0.0011** | **0.9038 ± 0.0125** | **0.9843 ± 0.0016** | — | **0.9136 ± 0.0100** | 0.234 | 20.4 |

So với CNN gốc cùng 3 seed: val_acc `0.9811 ± 0.0017`, val_shift4 `0.6030 ± 0.0159`, test_acc `0.9845 ± 0.0012`, shift4_acc `0.6306 ± 0.0145`. Cấu hình chọn hy sinh ~0.2 điểm phần trăm val_acc/test_acc để tăng ~30 điểm phần trăm độ chính xác khi ảnh bị dịch 4 pixel — một đánh đổi có lợi cho bài toán chữ số lệch khỏi giữa khung hình.

**Rủi ro khi dùng thực tế:** augmentation chỉ mô phỏng dịch ngang/dọc tối đa 2 px với màu nền cố định; với biến dạng lớn hơn, xoay, hoặc nền có nhiễu/đổi màu, model có thể vẫn hỏng. Thêm vào đó, `val_shift4` được đo bằng phép dịch nhân tạo, không phải dữ liệu thực tế, và độ trễ p95 ~0.23 ms/ảnh trên CPU có thể là nút thắt nếu triển khai quy mô lớn.

---

## 5. Bonus · Diffusion (DDIM, η = 1)

U-Net tí nh (349,633 tham số, attention ở 7×7) huấn luyện 3 epoch trên 55,000 ảnh (31.2 s trên CUDA). Cùng một checkpoint, số lần gọi mạng khi lấy mẫu DDIM thay đổi thời gian sinh theo tỉ lệ gần tuyến tính:

| Lần gọi mạng | Thời gian cho 64 ảnh (s) | ms/lần gọi | Ảnh |
|---|---|---|---|
| 200 | 1.03 | 5.1 | `samples_200.png` |
| 20 | 0.10 | 5.1 | `samples_20.png` |
| 5 | 0.03 | 5.4 | `samples_5.png` |

Giảm từ 200 xuống 20 lần gọi giúp sinh nhanh hơn khoảng 10× với thời gian trên mỗi lần gọi gần như không đổi; 5 lần thì nhanh hơn ~34× nhưng chất lượng chữ số suy giảm rõ. Đây là bài học kiến trúc: diffusion không thêm một loại layer mới — bộ khử nhiễu là CNN U-Net có self-attention, và độ trễ lấy mẫu = số bước × một lần forward.

---

*Tất cả số liệu trích từ `results.csv`, `diffusion.csv` do mã nộp sinh ra với 55,000 ảnh train (2 epoch cho phân loại, 3 epoch cho diffusion), torch 2.15.0. Phân loại chạy trên CPU; diffusion chạy trên CUDA.*
