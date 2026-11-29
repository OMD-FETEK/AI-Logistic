# Báo cáo tổng hợp thí nghiệm MDS: ba cấu hình

## 1. Phạm vi

Báo cáo này gom kết quả của ba cấu hình đang được giữ lại:

| Cấu hình | Trường/phần tử | Cỡ ma trận MDS | Ma trận nhị phân tương đương | Số mẫu |
|---|---|---:|---:|---:|
| 4×4 GF(2⁸) | 8 bit | 4×4 | 32×32 | 1.000 |
| 32×32 GF(2⁸) | 8 bit | 32×32 | 256×256 | 1.000 |
| 32×32 GF(2³²) | 32 bit | 32×32 | 1.024×1.024 | 1.000 |

Hai cấu hình 32×32 dùng ma trận Cauchy. Với các điểm tạo ma trận phân biệt và hai tập không giao nhau, cấu trúc này bảo đảm tính MDS. Pipeline gốc 4×4 GF(2⁸) dùng cấu trúc theo notebook ban đầu. Vì cỡ ma trận và cách dựng khác nhau, không nên so sánh trực tiếp các chi phí tuyệt đối giữa ba cấu hình.

## 2. Dataset đã hợp nhất

CSV tổng hợp [data/mds_all_configs.csv](./data/mds_all_configs.csv) có **3.000 dòng và 37 cột**, mỗi cấu hình có 1.000 ma trận khác nhau. Mỗi dòng là một ma trận, gồm feature chi phí/khuếch tán/cấu trúc và điểm bất thường khi nguồn có dữ liệu đó.

Các cột `configuration`, `matrix_size`, `field_bits`, `field_polynomial` và `source_data` xác định cấu hình và nguồn. CSV dùng hợp các cột của ba nguồn nên feature chỉ có ở một số cấu hình sẽ để trống ở cấu hình còn lại. `n_eigenvalues` của 4×4 GF(2⁸) và `eigenvalue_hits_32sample` của 32×32 GF(2⁸) khác cách đo, không được xem là cùng một đại lượng.

| Cấu hình | XOR trung bình | `c_mult` trung bình | Độ sâu XOR TB | CNOT trung bình | Độ sâu CNOT TB |
|---|---:|---:|---:|---:|---:|
| 4×4 GF(2⁸) | 214,932 | 387,996 | 5,972 | 482,127 | 281,211 |
| 32×32 GF(2⁸) | 32.649,918 | 24.713,918 | 8 | 32.879,795 | 18.214,361 |
| 32×32 GF(2³²) | 523.207,457 | 491.463,457 | 10 | 524.234,437 | 287.800,304 |

Mỗi cấu hình có 50 mẫu bị gắn cờ bất thường (top 5%), ngoại trừ dữ liệu 4×4 GF(2⁸) có 51 do cách xử lý ngưỡng phân vị và giá trị trùng. Anomaly là kết quả phát hiện không giám sát, không phải nhãn chất lượng MDS.

## 3. So sánh khuếch tán

| Cấu hình | `bit_D1` TB | `bit_D2` TB | `bit_D3` TB | Cách đo w=2/3 |
|---|---:|---:|---:|---|
| 4×4 GF(2⁸) | 16,125 | 16,020 | 16,002 | Lấy mẫu theo pipeline gốc |
| 32×32 GF(2⁸) | 128,539 | 128,073 | 127,999 | Lấy mẫu 2.000 tổ hợp mỗi trọng số |
| 32×32 GF(2³²) | 511,945 | 512,001 | 512,000 | Duyệt chính xác toàn bộ tổ hợp w=2/3 |

Với GF(2³²), mỗi ma trận có 1.024 bit đầu vào; pipeline duyệt \(\binom{1024}{2}=523.776\) cặp và \(\binom{1024}{3}=178.433.024\) bộ ba. Kết quả chính xác đủ 1.000/1.000 ma trận. Bộ tính C++ đã được nhúng trực tiếp vào pipeline GF32 để chỉ cần một file mã nguồn.

## 4. GA và nghiệm tốt nhất

| Cấu hình | Thiết lập GA | Nghiệm tốt nhất theo F | XOR | `c_mult` | CNOT |
|---|---|---|---:|---:|---:|
| 4×4 GF(2⁸) | 3 seed, quần thể 50, 25 thế hệ; ngẫu nhiên/ML | ML-guided, seed 2 | 165 | 300 | 453 |
| 32×32 GF(2⁸) | 3 seed, quần thể 50, 25 thế hệ; ngẫu nhiên/ML | Ngẫu nhiên, seed 2 | 31.037 | 23.101 | 32.812 |
| 32×32 GF(2³²) | 10 seed, 100 thế hệ, quần thể 20/50/100; ngẫu nhiên/ML | ML-guided, seed 9, quần thể 100 | 490.600 | 458.856 | 523.520 |

Hàm mục tiêu trong các pipeline kết hợp XOR, `c_mult` và độ sâu XOR, nhưng trọng số không giống nhau giữa notebook gốc và các pipeline mở rộng. GA là heuristic, không chứng minh tối ưu toàn cục.

Thí nghiệm GF(2³²) có 60 lượt GA và 263.037 theta khác nhau được đánh giá. Tăng quần thể từ 20 lên 100 làm F trung bình cải thiện khoảng 1,23%. Khác biệt trung bình giữa ML-guided và khởi tạo ngẫu nhiên nhỏ, và thay đổi theo kích thước quần thể.

Mặt Pareto GF(2³²) tối thiểu hóa đồng thời 5 mục tiêu: XOR, `c_mult`, độ sâu XOR, CNOT count và CNOT depth. Kết quả gồm **77 điểm không bị trội**. Có 262.341 theta GA không trùng dataset được tính CNOT; các theta dataset dùng số đo đã có.

## 5. Runtime và giới hạn so sánh

| Thí nghiệm | Dataset | ML | GA | Tổng |
|---|---:|---:|---:|---:|
| 32×32 GF(2⁸), pipeline cơ sở | 156,571 giây | 0,307 giây | 48,495 giây | 205,374 giây |
| 32×32 GF(2³²), pipeline cơ sở | 96,366 giây | 0,362 giây | 410,497 giây | 507,236 giây |
| 32×32 GF(2³²), thí nghiệm mở rộng | — | 0,364 giây | 10.780,566 giây | 25.988,445 giây |

Lần chạy mở rộng GF(2³²) còn có 94,778 giây khuếch tán chính xác và 15.109,383 giây tính CNOT/Pareto. Đây là khối lượng lớn hơn nhiều so với các pipeline cơ sở, nên tổng runtime không phải benchmark cùng khối lượng. Runtime của notebook 4×4 GF(2⁸) không được lưu dưới dạng tệp số liệu riêng, vì vậy không đưa vào bảng so sánh thời gian.

## 6. Giới hạn và diễn giải

- `n_eigenvalues` được tính trong pipeline gốc GF(2⁸), nhưng chưa có phép tính tương đương trên GF(2³²). Vét cạn \(2^{32}\) giá trị trường cho từng ma trận không thực tế; feature này không có trong mô hình ML GF32.
- `eigenvalue_hits_32sample` của 32×32 GF(2⁸) là phép đo lấy mẫu, không tương đương với `n_eigenvalues` chính xác của notebook gốc.
- Feature khuếch tán w=2/3 của GF(2⁸) là ước lượng bằng lấy mẫu; chỉ kết quả GF(2³²) trong pipeline mở rộng được tính chính xác.
- `xor_count` cộng chi phí theo hàng, không tối ưu chia sẻ biểu thức XOR giữa các hàng. Chi phí và độ sâu phụ thuộc cách chuyển ma trận thành mạch.
- Kết quả GA và Pareto phản ánh cấu hình/chỉ số đã chọn, không phải chứng minh nghiệm tối ưu toàn cục.

## 7. Ba file pipeline được giữ

| File | Cấu hình |
|---|---|
| `mds_pipeline_v4.ipynb` | 4×4 GF(2⁸), pipeline gốc |
| `run_mds32_GF8_pipeline.py` | 32×32 GF(2⁸) |
| `run_mds32_GF2_32_extended.py` | 32×32 GF(2³²), khuếch tán chính xác, GA mở rộng và Pareto |

Hai script Python và notebook sẽ cập nhật CSV hợp nhất khi dữ liệu của các cấu hình có sẵn. Các CSV chi tiết và checkpoint vẫn được giữ trong `data/`; báo cáo tổng hợp này là báo cáo duy nhất.
