# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, gồm 86 box `car`, 7 box `truck` và 12 box `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `py tools/al.py init --seed 42` để chọn 20 ảnh từ 7 đoạn ghi trong pool, mỗi đoạn 2–3 ảnh. Các ảnh cùng đoạn cách nhau ít nhất 3 giây để tập train ban đầu có nhiều cảnh và giảm ảnh gần trùng.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) `N/A`. Tôi dùng hướng dẫn gán nhãn của bài và không ghi nhận quy ước bổ sung.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.699 | 0.837 | 0.781 | 0.808 | 0.877 | 0.465 | 0.754 |
| round0 | 20 | 0.747 | 0.842 | 0.810 | 0.825 | 0.929 | 0.613 | 0.701 |
| round1 | 35 | 0.778 | 0.878 | 0.819 | 0.847 | 0.929 | 0.714 | 0.690 |
| round2 | 50 | 0.794 | 0.870 | 0.829 | 0.849 | 0.940 | 0.685 | 0.757 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 60 / 3 / 0 / 4 / 9 | `d19_207.jpg`, điểm bất định 0,9672. Xe bị cắt ở mép trái và các xe đỗ bên phải bị bóng râm hoặc vật cản che một phần. Các chi tiết nhận dạng có thể khó thấy. |
| round2 | 15/15 | 33 / 0 / 3 / 1 / 9 | `d19_133.jpg`, điểm bất định 0,8272. Ảnh ngược sáng, có bóng cây và phản chiếu trên kính. Các yếu tố này có thể làm mờ đường viền xe tải và các xe ở xa. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,699 (baseline) lên 0,794 (round2). AP50 `car` tăng từ 0,877 lên 0,940, `truck` từ 0,465 lên 0,685 và `pedestrian` từ 0,754 lên 0,757.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? So với baseline, `truck` tăng nhiều nhất (+0,220) và vẫn có AP50 thấp nhất ở round2 (0,685). Trong 50 ảnh train cuối có 17 box `truck` và 126 box `car`. Số ví dụ xe tải ít hơn có thể hạn chế khả năng học, còn bộ test chỉ có 7 box `truck` nên vài lỗi cũng ảnh hưởng rõ đến AP50.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Ở round2, model bỏ sót `truck` trong `d19_042.jpg`, có thể vì xe ở xa và chiếm ít pixel. Trong `d19_253.jpg`, model nhận người đạp xe bị cắt ở mép phải là `pedestrian` (độ tin cậy 0,557), có thể vì phần xe đạp chỉ hiện một phần.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 lấy mẫu rải đều theo đoạn ghi với seed 42. Vòng 1 và 2 ưu tiên ảnh có dự đoán bất định, như xe cắt mép ở `d19_207.jpg` hoặc cảnh ngược sáng ở `d19_133.jpg`. Các ảnh này tập trung hơn vào những tình huống model còn gặp khó.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ đại diện cho một số tuyến đường, góc nhìn và điều kiện ánh sáng. Ảnh trong cùng đoạn có thể giống nhau, nên khó suy rộng mức tăng mAP50 sang cảnh khác. Với 7 box `truck`, chỉ vài lỗi cũng có thể làm AP50 lớp này thay đổi rõ.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round2 vì đã hoàn thành hai vòng active learning theo yêu cầu. Nếu có thêm hai giờ, tôi sẽ rà lỗi `truck` và `pedestrian`, duyệt các ảnh model đã chọn cho round3, rồi train và đo lại với cùng cấu hình và bộ test đã chốt.
