# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc trong repo này. Trả lời người dùng bằng **tiếng Việt**; thuật ngữ kỹ thuật giữ tiếng Anh.

## Project

**OrbitShip**: phát hiện tàu từ ảnh vệ tinh quang học bằng Ultralytics **YOLO26-OBB** trên **DOTA v1.0**, rồi chứng minh mô hình đủ nhẹ để chạy on-board (nén INT8, đo độ trễ CPU, tính băng thông downlink tiết kiệm). Đây là project chuẩn bị phỏng vấn thực tập VinSPACE.

**Nguồn sự thật:** `OrbitShip - Phân tích và hướng dẫn thực hiện.md`. Thiết kế thí nghiệm ở §7, benchmark ở §8, lộ trình từng bước ở §9. Đọc mục liên quan trước khi làm một bước.

## Môi trường

- **Train / đánh giá:** Google Colab, GPU T4. Dữ liệu, checkpoint và kết quả lưu trên Google Drive (Colab có thể ngắt bất cứ lúc nào).
- **Đo độ trễ:** CPU laptop Windows của người dùng, **không đo trên Colab** (CPU Colab thay đổi giữa các phiên).
- **Fallback:** nếu YOLO26 lỗi thì chuyển sang YOLO11-OBB.

## Bố cục repo

```
configs/      # yaml dataset (ship_harbor.yaml, ...)
notebooks/    # notebook Colab, đặt tên theo bước: 00_setup.ipynb, 01_explore.ipynb, ...
scripts/      # script đánh số theo bước: 01_stats.py, 02_split_filter.py, ...
demo/         # app Gradio
results/
  tables/     # CSV kết quả (một file cho mỗi bảng A/B/C)
  figures/    # histogram, đường PR, ảnh lỗi, biểu đồ downlink vs recall
slides/
README.md
```

Giữ đúng bố cục này. Không commit dữ liệu, trọng số (`*.pt`, `*.onnx`, thư mục OpenVINO) hay ảnh DOTA vào git.

## Cách làm việc

- **Người dùng quyết định "làm gì và vì sao"; Claude lo "code thế nào".** Không tự chọn ngưỡng tin cậy, tập đánh giá, cách đo hay siêu tham số khác với tài liệu hướng dẫn. Nếu cần quyết định mới thì hỏi.
- **Mỗi lần một bước** của §9. Không làm gộp nhiều bước.
- Sau khi viết code, **giải thích các phần và tham số quan trọng**, vì người dùng phải trình bày lại khi phỏng vấn.
- Mỗi bước kèm một cách **kiểm tra bằng mắt** (vẽ lại nhãn, vẽ OBB, chồng GeoJSON lên ảnh). Lỗi ML thường không báo lỗi.
- **Không bịa số liệu.** README, slide và bảng chỉ dùng con số có trong `results/tables/`. Thiếu số thì để trống và ghi chú.
- **Phân tích lỗi** (chọn và chú thích ví dụ báo nhầm / bỏ sót) là phần người dùng tự làm. Claude chỉ chuẩn bị công cụ và ảnh.
- **Thư viện thay đổi nhanh.** Trước khi dùng tham số export/train/val, đối chiếu với phiên bản `ultralytics` đang cài (docs hoặc source), không dựa vào trí nhớ. Khi gặp lỗi, hỏi phiên bản.
- Đề xuất commit sau mỗi bước chạy được; chỉ commit khi người dùng đồng ý.

## Quy ước kỹ thuật cần giữ

**Dữ liệu**
- Trong `DOTAv1.yaml`, `ship` = index **1** và `harbor` = index **7**. Dataset chuyên biệt đổi lại thành `ship` = 0 và `harbor` = 1.
- Cắt tile 1024, gap 200, tỉ lệ 1.0. Tập train giữ thêm tile không có tàu bằng khoảng 15% số tile có tàu; **tập val giữ toàn bộ tile**.
- Tập test của DOTA không có nhãn công khai, nên **đánh giá trên val, ở mức tile**. Luôn ghi rõ điều này.
- E0 (pretrained 15 lớp) phải đánh giá trên tập val đã cắt **đủ 15 lớp**, không dùng tập đã lọc.

**Huấn luyện**
- `imgsz=1024` (không giảm xuống 640), `seed=0`. Augmentation cho phép xoay mọi góc (`degrees=180`) và lật dọc/ngang.
- Khoảng 80 epoch, `patience=20`. `project` trỏ vào Drive và resume được khi Colab ngắt.

**Export và benchmark**
- Mỗi bản export (ONNX FP32, OpenVINO FP16, OpenVINO INT8) nằm ở **thư mục riêng**, không ghi đè nhau.
- **Dữ liệu hiệu chỉnh INT8 lấy từ train, không lấy từ val.** Ultralytics có thể mặc định lấy từ split val, nên phải kiểm tra và ép dùng train (tham số chọn split nếu có, hoặc một yaml riêng).
- Đo độ trễ: batch 1, tile 1024, khởi động 10 lần, đo 100 lần. Báo median, p90, FPS và dung lượng file; ghi CPU và phiên bản thư viện.

**Hậu xử lý và địa lý**
- Chiều dài tàu = **cạnh dài hơn** của OBB × GSD. Không mặc định `w` là cạnh dài.
- Kết quả OBB là **hướng trục (0–180°)**, không phải hướng đi.
- Ultralytics hiểu mảng numpy là **BGR**. Ảnh 16-bit phải kéo dãn về 8-bit trước khi dự đoán.
- Ảnh lớn: đọc theo cửa sổ bằng rasterio, đổi tọa độ hộp về ảnh gốc, gộp hộp trùng ở vùng overlap bằng IoU đa giác (shapely). Chiều dài theo mét chỉ đúng khi CRS tính bằng mét (UTM).

## Đã xác minh ở Bước 0 (Colab, 2026-12-08)

- Môi trường: `ultralytics` 8.4.230, torch 2.14.1 + CUDA 13.0, Python 3.13, Tesla T4. Colab có 2 CPU và 12,7 GB RAM.
- `yolo26n-obb.pt`: ship = 1, harbor = 7. Checkpoint có `train_args`: `data=DOTAv1.yaml`, `imgsz=1024`, `epochs=100`, `batch=32`, `degrees=180`, `scale=0.9`, `flipud=0.5`, `fliplr=0.5`; được train bằng ultralytics 8.3.222.
- Bản 8.4.230 có tham số `quantize` (dùng cho INT8 thay `int8`), `tile` và `tile_overlap`. Đọc docs/source trước khi dùng.
- `xywhr`: góc `r` có thể âm và `w` có thể là cạnh ngắn. Luôn tính cạnh dài và hướng trục từ 4 góc.

## Rủi ro đã biết (ghi vào README)

- Trọng số pretrained YOLO-OBB đã train trên DOTAv1. `train_args` ghi `DOTAv1.yaml` (không phải bản trainval), nên nhiều khả năng **không** train trên val. Nhưng file yaml nằm trên máy của người train và có thể đã bị sửa, nên chưa chắc chắn. Nếu val đã bị học, E0/E1/E2 trên val sẽ cao hơn thực tế; E3 (HRSC2016) hoặc nộp kết quả lên server test DOTA là cách kiểm chứng độc lập.
- Giấy phép: DOTA chỉ dùng cho học thuật; Ultralytics theo AGPL-3.0.
- Domain gap (ảnh Google Earth vs cảm biến thật); Sentinel-2 (GSD 10 m) quá thô cho tàu nhỏ.
