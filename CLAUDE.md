# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc trong repo này. Trả lời người dùng bằng **tiếng Việt**; thuật ngữ kỹ thuật giữ tiếng Anh.

## Project

**OrbitShip**: phát hiện tàu từ ảnh vệ tinh quang học bằng Ultralytics **YOLO26-OBB** trên **DOTA v1.5**, rồi chứng minh mô hình đủ nhẹ để chạy on-board (nén INT8, đo độ trễ CPU, tính băng thông downlink tiết kiệm). Đây là project chuẩn bị phỏng vấn thực tập VinSPACE.

**Nguồn sự thật:** `OrbitShip - Phân tích và hướng dẫn thực hiện.md`. Thiết kế thí nghiệm ở §7, benchmark ở §8, lộ trình từng bước ở §9. Đọc mục liên quan trước khi làm một bước.

**Trạng thái (2026-12-12):** xong Bước 0–5 (E0, E1, E2 đã đánh giá và commit). Bước 6 đang làm: notebook và script đã viết, **chưa có kết quả**.

## Môi trường

- **Train / đánh giá:** Google Colab, GPU T4. Dữ liệu, checkpoint và kết quả lưu trên Google Drive (Colab có thể ngắt bất cứ lúc nào).
- **Đo độ trễ:** CPU laptop Windows của người dùng, **không đo trên Colab** (CPU Colab thay đổi giữa các phiên). Máy: i7-12650H, 15,7 GB RAM, Python 3.13. Đo trong `.venv` riêng ghim `ultralytics==8.4.230` (bản cài sẵn trên máy là 8.3.234); lệnh tạo ở đầu `scripts/06_benchmark_cpu.py`.
- **Fallback:** nếu YOLO26 lỗi thì chuyển sang YOLO11-OBB.

## Bố cục repo

```
configs/      # yaml dataset: ship_v15.yaml, e0_val_v15.yaml, e0_val_v10.yaml (đường dẫn Colab cục bộ)
notebooks/    # notebook Colab theo bước: 00_setup, 01_explore, 02_split_filter, ...  (commit kèm output)
scripts/      # script chạy trên laptop, đánh số theo bước: 06_benchmark_cpu.py, ...
weights/      # model đã export, tải từ Drive về để đo tốc độ (gitignore)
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

## Quy trình notebook (Colab ↔ repo)

- Claude **không chạy được Colab**. Mỗi bước: Claude viết notebook → người dùng chạy trên Colab → tải notebook (có output) và các file kết quả về **thư mục gốc repo** → Claude chuyển vào đúng chỗ (`notebooks/`, `results/tables/`, `results/figures/`, `configs/`) rồi đọc output để phân tích.
- Sinh notebook bằng một script Python nhỏ trong scratchpad (tránh lỗi escape JSON), rồi kiểm tra cú pháp mọi ô code bằng `ast.parse`. Khi thêm ô vào notebook đã chạy, **giữ nguyên output cũ**.
- Mọi notebook: mount Drive, `PROJECT = /content/drive/MyDrive/orbitship`, ghim `ultralytics==8.4.230`, ghi bảng vào `results/tables/` và hình vào `results/figures/` trên Drive.
- Đặt tên file kết quả theo số bước: `01_*.csv`, `02_*.jpg`, …
- Biểu đồ: theo skill dataviz, kèm chú thích và nhãn trực tiếp. Màu theo model: E0 `#257de0`, E1 `#f47230`, E2 `#00b894`. Biểu đồ một chuỗi dùng `#257de0`.
- CSV mà người dùng mở bằng Excel để điền: ghi `sep=';', decimal=',', encoding='utf-8-sig'` (Excel trên máy dùng locale này). Excel đang mở thì file bị khóa.
- Trước khi commit notebook, kiểm tra output có lộ ID thư mục Drive không; nếu có thì thay bằng `REDACTED`.

## Quy ước kỹ thuật cần giữ

**Dữ liệu**
- Trong `DOTAv1.yaml` và `DOTAv1.5.yaml`, `ship` = index **1**, `harbor` = index **7** (v1.5 thêm `container crane` = 15; 15 lớp đầu trùng thứ tự v1.0). Dataset chuyên biệt đổi lại thành `ship` = 0 và `harbor` = 1.
- Cắt tile 1024, gap 200, tỉ lệ 1.0 bằng `ultralytics.data.split_dota.split_images_and_labels`. Tập train giữ thêm tile nền (không có ship/harbor) bằng 15% số tile dương, chọn ngẫu nhiên seed 0; **tập val giữ toàn bộ tile**.
- Tập test của DOTA không có nhãn công khai, nên **đánh giá trên val, ở mức tile**. Luôn ghi rõ điều này.
- E0 (pretrained 15 lớp) phải đánh giá trên tập val đã cắt **đủ 15 lớp**, không dùng tập đã lọc.

**Huấn luyện**
- `imgsz=1024` (không giảm xuống 640), `seed=0`. Augmentation phải đặt **tường minh** (mặc định Ultralytics tắt xoay và lật dọc): `degrees=180`, `flipud=0.5`, `fliplr=0.5`. `scale=0.9` như model pretrained (**chốt 2026-12-09**). `batch`: E1 (n) = 16, E2 (s) = 8; nếu OOM thì giảm một nửa và ghi lại. `max_det=1000` cả khi train.
- Khoảng 80 epoch, `patience=20`. `project` trỏ vào Drive và resume được khi Colab ngắt.

**Export và benchmark**
- Mỗi bản export (ONNX FP32, OpenVINO FP16, OpenVINO INT8) nằm ở **thư mục riêng**, không ghi đè nhau.
- **Dữ liệu hiệu chỉnh INT8 lấy từ train, không lấy từ val.** Ở 8.4.230, `quantize=8` mặc định lấy split val, và `fraction` chỉ lấy các file **đầu danh sách** (không ngẫu nhiên). Vì vậy dùng `calib.yaml` riêng trỏ vào 658 tile train chọn ngẫu nhiên seed 0 (20%).
- Đo độ trễ: batch 1, tile 1024, khởi động 10 lần, đo 100 lần. Báo median, p90, FPS và dung lượng file; ghi CPU và phiên bản thư viện. Laptop dao động mạnh khi chạy thử, nên đo 3 vòng, nghỉ 15 giây giữa hai model, cắm sạc và đóng ứng dụng nặng.
- Đánh giá AP giữa các bản export phải cùng cài đặt: `rect=False` (bản export bị ép như vậy), `max_det=1000`.
- `best.pt` lưu ở FP16, nên so dung lượng với **ONNX FP32**, không so với `best.pt`. OpenVINO trên CPU laptop chạy FP32, nên bản FP16 không nhanh hơn FP32.

**Hậu xử lý và địa lý**
- Chiều dài tàu = **cạnh dài hơn** của OBB × GSD. Không mặc định `w` là cạnh dài.
- Kết quả OBB là **hướng trục (0–180°)**, không phải hướng đi.
- Ultralytics hiểu mảng numpy là **BGR**. Ảnh 16-bit phải kéo dãn về 8-bit trước khi dự đoán.
- Ảnh lớn: đọc theo cửa sổ bằng rasterio, đổi tọa độ hộp về ảnh gốc, gộp hộp trùng ở vùng overlap bằng IoU đa giác (shapely). Khi predict trên tile, truyền `iou=0.7, max_det=1000` để khớp với lúc val (predict mặc định `iou=0.5`). Chiều dài theo mét chỉ đúng khi CRS tính bằng mét (UTM).

## Quyết định đã chốt

- **Dataset chính: DOTA v1.5** (chốt 2026-12-09, sau notebook 01 mục 10). Cùng ảnh với v1.0, chỉ thêm nhãn cho tàu v1.0 bỏ sót. Train E1/E2 trên v1.5.
- **DOTA v1.0 chỉ dùng cho E0** (model pretrained train trên v1.0): E0 đánh giá trên val đã cắt tile của **cả v1.0 và v1.5**. Bước 2 vì vậy cắt train+val của v1.5 và val của v1.0.
- Đánh giá E0 trên v1.5 (16 lớp) bằng model 15 lớp: bỏ nhãn `container crane`, kiểm tra thứ tự 15 lớp đầu trùng với model.
- Thí nghiệm E0–E4 theo §7.2 (E3 = HRSC2016).
- **FAIR1M Fishing Boat, ShipRSImageNet** là **hướng mở rộng** ở §10.5, chỉ làm sau khi xong bản cốt lõi.
- Recall theo kích thước: nhóm dưới 20 / 20–60 / trên 60 px, luôn kèm số tàu `n` (trên ảnh gốc v1.5 val: 456 tàu dưới 20 px, 47 dưới 10 px; ở mức tile thì dùng `n` trong `05_recall_by_size.csv`).
- **Ngưỡng riêng của ship** (xem Bước 3) áp dụng cho mọi phép tính tại một ngưỡng: bảng A, recall theo cỡ, phân tích lỗi. Đã chốt, không hỏi lại.
- **E1 là ứng viên on-board** (E2 chỉ hơn chút mà nặng hơn nhiều). Chốt chính thức sau khi có số Bước 6.
- **Bước 6 đo thêm E1 không NMS** (`nms=False`), cả AP lẫn tốc độ, để tách tác động của việc nén và của việc bỏ NMS. Không cần train lại.

## Đã xác minh ở Bước 0 (Colab, 2026-12-08)

- Môi trường: `ultralytics` 8.4.230, torch 2.14.1 + CUDA 13.0, Python 3.13, Tesla T4. Colab có 2 CPU và 12,7 GB RAM.
- `yolo26n-obb.pt`: ship = 1, harbor = 7. Checkpoint có `train_args`: `data=DOTAv1.yaml`, `imgsz=1024`, `epochs=100`, `batch=32`, `degrees=180`, `scale=0.9`, `flipud=0.5`, `fliplr=0.5`; được train bằng ultralytics 8.3.222.
- Bản 8.4.230 có tham số `quantize` (dùng cho INT8 thay `int8`), `tile` và `tile_overlap`. Đọc docs/source trước khi dùng.
- `xywhr`: góc `r` có thể âm và `w` có thể là cạnh ngắn. Luôn tính cạnh dài và hướng trục từ 4 góc.

## Đã xác minh ở Bước 1 (dữ liệu DOTA v1.0 của Ultralytics)

- `DOTAv1.yaml` trong gói: `train: images/train`, `val: images/val`. Zip 1,99 GB, lưu tại `MyDrive/orbitship/data/DOTAv1.zip`, giải nén ra `/content/datasets/DOTAv1` (notebook 01) hoặc `/content/datasets/dota10/DOTAv1` (từ notebook 02).
- Ảnh là `.jpg` (train 1.411, val 458, test 937). Nhãn YOLO-OBB chuẩn hóa [0, 1] ở `labels/{train,val}`. Nhãn gốc DOTA (có dòng `gsd:` và cờ `difficult`) ở `labels/{train,val}_original`.
- Ship: 28.068 (train) và 8.960 (val), là lớp đông nhất. Cạnh dài trung vị khoảng 42 px; **không có tàu dưới 10 px** (v1.0 không gán nhãn vật thể rất nhỏ); dưới 20 px chỉ có 3,7% (train) và 0,7% (val). Tỉ lệ dài/rộng trung vị 2,8.
- Phân bố tàu rất lệch: 23% số ảnh có tàu; một ảnh val chứa 1.315/8.960 tàu (~15%).
- Nhãn YOLO của Ultralytics **giữ cả tàu `difficult`** (583 ở train, 99 ở val), nên AP tự đo không so trực tiếp được với chuẩn DOTA.
- GSD có ở 432/434 ảnh có tàu, trung vị 0,27 m. Chiều dài tàu v1.0: trung vị 10,4 m (p10 7,0 m, p90 18,9 m); 6–12 m chiếm 62%.
- Đỉnh góc 0°: do vài bến du thuyền có cầu tàu song song trục ảnh (5 ảnh chiếm 67%), không phải lỗi nhãn.
- DOTA v1.5 (`DOTAv1.5.yaml`): cùng 1.411/458 ảnh, 16 lớp (thêm `container crane`), ship vẫn = 1. Ship: 32.973 (train) và 10.765 (val). Tàu dưới 20 px ở val tăng từ 59 lên 456; dưới 10 px chỉ 47. Zip ở `MyDrive/orbitship/data/DOTAv1.5.zip`, giải nén ra `/content/datasets/dota15/DOTAv1.5`.
- Đối chiếu từng tàu (val): v1.5 có 1.766 tàu mới, chỉ bỏ 9 tàu của v1.0. **v1.0 bỏ sót khoảng 15% tàu 20–60 px.** Nhãn v1.5 cũng có nhiễu (P0801: có thể là ô tô bị gán `ship`).

## Đã xác minh ở Bước 2 (cắt tile, 2026-12-09)

- 15 lớp đầu của v1.5 trùng v1.0; val v1.0 và v1.5 ra **cùng 5.297 tile**.
- Train v1.5: 15.749 tile từ 1.411 ảnh; 2.863 tile dương, 12.886 tile nền, giữ 429 → `ship_v15/train` = 3.292 tile. Val: 5.297 tile (983 có ship/harbor).
- Số ship sau cắt tile **tính cả bản trùng do overlap**: 67.098 (train), 21.784 (val v1.5), 18.537 (val v1.0), khoảng gấp 2 số tàu trên ảnh gốc. Metric ở mức tile đếm trùng; `n` theo kích thước phải lấy từ chính lần đánh giá.
- `tar` 2,21 GB; cắt tile mất khoảng 5 phút trên Colab.

## Đã xác minh ở Bước 3 (E0, 2026-12-09)

- **`max_det`:** ở 8.4.230, nếu không truyền thì val tự nâng giới hạn lên số vật thể lớn nhất trong một tile; truyền tường minh thì giữ nguyên. Đặt 300 làm AP50 ship giảm 0,065 (v1.0) và 0,058 (v1.5). **Mọi lần val (E0–E2) dùng `max_det=1000`.** Một tile chứa tối đa 513 ship. 5 tile có hơn 1000 vật thể đều là bãi xe (P2689) và không có tàu.
- **NMS (sửa 2026-12-11, đọc source 8.4.230):** `nms` mặc định None nên YOLO26 **có chạy NMS** (val `iou=0.7`, predict `iou=0.5`); chỉ `nms=False` mới dùng nhánh không cần NMS. E0–E2 đều đo ở chế độ có NMS. YOLO26 học cả hai nhánh cùng lúc nên `best.pt` có sẵn cả hai. Phần chữ trong notebook 03 và 05 còn ghi "YOLO26 không dùng NMS": **câu đó sai**, số liệu vẫn đúng. `conf` mặc định khi val OBB là 0,01.
- P/R của `results.summary()` được đọc tại **một ngưỡng confidence chung** làm F1 trung bình của mọi lớp cao nhất. **Đã chốt (2026-12-09): bảng (A) báo P/R tại ngưỡng confidence riêng của ship** (ngưỡng làm F1 của riêng lớp ship cao nhất), cho mọi dòng E0–E3. Ngưỡng này được chọn trên val nên P/R hơi lạc quan; chỉ dùng để so sánh model, không phải ngưỡng triển khai. Code tính ở mục 6 notebook 03.
- E0 lớp ship (max_det 1000): v1.0 AP50 0,955 / AP50-95 0,620; v1.5 AP50 0,890 / AP50-95 0,571. Precision trên v1.5 cao hơn, recall thấp hơn, đúng như dự đoán về nhãn thiếu. Số đầy đủ ở `results/tables/03_e0_ship_harbor.csv`.
- Val v1.5 có 73.504 `small vehicle` (v1.0: 10.579), nên các tile đông vật thể chủ yếu là bãi xe.
- Tile P1288 (Bước 2): hộp ship nằm sát mép trên, bị cắt gọn (29,7 × 18 px). Không phải lỗi.

## Đã xác minh ở Bước 4 (train E1/E2, 2026-12-10)

- Cả hai chạy hết 80 epoch trên Colab T4, không OOM (batch 16 và 8), không overfit. E1 tốt nhất ở epoch 68, 5,71 giờ, `best.pt` 5,7 MB. E2 tốt nhất ở epoch 69, 7,12 giờ, 21,5 MB.
- Số ở `results/tables/04_*.csv`. mAP trong đó là trung bình **cả hai lớp** (ship và harbor), không so với AP của riêng ship.

## Đã xác minh ở Bước 5 (đánh giá, 2026-12-11)

Lớp ship, val v1.5, mức tile, n = 21.784 (`05_table_a.csv`):

| Model | AP50 | AP50-95 | P | R | Ngưỡng |
|---|---|---|---|---|---|
| E0 | 0,890 | 0,571 | 0,947 | 0,854 | 0,296 |
| E1 | 0,943 | 0,602 | 0,946 | 0,905 | 0,485 |
| E2 | 0,953 | 0,630 | 0,947 | 0,917 | 0,521 |

Recall theo cạnh dài (`05_recall_by_size.csv`):

| Model | < 20 px (n = 664) | 20–60 px (n = 16.789) | > 60 px (n = 4.331) |
|---|---|---|---|
| E0 | 0,128 | 0,868 | 0,911 |
| E1 | 0,319 | 0,927 | 0,908 |
| E2 | 0,328 | 0,934 | 0,937 |

- **E1 hơn E0 nhờ recall**, precision giữ nguyên. Khoảng 90% số tàu tìm thêm được nằm ở nhóm 20–60 px, đúng nhóm v1.0 thiếu nhãn. Vì E0 train trên v1.0, một phần mức tăng là do học theo nhãn v1.5.
- **E2 hơn E1 chủ yếu ở AP50-95** (hộp khít hơn) và tàu lớn; gần như không giúp gì ở tàu dưới 20 px.
- Lỗi của E1: 2.083 bỏ sót (1.253 điểm dưới ngưỡng, 723 không thấy, 107 hộp lệch); 1.133 báo nhầm (971 nền, 141 lệch hộp, 12 trùng, 9 nhầm harbor).
- AP của Ultralytics dùng probiou; phân tích lỗi dùng IoU đa giác ≥ 0,5. Hai cách cho P/R lệch dưới 0,001.
- Ảnh đông nhất P0897 chiếm khoảng 12% số tàu (mức tile); bỏ ảnh này thì recall giảm dưới 0,011 và thứ hạng model không đổi.
- Người dùng đã chú thích 10 ô lỗi: vài báo nhầm có thể là tàu thật thiếu nhãn; bỏ sót do tàu quá nhỏ hoặc ảnh tối, mờ. **10 ô này được chọn có chủ đích, không suy ra tỉ lệ.**

## Bước 6 (export và nén, đang làm)

- `notebooks/06_export_int8.ipynb` (Colab): xuất model và đo AP, kết quả trung gian ở Drive `runs/06_export/` (chạy lại được khi Colab ngắt). Bản xuất: E1 ONNX FP32, E1 OpenVINO FP16, E1 và E2 OpenVINO INT8, E1 INT8 không NMS.
- `scripts/06_benchmark_cpu.py` (laptop): giải nén `orbitship_06_laptop.zip` vào `weights/06_export/` rồi chạy. Ghi `06_latency.csv`, `06_table_b.csv`, `06_cpu_env.json`.
- Phiên bản ghim: openvino 2026.1.0, nncf 3.5.0, onnx 1.21.0, onnxruntime 1.26.0.
- Output của bản có NMS là thô `(1, 7, 21504)`, NMS chạy ngoài model nên **độ trễ phải tính cả hậu xử lý**. Với `nms=False`, `max_det` bị đóng cứng lúc xuất.

## Dữ liệu trên Drive và Colab

| Gì | Drive (`MyDrive/orbitship/`) | Colab cục bộ (`/content/datasets/`) |
|---|---|---|
| DOTA v1.0 / v1.5 gốc | `data/DOTAv1.zip`, `data/DOTAv1.5.zip` | `dota10/DOTAv1`, `dota15/DOTAv1.5` |
| Tile đã cắt (Bước 2) | `data/obb_tiles_v15.tar` | `obb/{ship_v15, e0_val_v15, e0_val_v10}` |
| Yaml dataset | `configs/*.yaml` | (đường dẫn trong yaml trỏ vào `/content/datasets/obb/...`) |
| Runs (train/val) | `runs/` | — |

- Ba dataset ở `obb/` dùng chung ảnh tile qua **hard link** (v1.0 và v1.5 cùng ảnh, cùng cửa sổ cắt). `tar` giữ hard link. Notebook sau Bước 2 chỉ cần `tar -xf obb_tiles_v15.tar -C /content/datasets`.
- Tên tile `{ảnh}__1024__{x}___{y}.jpg`, với `(x, y)` là góc trên trái trong ảnh gốc (dùng lại ở Bước 7).
- Công cụ cắt tile: tile nền vẫn có ảnh nhưng **không có file nhãn**; giữ vật thể khi IoF ≥ 0,7 và cắt gọn tọa độ vào tile; ảnh nhỏ hơn 1024 giữ nguyên kích thước (không pad).
- `ship_v15`: train = tile dương + 15% tile nền; val = toàn bộ tile. E0 dataset: `train` trong yaml trỏ tạm vào `images/val` (Ultralytics bắt buộc có khóa `train`).

## Rủi ro đã biết (ghi vào README)

- Trọng số pretrained YOLO-OBB đã train trên DOTAv1. `train_args` ghi `DOTAv1.yaml` (không phải bản trainval), nên nhiều khả năng **không** train trên val. Nhưng file yaml nằm trên máy của người train và có thể đã bị sửa, nên chưa chắc chắn. Nếu val đã bị học, E0/E1/E2 trên val sẽ cao hơn thực tế; E3 (HRSC2016) hoặc nộp kết quả lên server test DOTA là cách kiểm chứng độc lập.
- Giấy phép: DOTA chỉ dùng cho học thuật; Ultralytics theo AGPL-3.0.
- Domain gap (ảnh Google Earth vs cảm biến thật); Sentinel-2 (GSD 10 m) quá thô cho tàu nhỏ.
- DOTA (kể cả v1.5) gần như không có tàu dưới 10 px, và chủ yếu là du thuyền: model không phù hợp cho tàu cá nhỏ ở GSD ≥ 1 m.
- Nhiễu nhãn: thuyền nhỏ bị thiếu nhãn (v1.0 bỏ sót ~15% tàu 20–60 px); tàu trên cạn vẫn gán `ship`; vài nhãn v1.5 đáng ngờ. Vài báo nhầm có confidence cao của E1 có thể là tàu thật thiếu nhãn (Bước 5), nên precision thật có thể cao hơn số đo.
- Tập val bị vài ảnh bến đông chi phối (một ảnh ~15% số tàu val v1.0; ở mức tile v1.5 là ~12%).
