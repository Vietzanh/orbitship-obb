# OrbitShip — Phát hiện tàu từ ảnh vệ tinh, đủ nhẹ để chạy trên vệ tinh

> **On-board Ship Detection from Satellite Imagery with Oriented Bounding Boxes**
> Tài liệu định hướng cho project chuẩn bị phỏng vấn thực tập VinSPACE (12/2026).
> Cách dùng: phần 1–8 để **hiểu** project. Phần 9 là **lộ trình làm theo kiểu vibe code**: mỗi bước có mục tiêu, prompt gợi ý cho AI, và cách kiểm tra AI làm đúng hay chưa.
> "OrbitShip" là tên làm việc, đổi tùy ý.

---

## Mục lục

0. [Tóm tắt một trang](#0-tóm-tắt-một-trang)
1. [Vấn đề project nhắm tới](#1-vấn-đề-project-nhắm-tới)
2. [Mục đích, phạm vi và tiêu chí thành công](#2-mục-đích-phạm-vi-và-tiêu-chí-thành-công)
3. [Kiến thức nền cần nắm](#3-kiến-thức-nền-cần-nắm)
4. [Kiến trúc: các phần và mục đích từng phần](#4-kiến-trúc-các-phần-và-mục-đích-từng-phần)
5. [Dữ liệu](#5-dữ-liệu)
6. [Input và output](#6-input-và-output)
7. [Mô hình và thiết kế thí nghiệm](#7-mô-hình-và-thiết-kế-thí-nghiệm)
8. [Benchmark](#8-benchmark)
9. [Lộ trình thực hiện (vibe code)](#9-lộ-trình-thực-hiện-vibe-code)
10. [Hướng mở rộng](#10-hướng-mở-rộng)
11. [Hạn chế và rủi ro](#11-hạn-chế-và-rủi-ro)
12. [Câu hỏi phỏng vấn có thể gặp](#12-câu-hỏi-phỏng-vấn-có-thể-gặp)
13. [Checklist hoàn thành](#13-checklist-hoàn-thành)
14. [Tài liệu tham khảo](#14-tài-liệu-tham-khảo)

---

## 0. Tóm tắt một trang

| Mục | Nội dung |
|---|---|
| **Bài toán** | Từ ảnh vệ tinh quang học, tìm tất cả các tàu, khoanh mỗi tàu bằng **hộp chữ nhật xoay (OBB)**, rồi trả về vị trí địa lý, kích thước ước lượng và hướng trục tàu. |
| **Vì sao quan trọng** | Giám sát chủ quyền biển, chống đánh bắt bất hợp pháp (IUU), logistics cảng. Vệ tinh chụp nhiều hơn khả năng tải xuống, nên xử lý ngay trên vệ tinh (on-board) giúp chỉ gửi về những gì có giá trị. |
| **Mục đích** | (1) Có một detector tàu OBB chạy được; (2) chứng minh bằng số đo rằng nó đủ nhẹ cho phần cứng biên (edge); (3) có demo trực quan và câu chuyện gắn với nhu cầu của VinSPACE. |
| **Dataset chính** | **DOTA v1.5** (cùng ảnh với v1.0, nhãn đầy đủ hơn; lớp `ship`, `harbor`). Tùy chọn: HRSC2016, ShipRSImageNet. Mở rộng: FAIR1M (tàu cá châu Á); SAR: SSDD, HRSID, xView3-SAR. |
| **Mô hình** | Ultralytics **YOLO26-OBB** (mới nhất, hướng tới edge) hoặc YOLO11-OBB (như trong cẩm nang); bản `n` và `s`. |
| **Input** | Ảnh vệ tinh RGB (ảnh thường hoặc GeoTIFF lớn), cắt thành tile 1024×1024. |
| **Output** | Danh sách tàu (4 góc OBB, độ tin cậy, kinh/vĩ độ, chiều dài, hướng trục); file bản đồ GeoJSON; ảnh vẽ OBB; bảng benchmark. |
| **Benchmark** | Độ chính xác (AP50, AP50-95 lớp ship, Precision/Recall); hiệu năng edge (kích thước, độ trễ CPU, độ chính xác sau INT8); hệ thống (% băng thông tiết kiệm). |
| **Thời gian** | 4–6 ngày cho bản cốt lõi, thêm 2–3 ngày nếu mở rộng. |

**Câu chốt khi trình bày:**
*"Em xây một detector tàu dạng hộp xoay, nén xuống INT8 chỉ còn vài MB, chạy trên CPU X ms mỗi tile, độ chính xác chỉ giảm Y điểm. Nếu vệ tinh chỉ tải xuống các tile có tàu, băng thông giảm khoảng Z%."*

---

## 1. Vấn đề project nhắm tới

### 1.1 Bối cảnh

- **Giám sát hàng hải:** Việt Nam có vùng biển rộng; cần theo dõi tàu cá, phát hiện tàu lạ, hỗ trợ cứu hộ, quản lý cảng.
- **IUU fishing:** năm 2017 EC áp "thẻ vàng" IUU cho Việt Nam, khiến giám sát tàu cá trở thành vấn đề kinh tế và chính sách lớn.
- **Tàu "tối" (dark vessel):** tàu tắt hoặc không có AIS (hệ thống tự phát vị trí). Ở vùng biển xa, ảnh vệ tinh gần như là cách duy nhất để thấy chúng. Một tàu thấy được trên ảnh mà không có tín hiệu AIS chính là ứng viên dark vessel.
- **VinSPACE** quan tâm cả CV có giá trị kinh tế/an ninh lẫn kỹ thuật on-board/edge (họ có tuyển Edge Engineer). Project này chạm được cả hai.

### 1.2 Nút thắt downlink: vì sao "on-board" quan trọng

Vệ tinh chỉ liên lạc với trạm mặt đất trong những khoảng ngắn mỗi lần bay qua. Băng thông có hạn (nhất là với vệ tinh nhỏ), trong khi phần lớn ảnh biển chỉ là nước trống hoặc mây.

- **Cách truyền thống:** chụp → tải hết về → xử lý dưới đất. Cách này tốn băng thông và chậm.
- **Cách on-board:** chụp → AI chạy ngay trên vệ tinh → chỉ tải về tile có tàu, hoặc chỉ tải tọa độ và kích thước. Cách này tiết kiệm băng thông và cảnh báo nhanh hơn.
- **Tiền lệ:** Φ-Sat-1 của ESA (2020) đã chạy mạng CNN lọc mây ngay trên vệ tinh, dùng chip Intel Movidius Myriad 2.

→ Câu hỏi của project không chỉ là "phát hiện tàu được không", mà là "**phát hiện đủ tốt với mô hình đủ nhỏ, đủ nhanh cho phần cứng hạn chế không**".

### 1.3 Vì sao bài toán khó

| Thách thức | Giải thích | Project xử lý bằng |
|---|---|---|
| **Vật thể rất nhỏ** | Tàu cá 15 m trên ảnh 1 m/pixel chỉ khoảng 15 pixel | Giữ độ phân giải cao, cắt tile thay vì thu nhỏ ảnh |
| **Hướng tùy ý** | Nhìn từ trên xuống, tàu xoay mọi góc; hộp thẳng bao tàu chéo chứa nhiều nước | Dùng **OBB** |
| **Dày đặc ở cảng** | Tàu đậu sát, song song; hộp thẳng chồng nhau, bị xóa nhầm | OBB và IoU xoay |
| **Ảnh cực lớn** | Một cảnh rộng hàng chục nghìn pixel | Cắt tile có chồng lấn (overlap), ghép kết quả |
| **Nhầm lẫn với nền** | Sóng, mây vụn, đảo nhỏ, giàn khoan, cầu cảng trông giống tàu | Thêm ảnh "không có tàu" khi train, phân tích lỗi |
| **Domain gap** | Mô hình học trên ảnh Google Earth có thể kém trên cảm biến khác | Nêu rõ giới hạn; thử trên ảnh biển Việt Nam |
| **Ràng buộc phần cứng** | Trên vệ tinh chỉ có vài W, RAM ít, chịu bức xạ | Mô hình nhỏ, lượng tử INT8, đo độ trễ |

### 1.4 Năm câu hỏi project trả lời

1. Một detector OBB nhỏ (khoảng 2–10 triệu tham số) đạt độ chính xác bao nhiêu với lớp tàu?
2. Khi nén (FP16, INT8), độ chính xác giảm bao nhiêu và tốc độ tăng bao nhiêu?
3. Pipeline cắt tile → phát hiện → ghép → gắn tọa độ có chạy được trên ảnh lớn thật không?
4. Chỉ tải xuống tile có tàu thì tiết kiệm bao nhiêu băng thông?
5. Mô hình sai ở đâu, vì sao, và cải thiện thế nào?

---

## 2. Mục đích, phạm vi và tiêu chí thành công

### 2.1 Mục đích

- **Kỹ thuật:** nắm trọn pipeline CV viễn thám, gồm dữ liệu lớn, cắt tile, huấn luyện OBB, đánh giá, tối ưu edge và hậu xử lý địa lý.
- **Phỏng vấn:** có sản phẩm cụ thể (repo, bảng số, demo) để nói chuyện bằng dữ liệu, đồng thời thể hiện tư duy hệ thống (downlink, phần cứng, bảo mật).
- **Học tập:** hiểu sâu OBB, metric mAP, lượng tử hóa, hệ tọa độ — những chủ đề người phỏng vấn hay hỏi.

> **Với vibe code:** AI viết code, nhưng **bạn phải hiểu và giải thích được mọi quyết định và mọi con số**. Người phỏng vấn sẽ hỏi "vì sao", không hỏi "code thế nào". Phần 3 là phần bạn không được bỏ qua.

### 2.2 Phạm vi

| Trong phạm vi (bản cốt lõi) | Ngoài phạm vi / để mở rộng |
|---|---|
| Ảnh quang học RGB độ phân giải cao | Ảnh đa phổ đầy đủ, hyperspectral |
| 1–2 lớp: `ship` (và `harbor`) | Phân loại loại tàu (cá, hàng, quân sự…) |
| Phát hiện trên ảnh tĩnh | Theo dõi tàu qua nhiều thời điểm |
| Đo tốc độ trên CPU (Jetson nếu có) | Triển khai trên phần cứng bay thật |
| Ước lượng chiều dài, hướng trục | Xác định chiều đi (mũi/đuôi), vận tốc |
| Mô tả ý tưởng ghép AIS | Ghép AIS với dữ liệu thật |

### 2.3 Tiêu chí thành công

- [ ] Có số AP lớp ship của mô hình gốc và mô hình đã chuyên biệt, so sánh được và giải thích được chênh lệch.
- [ ] Bản INT8 làm AP50 giảm không quá 2–3 điểm so với bản gốc (hoặc giải thích được vì sao giảm nhiều hơn).
- [ ] Có độ trễ CPU mỗi tile (median và p90), ghi rõ máy đo.
- [ ] Chạy end-to-end trên ít nhất một ảnh lớn, xuất file bản đồ mở được.
- [ ] Có demo web và README rõ ràng (vấn đề, kiến trúc, kết quả, giới hạn).

---

## 3. Kiến thức nền cần nắm

> Đây là phần **bạn tự học**, không giao cho AI. Mỗi mục có dòng "cần hiểu đến đâu" để không sa đà.

### 3.1 Ảnh vệ tinh quang học

- **GSD (Ground Sample Distance):** kích thước thực của 1 pixel trên mặt đất. Đây là con số quan trọng nhất của project.

  | Nguồn ảnh | GSD | Tàu 15 m | Tàu 100 m | Tàu 300 m |
  |---|---|---|---|---|
  | Ảnh thương mại (WorldView, Pléiades Neo) | 0,3–0,5 m | 30–50 px | 200–330 px | 600–1000 px |
  | Google Earth / GF-2 (nguồn của DOTA) | ~0,5–2 m | 8–30 px | 50–200 px | 150–600 px |
  | Sentinel-2 (miễn phí) | 10 m | 1–2 px (gần như không thấy) | ~10 px | ~30 px |

  → Mô hình học trên DOTA sẽ khó dùng trực tiếp cho Sentinel-2; với Sentinel-2 chỉ nên kỳ vọng thấy tàu lớn.
- **Độ sâu bit:** ảnh vệ tinh thô thường 12–16 bit, phải "kéo dãn" (stretch) về 0–255 trước khi đưa vào mô hình. Ảnh trong DOTA đã là ảnh 8-bit.
- **Mây:** ảnh quang học không nhìn xuyên mây. Đây là lý do SAR quan trọng ở Việt Nam (xem §10).
- **Cần hiểu đến đâu:** giải thích GSD, tự tính được tàu dài bao nhiêu pixel.

### 3.2 Phát hiện vật thể (ôn lại)

- Detector trả về **hộp + lớp + độ tin cậy** cho mỗi vật thể.
- **YOLO** là detector một giai đoạn: một lần chạy ra hết kết quả, nên nhanh và hợp với edge. Trong cuộc thi xView3-SAR, các giải pháp top đều dùng detector một giai đoạn.
- **NMS:** loại các hộp trùng nhau, giữ hộp điểm cao nhất. **YOLO26 có chế độ không cần NMS (end-to-end)**, giúp triển khai lên edge đơn giản hơn.
- **Cần hiểu đến đâu:** giải thích được luồng xử lý của YOLO và vai trò của NMS.

### 3.3 Oriented Bounding Box (OBB) — trọng tâm

- **Hộp thẳng (HBB):** 4 số `(x_min, y_min, x_max, y_max)`.
- **Hộp xoay (OBB):** hai cách biểu diễn tương đương:
  - **tâm, rộng, cao, góc** (`xywhr`);
  - **4 góc** (8 số). Đây là định dạng nhãn của DOTA.
- **Vì sao OBB cho tàu:** tàu dài và hẹp. Tàu hàng lớn có tỉ lệ dài/rộng khoảng 5:1 đến 8:1; trong DOTA, phần lớn là thuyền nhỏ và du thuyền, tỉ lệ trung vị đo được là 2,8:1 (Bước 1). Khi tàu nằm chéo, hộp thẳng chứa đầy nước hoặc tàu bên cạnh; ở cảng đông, hộp thẳng chồng nhau nên bị xóa nhầm.
- **Vấn đề biên góc:** góc là đại lượng tuần hoàn, nên 89° và −89° gần như cùng một hộp nhưng khác xa về số. Nếu bắt mô hình học góc trực tiếp, nó bị phạt oan. Giải pháp hiện đại là coi hộp như một **phân phối Gauss 2D** và đo khoảng cách giữa hai phân phối (**ProbIoU**, KLD, GWD). YOLO OBB dùng ProbIoU.
- **Hướng trục ≠ hướng đi:** OBB chỉ cho biết **trục dọc** của tàu, không biết mũi ở đầu nào (sai lệch 180°). Hãy chủ động nói điều này khi phỏng vấn.
- **Cần hiểu đến đâu:** vẽ tay được OBB từ tâm, kích thước và góc; giải thích vấn đề biên góc.

### 3.4 Metric đánh giá

- **IoU** = diện tích giao / diện tích hợp. Dự đoán đúng (TP) khi IoU với nhãn ≥ 0,5 và đúng lớp.
- **Precision** = trong số tàu mô hình báo, bao nhiêu là thật. **Recall** = trong số tàu thật, mô hình tìm được bao nhiêu.
- **AP:** diện tích dưới đường Precision–Recall. **mAP50:** AP tại IoU 0,5. **mAP50-95:** trung bình AP từ IoU 0,5 đến 0,95, đòi hỏi hộp khớp chặt hơn.
- **HRSC2016** thường báo mAP theo chuẩn VOC07 hoặc VOC12; khi so với paper phải ghi rõ chuẩn.
- **Góc nhìn vận hành:** giám sát biển thường ưu tiên **recall** (bỏ sót tàu nguy hiểm hơn báo nhầm), nhưng báo nhầm quá nhiều làm người vận hành mất niềm tin. Vì vậy cần báo cả P và R ở một ngưỡng cụ thể.
- **Cần hiểu đến đâu:** tự tính P, R từ một ví dụ nhỏ; giải thích mAP50 khác mAP50-95 thế nào.

### 3.5 Triển khai edge và lượng tử hóa

- **Định dạng:** PyTorch → **ONNX** (định dạng trung gian) → **OpenVINO** (tối ưu cho CPU Intel) / **TensorRT** (GPU NVIDIA, Jetson) / **TFLite** (thiết bị nhỏ).
- **Độ chính xác số:** FP32 (gốc) → FP16 (nhỏ bằng nửa, gần như không mất gì) → **INT8** (nhỏ bằng 1/4, nhanh hơn, có thể mất độ chính xác).
- **PTQ** (lượng tử sau khi train) cần vài trăm ảnh "hiệu chỉnh" (calibration) để ước lượng phạm vi giá trị. Cách này nhanh và là cách project dùng. **QAT** (lượng tử ngay khi train) mất ít độ chính xác hơn nhưng phức tạp, chỉ nêu làm hướng cải thiện.
- **Vì sao INT8 làm giảm độ chính xác:** phần dự đoán hộp và góc nhạy với sai số làm tròn; vật thể nhỏ có tín hiệu yếu.
- **Đo độ trễ đúng cách:** mỗi lần 1 ảnh, chạy "khởi động" vài lần trước, đo nhiều lần, báo trung vị (median) và p90, ghi rõ máy.
- **Cần hiểu đến đâu:** giải thích PTQ vs QAT và vì sao cần dữ liệu hiệu chỉnh.

### 3.6 Địa lý số (geospatial) tối thiểu

- **GeoTIFF:** ảnh kèm thông tin vị trí, gồm **hệ tọa độ (CRS)** (ví dụ UTM zone 48N cho phần lớn Việt Nam, hoặc kinh/vĩ độ WGS84) và **công thức đổi pixel sang tọa độ** (affine transform).
- **Chiều dài tàu (m)** = cạnh dài OBB (pixel) × GSD. Chỉ đúng khi hệ tọa độ tính bằng mét.
- **GeoJSON:** định dạng vector mở được trong QGIS hoặc bản đồ web.
- **Cần hiểu đến đâu:** biết GeoTIFF chứa gì, biết cách kiểm tra kết quả có nằm đúng chỗ trên bản đồ.

---

## 4. Kiến trúc: các phần và mục đích từng phần

### 4.1 Sơ đồ pipeline

```
 HUẤN LUYỆN (dưới đất)
 [M1] Dữ liệu DOTA ─► [M2] Cắt tile, lọc lớp ship ─► [M3] Huấn luyện YOLO-OBB ─► [M4] Đánh giá, phân tích lỗi
                                                                                         │
 TỐI ƯU EDGE                                                                             ▼
 [M5] Xuất sang ONNX / OpenVINO, nén FP16 / INT8, đo kích thước, tốc độ, độ chính xác sau nén
                                                                                         │
 MÔ PHỎNG CHẠY TRÊN VỆ TINH                                                              ▼
 [M6] Ảnh lớn → cắt tile → phát hiện → ghép kết quả → gắn tọa độ, chiều dài, hướng trục
      → quyết định downlink: chỉ giữ tile có tàu + thông tin tàu
                                                                                         │
 NGƯỜI DÙNG                                                                              ▼
 [M7] Demo web + bản đồ          [M8] README, bảng kết quả, slide
```

### 4.2 Các phần

| Phần | Làm gì | Vì sao cần | Thể hiện năng lực |
|---|---|---|---|
| **M1. Dữ liệu** | Tải DOTA, thống kê lớp ship | Hiểu dữ liệu trước khi train | Data understanding |
| **M2. Tiền xử lý** | Cắt tile có overlap, lọc lớp, thêm tile "không có tàu" | Ảnh quá lớn; tập trung vào tàu; giảm báo nhầm | Xử lý ảnh viễn thám |
| **M3. Huấn luyện** | Fine-tune YOLO-OBB bản n và s | Có mô hình chuyên cho tàu; so sánh kích cỡ | Huấn luyện detector |
| **M4. Đánh giá** | Tính metric, xem ảnh sai | Có số liệu; biết mô hình yếu ở đâu | Tư duy thực nghiệm |
| **M5. Tối ưu edge** | Xuất định dạng, nén, đo tốc độ | Chứng minh khả năng chạy on-board — điểm khác biệt với VinSPACE | Edge AI |
| **M6. Suy luận ảnh lớn** | Cắt tile, ghép, gắn tọa độ, tính băng thông | Mô phỏng đúng cách hệ thống thật vận hành | Tư duy hệ thống, geospatial |
| **M7. Demo** | Web app và bản đồ | Người phỏng vấn thấy kết quả trong 30 giây | Trình bày sản phẩm |
| **M8. Báo cáo** | README, bảng, slide | Kể chuyện mạch lạc từ vấn đề đến số liệu và giới hạn | Giao tiếp kỹ thuật |

### 4.3 Bố cục repo nên có

Một thư mục cho cấu hình dataset, một cho các script theo thứ tự bước (01, 02, …), một cho demo, một cho kết quả (bảng CSV, hình), một cho slide; README ở gốc. Hãy yêu cầu AI giữ đúng bố cục này ngay từ đầu để repo gọn khi người khác mở xem.

---

## 5. Dữ liệu

### 5.1 Các dataset liên quan

| Dataset | Loại ảnh | Quy mô | Nhãn | Dùng để |
|---|---|---|---|---|
| **DOTA v1.0** | Quang học (Google Earth, GF-2, JL-1) | 2.806 ảnh, 188.282 đối tượng, 15 lớp; train 1.411 / val 458 / test 937 | OBB | Mốc so sánh (model pretrained của Ultralytics train trên bản này) |
| **DOTA v1.5** | Như v1.0 (cùng ảnh, cùng chia tập) | Khoảng 403 nghìn đối tượng, 16 lớp (thêm `container crane`) | OBB | **Dataset chính**, Ultralytics hỗ trợ sẵn (`DOTAv1.5.yaml`) |
| **HRSC2016** | Quang học, 6 cảng | ~1.061 ảnh, ~2.976 tàu | OBB, có loại tàu | Benchmark tàu kinh điển để so với paper |
| **ShipRSImageNet** | Quang học | ~3.435 ảnh, ~17.573 tàu, tới 50 loại | HBB + OBB | Mở rộng sang phân loại loại tàu |
| **SSDD** | SAR | ~1.160 ảnh, ~2.456 tàu | Hộp thẳng (có bản xoay) | Mở rộng SAR, nhỏ, dễ bắt đầu |
| **HRSID** | SAR | ~5.604 ảnh, ~16.951 tàu | Hộp thẳng + mask | Mở rộng SAR lớn hơn |
| **xView3-SAR** | SAR Sentinel-1, cảnh rất lớn | 991 cảnh, 243.018 nhãn | Điểm, loại fishing, chiều dài (gán bằng ghép AIS) | Dark vessel |
| **Airbus Ship Detection** (Kaggle) | Quang học 768×768 | ~190k ảnh, phần lớn không có tàu | Mask | Tham khảo |

> Số liệu của HRSC2016, ShipRSImageNet, SSDD, HRSID là con số hay được trích dẫn trong paper. Kiểm tra lại trên trang gốc trước khi đưa vào slide.

### 5.2 Vì sao chọn DOTA (bản v1.5) và 4 điều cần nhớ

- Ultralytics tự tải và chuyển định dạng DOTA (khoảng 2 GB), tiết kiệm nhiều công.
- Có cả `ship` và `harbor`, nhiều cảnh cảng đông — vừa khó vừa tốt để phân tích.
- **Điều cần nhớ 1 — Giấy phép:** DOTA **chỉ dùng cho học thuật, cấm thương mại**. Ghi rõ trong README; đây là điểm cộng khi phỏng vấn ở công ty.
- **Điều cần nhớ 2 — Tập test không có nhãn công khai:** muốn đánh giá trên test phải nộp lên server của DOTA. Vì vậy project **dùng tập val để đánh giá**.
- **Điều cần nhớ 3 — Mô hình pretrained đã học DOTA:** xem §7.2.
- **Điều cần nhớ 4 — Dùng DOTA v1.5 thay v1.0 (đã chốt sau Bước 1):** v1.5 dùng **cùng ảnh** với v1.0, chỉ gán nhãn thêm những tàu v1.0 bỏ sót. Kết quả đối chiếu từng tàu ở notebook 01 (mục 10.4b), tập val:
  - v1.5 có 10.765 tàu so với 8.960; **1.766 tàu mới**, chỉ 9 tàu của v1.0 bị bỏ.
  - Tàu dưới 20 px tăng từ 59 lên 456 (đủ để đo recall tàu nhỏ); dưới 10 px vẫn chỉ 47.
  - **v1.0 bỏ sót khoảng 15% tàu cỡ 20–60 px.** Với v1.0, model phát hiện đúng những tàu này sẽ bị tính là báo nhầm.
  - Kiểm tra bằng mắt 16 tàu mới: phần lớn là tàu thật; vài nhãn đáng ngờ (ví dụ P0801: có thể là ô tô trong bãi đỗ).

  Hệ quả: E0 đánh giá trên val của **cả v1.0 và v1.5** (giữ mốc so sánh với số của Ultralytics; chênh lệch precision đo tác động của nhãn thiếu); giả thuyết của E1 trở thành *train với nhãn đầy đủ hơn, có thêm tàu nhỏ, có cải thiện recall tàu nhỏ và giảm báo nhầm không?*

### 5.3 Chiến lược tiền xử lý (phần bạn cần quyết định, AI chỉ thực thi)

1. **Cắt tile** 1024×1024 với overlap khoảng 200 px. Overlap giúp tàu nằm trên đường cắt vẫn nằm trọn trong ít nhất một tile. Ultralytics có sẵn công cụ cắt cho DOTA. Có thể cắt đa tỉ lệ cho kết quả tốt hơn, nhưng dữ liệu và thời gian train tăng khoảng 3 lần.
2. **Lọc lớp:** giữ `ship` (và tùy chọn `harbor`), bỏ 13 lớp còn lại.
3. **Giữ một phần tile không có tàu** (khoảng 10–20% so với tile có tàu) trong tập train để mô hình học "đây không phải tàu". **Tập val giữ nguyên toàn bộ** để đo đúng tỉ lệ báo nhầm ngoài thực tế.
4. **Thống kê trước khi train:** phân bố chiều dài tàu (pixel), phân bố góc, số tàu mỗi ảnh. Các biểu đồ này dùng luôn trong README để giải thích vì sao cần OBB và độ phân giải cao.

---

## 6. Input và output

| Phần | Input | Output |
|---|---|---|
| M1–M2 | Dataset DOTA | Tile 1024 + nhãn chỉ có ship/harbor; file cấu hình dataset |
| M3 | Dataset đã lọc, trọng số pretrained | Mô hình đã train (`best.pt`), biểu đồ quá trình train |
| M4 | Mô hình, tập val | Bảng metric, đường PR, ảnh ví dụ đúng/sai |
| M5 | Mô hình, dữ liệu hiệu chỉnh | Mô hình ONNX / OpenVINO FP32, FP16, INT8; bảng kích thước, tốc độ, độ chính xác |
| M6 | Ảnh lớn (GeoTIFF), mô hình INT8 | File GeoJSON các tàu, bảng CSV, thống kê băng thông |
| M7 | Ảnh người dùng tải lên | Ảnh vẽ OBB, số tàu, bảng thông tin từng tàu |

**Mỗi tàu ở output cuối nên có:** đa giác 4 góc (kinh/vĩ độ), tâm, độ tin cậy, lớp, chiều dài và chiều rộng (m), hướng trục (0–180°, không phải hướng đi), tile chứa nó.

---

## 7. Mô hình và thiết kế thí nghiệm

### 7.1 Chọn mô hình

| | YOLO26-OBB | YOLO11-OBB |
|---|---|---|
| Thời điểm | Mới nhất, tài liệu Ultralytics hiện mặc định | Thế hệ trước, được nhắc trong cẩm nang |
| Điểm mạnh | Thiết kế cho edge, có chế độ không cần NMS | Nhiều hướng dẫn cộng đồng |

Số tham chiếu từ Ultralytics (YOLO26-OBB, DOTAv1, 15 lớp, ảnh 1024):

| Model | mAP50 (test) | mAP50-95 | CPU ONNX (ms) | Params |
|---|---|---|---|---|
| yolo26n-obb | 78,9 | 52,4 | ~98 | 2,4M |
| yolo26s-obb | 80,9 | 54,8 | ~218 | 9,8M |

**Khuyến nghị:** dùng YOLO26 làm chính; nếu gặp lỗi thì chuyển sang YOLO11.
**Giấy phép:** Ultralytics YOLO dùng AGPL-3.0; dùng thương mại đóng mã phải mua license. Nên biết nếu bị hỏi "đưa vào sản phẩm thật thì sao".

### 7.2 Điểm tinh tế: mô hình pretrained ĐÃ học DOTA

Trọng số pretrained của YOLO-OBB vốn được train trên DOTAv1 (đã có lớp `ship`). Vì vậy "fine-tune trên DOTA" theo nghĩa đơn giản **không phải là thí nghiệm có ý nghĩa**. Thiết kế hợp lý:

| Mã | Thí nghiệm | Trả lời câu hỏi |
|---|---|---|
| **E0** | Đánh giá mô hình pretrained 15 lớp (train trên v1.0) trên val của **v1.0 và v1.5**, chỉ đọc kết quả lớp ship | Mốc tham chiếu; chênh lệch giữa hai bản val đo tác động của nhãn thiếu |
| **E1** | Chuyên biệt hóa thành mô hình chỉ ship (+harbor) trên **v1.5**, có tile "không có tàu", bản n | Nhãn đầy đủ hơn (thêm tàu nhỏ, bớt nhãn thiếu) và chuyên biệt hóa có tăng recall tàu nhỏ, giảm báo nhầm không? |
| **E2** | Như E1 với bản s | Đánh đổi kích thước ↔ độ chính xác |
| **E3** (tùy chọn) | Đánh giá mô hình E1 trên HRSC2016 mà không train thêm | Khả năng tổng quát hóa sang dataset khác |
| **E4** | E1/E2 sau khi nén FP16 / INT8 | Nén làm mất bao nhiêu? |

> Nếu E1 ≈ E0, đó vẫn là phát hiện có giá trị: *"mô hình tổng quát đã đủ tốt cho lớp ship; lợi ích của chuyên biệt hóa nằm ở đầu ra gọn hơn và ít báo nhầm hơn."* Đừng ngại kết quả không như kỳ vọng — hãy giải thích nó.

### 7.3 Lựa chọn huấn luyện quan trọng (bạn quyết, AI thực thi)

- **Kích thước ảnh 1024**, bằng kích thước tile. Giảm xuống 640 sẽ làm mất tàu nhỏ.
- **Augmentation:** ảnh nhìn từ trên xuống nên **xoay mọi góc và lật dọc đều hợp lý**. Điều này khác ảnh thường, nơi lật dọc người hay ô tô là vô lý. Checkpoint `yolo26n-obb.pt` cho thấy Ultralytics đã train với `degrees=180`, `flipud=0.5`, `fliplr=0.5`, `scale=0.9`; mặc định của Ultralytics thì tắt xoay và lật dọc, nên phải đặt các tham số này một cách tường minh.
- **50–100 epoch** có dừng sớm khi không cải thiện; Colab T4 đủ dùng với bản n và s.
- **Lưu kết quả lên Google Drive** để không mất khi Colab ngắt.
- Cố định **seed** để kết quả lặp lại được.

---

## 8. Benchmark

### 8.1 Ba nhóm benchmark (bảng mẫu để điền)

**(A) Độ chính xác** — cùng tập val, cùng kích thước ảnh.

| Thí nghiệm | Model | AP50 ship | AP50-95 ship | Precision | Recall |
|---|---|---|---|---|---|
| E0 | n pretrained, val v1.0 | | | | |
| E0 | n pretrained, val v1.5 | | | | |
| E1 | n chuyên ship | | | | |
| E2 | s chuyên ship | | | | |
| E3 | E1 trên HRSC2016 | | | | |

Nên có thêm: **recall theo kích thước tàu** (nhỏ / vừa / lớn) và **5 ví dụ báo nhầm + 5 ví dụ bỏ sót** kèm chú thích nguyên nhân. Mỗi nhóm kích thước luôn ghi kèm số tàu `n`. Trên val của DOTA v1.5: dưới 20 px có 456 tàu, trong đó chỉ 47 tàu dưới 10 px (v1.0 chỉ có 59 tàu dưới 20 px, quá ít để đo).

**(B) Hiệu năng edge** — mỗi lần 1 tile, có khởi động, đo khoảng 100 lần.

| Model | Định dạng | Độ chính xác số | Kích thước (MB) | Độ trễ CPU median (ms) | p90 (ms) | AP50 ship | Giảm so với FP32 |
|---|---|---|---|---|---|---|---|
| E1 | PyTorch | FP32 | | | | | 0 |
| E1 | ONNX | FP32 | | | | | |
| E1 | OpenVINO | FP16 | | | | | |
| E1 | OpenVINO | INT8 | | | | | |
| E2 | OpenVINO | INT8 | | | | | |

**(C) Hệ thống / downlink** — trên một vài ảnh lớn.

| Chỉ số | Ý nghĩa |
|---|---|
| Tỉ lệ tile có tàu | K / N |
| **Băng thông tiết kiệm nếu chỉ gửi tile có tàu** | 1 − K/N |
| Băng thông tiết kiệm nếu chỉ gửi thông tin tàu | 1 − (dung lượng GeoJSON / dung lượng ảnh) |
| Thời gian xử lý cả cảnh trên CPU | So với chu kỳ quỹ đạo vệ tinh tầm thấp (~90–100 phút) |

**Biểu đồ nên có:** "băng thông tiết kiệm vs recall" khi thay đổi ngưỡng tin cậy. Ngưỡng thấp cho recall cao nhưng phải gửi nhiều tile hơn. Biểu đồ này cho thấy rõ trade-off mà kỹ sư vệ tinh quan tâm.

### 8.2 Quy tắc benchmark trung thực

- So sánh trên **cùng** dữ liệu, kích thước ảnh và máy.
- Ghi rõ đánh giá trên **val** và ở mức **tile**.
- Dữ liệu hiệu chỉnh INT8 lấy từ **train**, không lấy từ val.
- Báo độ trễ bằng median, ghi rõ CPU và phiên bản thư viện.

---

## 9. Lộ trình thực hiện (vibe code)

### 9.0 Nguyên tắc vibe code cho project ML

1. **Bạn quyết định "làm gì và vì sao", AI lo "code thế nào".** Đưa cho AI các quyết định ở phần 5–8; đừng để AI tự chọn ngưỡng, tập đánh giá hay cách đo.
2. **Mỗi bước một prompt, chạy xong mới sang bước sau.** Đừng bảo AI "làm hết cả project" trong một lần.
3. **Luôn kiểm tra bằng mắt.** Lỗi ML thường không báo lỗi: code vẫn chạy nhưng nhãn sai hoặc tọa độ lệch. Mỗi bước dưới đây có mục "Kiểm tra".
4. **Nhờ AI giải thích sau khi viết.** Prompt: *"Giải thích từng phần của đoạn code này và các tham số quan trọng; tôi sẽ phải trình bày nó trong buổi phỏng vấn."*
5. **Ghi số liệu ngay** vào bảng ở §8 sau mỗi lần chạy, kèm cấu hình đã dùng.
6. **Thư viện thay đổi nhanh.** Khi gặp lỗi, dán nguyên thông báo lỗi và phiên bản `ultralytics` cho AI, và yêu cầu nó đối chiếu với tài liệu mới nhất. Ví dụ: bản mới dùng `quantize=8` thay cho `int8=True` khi xuất INT8.
7. **Dùng git, commit sau mỗi bước chạy được** để quay lại khi AI làm hỏng.

> Mẫu mở đầu cho mọi phiên chat với AI:
> *"Tôi đang làm project phát hiện tàu từ ảnh vệ tinh bằng Ultralytics YOLO26-OBB trên dataset DOTA v1.5, chạy trên Google Colab (GPU T4). Repo có bố cục: … Tôi cần làm bước sau: …"*

---

### Bước 0 — Môi trường và chạy thử (nửa ngày)

- **Mục tiêu:** chạy được mô hình YOLO-OBB pretrained trên một ảnh có tàu, và hiểu output trông thế nào.
- **Prompt gợi ý:** *"Tạo notebook Colab: cài ultralytics, mount Google Drive, tải yolo26n-obb, chạy dự đoán trên một ảnh có tàu, lưu ảnh kết quả, in ra tâm, kích thước, góc và độ tin cậy của 5 hộp đầu tiên. Sau đó train thử 3 epoch trên dataset mẫu dota8 để kiểm tra môi trường."*
- **Kiểm tra:** ảnh kết quả có hộp xoay ôm sát tàu; bạn đọc được các con số tâm, rộng, cao, góc.
- **Bẫy:** cạnh "rộng" trong output có thể là cạnh ngắn hơn, và góc `r` có thể âm (đã gặp ở ultralytics 8.4.230). Khi tính chiều dài và hướng trục, luôn tính từ **4 góc** và lấy cạnh **dài hơn**, không giả định khoảng giá trị của góc.

### Bước 1 — Tải và khám phá dữ liệu (nửa ngày)

- **Mục tiêu:** có DOTA v1.0 trên Drive và hiểu lớp ship qua số liệu.
- **Prompt gợi ý:** *"Tải DOTA v1.0 qua cấu hình DOTAv1.yaml của Ultralytics. Viết script thống kê lớp ship (chỉ số lớp 1) trong tập train: tổng số tàu, số ảnh có tàu, phân bố chiều dài cạnh dài (pixel), phân bố góc trục, số tàu mỗi ảnh. Vẽ 3 histogram và lưu vào thư mục results/figures."*
- **Kiểm tra:** con số hợp lý (hàng chục nghìn tàu); tự mở 10–20 ảnh có tàu để nhìn cảng đông, tàu nhỏ, tàu sát cầu cảng.
- **Ghi lại cho README:** phân bố chiều dài (pixel), hướng trục và tỉ lệ dài/rộng. Hướng trục trải khắp mọi góc là bằng chứng cho việc dùng OBB.
- **Kết quả thực tế (đã chạy):** DOTA v1.0 **không gán nhãn tàu dưới khoảng 10 px**; dưới 20 px chỉ có 3,7% (train) và 0,7% (val); trung vị khoảng 42 px. Vì vậy README không nên lập luận "phần lớn tàu rất nhỏ", mà nêu thẳng: dataset gần như không có tàu nhỏ, nên model chưa từng học tàu cỡ tàu cá nhỏ ở GSD 1 m trở lên (xem §10.5 và §11). Phân bố tàu cũng rất lệch: một ảnh val chứa khoảng 15% số tàu của cả tập val. So sánh với DOTA v1.5 (notebook 01 mục 10) dẫn tới quyết định đổi dataset chính sang v1.5 (§5.2).

### Bước 2 — Cắt tile và lọc lớp (nửa ngày)

- **Mục tiêu:** tạo dataset tile 1024 chỉ có ship (và harbor).
- **Prompt gợi ý:** *"Dùng công cụ split_dota của Ultralytics cắt train và val **của DOTA v1.5** thành tile 1024 với gap 200, tỉ lệ 1.0. Cắt thêm val của DOTA v1.0 (cho E0). Sau đó tạo dataset mới từ v1.5 chỉ giữ lớp ship (đổi thành lớp 0) và harbor (lớp 1). Với train, giữ thêm tile không có tàu bằng khoảng 15% số tile có tàu; với val, giữ toàn bộ tile. Tạo file cấu hình dataset. In ra số tile và số tàu mỗi tập."*
- **Kiểm tra (bắt buộc):** nhờ AI viết đoạn vẽ lại nhãn lên 10 tile ngẫu nhiên, rồi tự nhìn xem đa giác có ôm đúng tàu không. Đây là chỗ hay sai nhất.
- **Bẫy:** đường dẫn trong file cấu hình phải đúng với Drive; ảnh có thể là `.png` hoặc `.jpg`.

### Bước 3 — Baseline E0 (vài giờ)

- **Mục tiêu:** có mốc so sánh trên đúng các tile val đã cắt.
- **Prompt gợi ý:** *"Đánh giá yolo26n-obb pretrained (15 lớp) trên tập val đã cắt tile (đủ lớp, chưa lọc) của DOTA v1.0 và của DOTA v1.5, ảnh 1024. Với v1.5 (16 lớp), bỏ nhãn `container crane` và kiểm tra thứ tự 15 lớp đầu trùng với model. Lưu bảng kết quả từng lớp ra CSV."*
- **Kiểm tra:** tìm dòng `ship` (và `harbor`) trong bảng rồi chép vào bảng (A).
- **Lưu ý:** mô hình 15 lớp không đánh giá trực tiếp được trên dataset 2 lớp, nên mới phải dùng bản val đủ lớp. Nếu precision trên val v1.5 cao hơn v1.0, một phần "báo nhầm" trên v1.0 thật ra là tàu bị thiếu nhãn.

### Bước 4 — Huấn luyện E1, E2 (khoảng 1 ngày, chủ yếu chờ GPU)

- **Mục tiêu:** có hai mô hình chuyên ship, bản n và bản s.
- **Prompt gợi ý:** *"Fine-tune yolo26n-obb và yolo26s-obb trên dataset ship, ảnh 1024, 80 epoch, dừng sớm sau 20 epoch không cải thiện, bật xoay 180 độ và lật dọc/ngang, seed 0, lưu kết quả lên Drive. Viết sao cho tiếp tục được nếu Colab ngắt giữa chừng."*
- **Kiểm tra:** mở biểu đồ quá trình train. Loss phải giảm đều và mAP val tăng rồi đi ngang. Nếu loss train giảm mà mAP val giảm là đang overfit.
- **Ghi lại:** thời gian train, epoch tốt nhất.

### Bước 5 — Đánh giá và phân tích lỗi (nửa ngày)

- **Mục tiêu:** điền bảng (A) và hiểu mô hình sai ở đâu.
- **Prompt gợi ý 1:** *"Đánh giá mô hình E1, E2 trên tập val; xuất bảng mAP50, mAP50-95, precision, recall theo từng lớp ra CSV; lưu đường PR."*
- **Prompt gợi ý 2:** *"Chạy dự đoán trên tập val, so với nhãn bằng IoU đa giác, rồi lưu riêng ảnh có báo nhầm và ảnh có bỏ sót. Tính recall theo 3 nhóm chiều dài tàu: dưới 20, 20–60 và trên 60 pixel."*
- **Kiểm tra:** tự chọn 5 ảnh báo nhầm và 5 ảnh bỏ sót tiêu biểu, ghi nguyên nhân (tàu nhỏ? cảng đông? nhầm cầu cảng? nhầm container?). **Phần phân tích này do bạn làm, không giao cho AI**, vì đây là thứ bạn sẽ nói khi phỏng vấn.

### Bước 6 — Nén và đo tốc độ (khoảng 1 ngày)

- **Mục tiêu:** điền bảng (B). Đây là phần giúp bạn nổi bật với VinSPACE.
- **Prompt gợi ý 1:** *"Xuất mô hình E1 sang ONNX (FP32), OpenVINO FP16 và OpenVINO INT8. Với INT8, dùng khoảng 20% tập train làm dữ liệu hiệu chỉnh. Đặt tên thư mục riêng cho từng bản để không ghi đè nhau. Kiểm tra cú pháp xuất INT8 theo phiên bản ultralytics đang cài."*
- **Prompt gợi ý 2:** *"Đánh giá độ chính xác của từng bản đã xuất trên tập val. Viết script đo độ trễ trên CPU: mỗi lần một tile 1024, khởi động 10 lần, đo 100 lần, báo median, p90, FPS, dung lượng file. In thông tin CPU. Ghi tất cả vào một CSV."*
- **Chạy đo tốc độ trên laptop của bạn**, không đo trên Colab, vì CPU Colab thay đổi giữa các phiên. Nếu có Jetson thì đo thêm với TensorRT, và ghi cả công suất (W).
- **Kiểm tra:** INT8 phải nhỏ hơn khoảng 4 lần so với FP32. Nếu AP giảm quá nhiều (trên 5 điểm), hỏi AI về dữ liệu hiệu chỉnh và các lớp nên giữ ở FP16.
- **Kết luận cần có:** *"INT8 nhỏ hơn A lần, nhanh hơn B lần, AP50 giảm C điểm."*

### Bước 7 — Ảnh lớn, tọa độ và downlink (khoảng 1 ngày)

- **Mục tiêu:** mô phỏng chạy trên một cảnh vệ tinh thật; xuất bản đồ và thống kê băng thông.
- **Lấy ảnh thử:**
  - Dễ nhất: một ảnh gốc lớn trong DOTA val (không có tọa độ; vẫn kiểm tra được phần cắt tile và downlink).
  - Có tọa độ: GeoTIFF độ phân giải cao (ví dụ Maxar Open Data, chú ý giấy phép), hoặc Sentinel-2 vùng cảng Hải Phòng, Cái Mép – Thị Vải, Vũng Áng (lấy từ Copernicus Browser). Với Sentinel-2, mô hình có thể chạy kém vì GSD 10 m. **Đó là kết quả đáng báo cáo, không phải thất bại.**
- **Prompt gợi ý:** *"Viết script nhận một GeoTIFF lớn và một mô hình OBB: đọc ảnh theo từng cửa sổ 1024 với overlap 200 bằng rasterio; kéo dãn ảnh 16-bit về 8-bit; chuyển RGB sang BGR trước khi đưa vào Ultralytics; dự đoán từng tile; đổi tọa độ hộp về ảnh gốc; gộp các hộp trùng ở vùng chồng lấn bằng IoU đa giác (shapely); đổi sang kinh/vĩ độ; tính chiều dài và chiều rộng (m) và hướng trục; xuất GeoJSON và CSV; tính tỉ lệ tile có tàu và % băng thông tiết kiệm. Chạy lại với các ngưỡng tin cậy 0,1 / 0,25 / 0,4 / 0,6."*
- **Kiểm tra:** mở GeoJSON chồng lên ảnh trong QGIS hoặc leafmap; hộp phải nằm **đúng** trên tàu. Nếu lệch hoặc đảo trục, kiểm tra thứ tự x/y và hệ tọa độ. Tàu nằm trên đường cắt tile không được bị đếm hai lần.
- **Bẫy:** Ultralytics hiểu mảng numpy là ảnh BGR; ảnh 16-bit chưa kéo dãn sẽ cho kết quả rỗng; chiều dài theo mét chỉ đúng khi ảnh ở hệ tọa độ mét (UTM).

### Bước 8 — Demo (nửa ngày)

- **Mục tiêu:** người phỏng vấn thấy kết quả trong 30 giây.
- **Prompt gợi ý:** *"Tạo app Gradio dùng mô hình OpenVINO INT8: tải ảnh lên, thanh trượt ngưỡng tin cậy, hiển thị ảnh có OBB, dòng tóm tắt 'phát hiện N tàu, suy luận X ms', và bảng chi tiết từng tàu (lớp, độ tin cậy, chiều dài, góc). Thêm 2 ảnh ví dụ: một cảng đông và một vùng biển mở."*
- **Tùy chọn:** đưa lên Hugging Face Spaces để có link công khai (chỉ dùng ảnh được phép chia sẻ), hoặc quay video màn hình 30–60 giây.
- **Kiểm tra:** thử với ảnh không có tàu; app không được báo tàu ở khắp nơi.

### Bước 9 — README, slide, luyện kể chuyện (nửa ngày)

- **README:** ảnh kết quả đẹp nhất ở đầu → vấn đề và động lực → kiến trúc (sơ đồ §4) → dữ liệu và giấy phép → bảng (A), (B), (C) và biểu đồ downlink vs recall → phân tích lỗi → giới hạn và hướng phát triển → cách chạy lại.
- **Prompt gợi ý:** *"Dựa trên các bảng kết quả và ghi chú sau, viết README cho repo. Giữ đúng các con số, không thêm số liệu không có trong dữ liệu."* Sau đó **tự đọc và sửa lại bằng lời của bạn**.
- **Slide 5 phút (6–7 slide):** Vấn đề → Cách tiếp cận → Dữ liệu → Kết quả độ chính xác → Kết quả edge → Demo/bản đồ → Giới hạn và hướng tiếp (SAR, AIS, bảo mật).
- **Luyện nói 2–3 lần**, có bấm giờ.

---

## 10. Hướng mở rộng

Chọn **một** nếu còn thời gian; quan trọng là nói được ý tưởng của cả ba hướng.

### 10.1 Sang ảnh radar SAR (gắn với LOTUSat-1)

- SAR xuyên mây và chụp được ban đêm. Tàu kim loại phản xạ mạnh nên hiện thành điểm sáng trên nền biển tối.
- **Khác biệt:** ảnh 1–2 kênh (phân cực VV/VH), có nhiễu hạt **speckle**, nên đổi sang thang dB; dễ nhầm với sóng biển và "bóng ma" radar.
- **Phương pháp cổ điển nên biết:** **CFAR** — so mỗi pixel với thống kê vùng nền xung quanh.
- **Làm nhanh:** dùng cùng pipeline, đổi dữ liệu sang SSDD hoặc HRSID.

### 10.2 Ghép AIS để tìm dark vessel (mô tả ý tưởng)

Tàu phát hiện trên ảnh (vị trí, thời điểm chụp) → tìm tín hiệu AIS gần thời điểm đó → ghép theo khoảng cách và chiều dài. Tàu khớp là tàu đã biết danh tính; tàu **không khớp** là **ứng viên dark vessel**, cần ưu tiên cảnh báo hoặc downlink ngay. xView3-SAR dùng chính cách ghép này để tạo nhãn. NanoDragon từng mang máy thu AIS, nên đây là cầu nối tự nhiên với VinSPACE.

### 10.3 Bảo mật AI on-board (cầu nối với mảng Security)

- **Tấn công đối kháng:** thêm nhiễu hoặc miếng dán (adversarial patch) lên ảnh tàu, đo AP giảm bao nhiêu, rồi thử phòng thủ.
- **Lỗi bit do bức xạ (SEU):** lật ngẫu nhiên vài bit trong trọng số, đo độ nhạy của bản FP32 so với INT8.
- **Giám sát chính mô hình:** theo dõi độ trễ, CPU, nhiệt độ của tiến trình AI bằng anomaly detection. Đây là kịch bản "secure onboard AI" trong cẩm nang.

### 10.4 Khác

Phân loại loại tàu (ShipRSImageNet); QAT để INT8 ít tụt độ chính xác hơn; bộ lọc hai tầng (một mô hình siêu nhỏ chỉ trả lời "tile có tàu không" trước khi chạy detector) để tiết kiệm năng lượng.

### 10.5 Dữ liệu sát với tàu cá Việt Nam

**Vấn đề:** tàu trong DOTA chủ yếu là du thuyền và thuyền ở bến (Mỹ, châu Âu, Trung Quốc). Đội tàu cá Việt Nam khác cả về **kích thước** lẫn **hình thái** (vỏ gỗ, sơn màu, đậu dày đặc ở cửa sông và cảng cá).

- **Kích thước:** theo Tổng cục Thống kê (01/12/2023), cả nước có 83.740 tàu cá; nhóm 6–12 m chiếm 51,7%, nhóm 12–15 m chiếm 17,3%, phần còn lại khoảng 31% (cần xác minh tổng có gồm tàu dưới 6 m không, và ghi nguồn đầy đủ). Đổi sang pixel:

  | Nhóm tàu | GSD 0,5 m | GSD 1 m | GSD 2 m |
  |---|---|---|---|
  | 6–12 m (52%) | 12–24 px | 6–12 px | 3–6 px |
  | 12–15 m (17%) | 24–30 px | 12–15 px | 6–7,5 px |
  | ≥ 15 m (31%) | ≥ 30 px | ≥ 15 px | ≥ 7,5 px |

  DOTA v1.0 không có nhãn tàu dưới khoảng 10 px, nên ở GSD 1 m hơn nửa đội tàu cá Việt Nam rơi vào vùng model chưa từng học.

**Dữ liệu có thể dùng** (đã tìm, chưa có dataset công khai nào riêng cho tàu cá Đông Nam Á):

| Dataset | Giúp gì | Lưu ý |
|---|---|---|
| **DOTA v1.5** | Cùng ảnh với v1.0, bổ sung nhãn vật thể rất nhỏ (dưới khoảng 10 px) và lớp `container crane`; Ultralytics có `DOTAv1.5.yaml` | Giải quyết vấn đề **kích thước**, không giải quyết **hình thái**. **Đã chọn làm dataset chính** (xem §5.2) |
| **FAIR1M** | Ảnh Gaofen-2 / Google Earth ven biển Trung Quốc, GSD khoảng 0,3–0,8 m, OBB, có lớp riêng **Fishing Boat** và Motorboat | Gần hình thái tàu cá châu Á nhất (giả thuyết, cần tự xem ảnh). Bản đầy đủ cần đăng ký trên trang Gaofen Challenge; giấy phép chưa xác nhận; nhãn XML phải tự chuyển định dạng |
| **ShipRSImageNet** | Có lớp Fishing Vessel, OBB, ảnh WorldView-3 0,3 m | Số tàu cá nhiều khả năng ít (17,5 nghìn tàu chia cho 50 lớp) |

**Cách làm nếu chọn hướng này:**
1. **E3':** đánh giá model E1 (train trên DOTA) trên lớp Fishing Boat của FAIR1M, không train thêm. Trả lời câu hỏi "model học trên DOTA phát hiện tàu cá châu Á tốt đến đâu?". Có thể thay cho E3 (HRSC2016), vì HRSC2016 chủ yếu là tàu lớn.
2. **E5 (nếu còn thời gian):** fine-tune thêm với tàu cá FAIR1M, đo khoảng cách miền thu hẹp bao nhiêu, nhất là recall nhóm tàu dưới 20 px.
3. **Phép thử thực tế:** tự gán nhãn 20–50 ảnh cảng cá Việt Nam độ phân giải cao (chú ý giấy phép nguồn ảnh).

**Vì sao không thay DOTA làm dataset chính:** Ultralytics không hỗ trợ sẵn FAIR1M (tốn thêm khoảng 1 ngày cho chuyển định dạng, cắt tile, kiểm tra nhãn); mất mốc so sánh với model pretrained, bảng số của Ultralytics và server đánh giá DOTA; việc tải bản đầy đủ chưa chắc chắn.

---

## 11. Hạn chế và rủi ro

| Hạn chế | Giải thích | Hướng xử lý |
|---|---|---|
| Domain gap | DOTA là ảnh Google Earth, khác cảm biến thực tế | Fine-tune trên dữ liệu đích |
| GSD | Không dùng được cho tàu nhỏ trên Sentinel-2 10 m | Nêu rõ phạm vi áp dụng |
| Đánh giá trên val, mức tile | Không phải test chính thức | Ghi rõ trong README |
| Đo trên CPU laptop | Không phải phần cứng bay (công suất, nhiệt, bức xạ) | Nêu là mô phỏng; đo Jetson nếu có |
| Hướng trục ≠ hướng đi | Không phân biệt mũi/đuôi | Dùng vệt sóng hoặc AIS |
| Mây | Quang học không thấy dưới mây | SAR |
| Giấy phép | DOTA chỉ dùng học thuật; Ultralytics AGPL-3.0 | Dữ liệu và license riêng nếu thương mại hóa |
| Không có nhãn tàu nhỏ | DOTA v1.0 không gán nhãn tàu dưới khoảng 10 px; model chưa học, và val không đo được tàu cỡ này | Đã chuyển sang DOTA v1.5 (§5.2), nhưng v1.5 cũng chỉ có 47 tàu dưới 10 px ở val; nêu rõ phạm vi GSD áp dụng |
| Khác loại tàu | DOTA chủ yếu là du thuyền, thuyền ở bến; khác tàu cá vỏ gỗ của Việt Nam | Đánh giá trên FAIR1M Fishing Boat, dữ liệu đích (§10.5) |
| Nhiễu nhãn | Có thuyền nhỏ không được gán nhãn; tàu trên cạn (bãi đỗ) vẫn gán `ship` | Khi phân tích lỗi, tách "báo nhầm thật" và "nhãn thiếu" |
| Val bị vài ảnh chi phối | Một ảnh val chứa khoảng 15% số tàu của cả tập val | Báo thêm kết quả theo từng ảnh hoặc loại bỏ ảnh đó để so sánh |

> Người phỏng vấn đánh giá cao ứng viên **tự nói ra giới hạn** hơn là ứng viên chỉ khoe số đẹp.

---

## 12. Câu hỏi phỏng vấn có thể gặp

**Về bài toán và mô hình**

1. **Vì sao dùng OBB thay vì hộp thẳng?** → Tàu dài, hẹp, xoay tùy ý; hộp thẳng ở cảng đông chồng nhau và chứa nhiều nền; OBB còn cho hướng trục và kích thước chính xác hơn.
2. **Vấn đề biên góc là gì?** → Góc tuần hoàn nên học trực tiếp bị gián đoạn ở biên; coi hộp là phân phối Gauss và dùng ProbIoU thì hai hộp gần trùng nhau luôn có loss nhỏ.
3. **Vì sao cắt tile có overlap, ghép kết quả thế nào?** → Thu nhỏ ảnh làm tàu biến mất; overlap giữ tàu ở đường cắt nằm trọn trong một tile; sau đó gộp hộp trùng bằng IoU đa giác.
4. **mAP50 khác mAP50-95 thế nào? Bạn ưu tiên gì?** → mAP50-95 đòi khớp chặt hơn; giám sát biển ưu tiên recall nhưng phải kiểm soát báo nhầm; chọn ngưỡng theo nhu cầu vận hành và băng thông.
5. **Vì sao dùng YOLO thay vì mô hình học thuật (Oriented R-CNN…)?** → Ưu tiên edge: một giai đoạn, xuất định dạng dễ, hệ sinh thái nén tốt; mô hình học thuật có thể chính xác hơn nhưng nặng hơn.

**Về edge và vệ tinh**

6. **INT8 mất bao nhiêu độ chính xác, vì sao, giảm mất mát thế nào?** → Trả lời bằng số của bạn; nguyên nhân là sai số làm tròn ở phần dự đoán hộp và vật thể nhỏ; cải thiện bằng dữ liệu hiệu chỉnh tốt, giữ vài lớp ở FP16, hoặc QAT.
7. **Đo độ trễ thế nào cho đúng?** → Mỗi lần một ảnh, khởi động trước, đo nhiều lần, báo median/p90, ghi phần cứng.
8. **Đưa lên vệ tinh thật cần gì thêm?** → Phần cứng cụ thể (ngân sách công suất, RAM), kiểm thử bức xạ, cơ chế cập nhật mô hình an toàn từ mặt đất, giám sát sức khỏe mô hình, dữ liệu từ chính cảm biến.

**Về mở rộng và bảo mật**

9. **Chuyển sang SAR khác gì?** → Speckle, 1–2 kênh, thang dB, nhiễu sóng biển; phương pháp cổ điển CFAR.
10. **Dark vessel là gì, phát hiện thế nào?** → Tàu không phát AIS; ghép phát hiện từ ảnh với AIS theo thời gian và vị trí.
11. **Kẻ tấn công muốn mô hình bỏ sót tàu thì sao?** → Miếng dán đối kháng, đầu độc dữ liệu, sửa trọng số khi tải lên; phòng thủ bằng huấn luyện đối kháng, ký số mô hình, giám sát bất thường.

**Về cách bạn làm (vì bạn vibe code — chắc chắn sẽ bị hỏi)**

12. **Phần nào bạn tự quyết định, phần nào AI làm?** → Trả lời thẳng: bạn thiết kế thí nghiệm, chọn dữ liệu, cách đánh giá và phân tích lỗi; AI hỗ trợ viết code; bạn kiểm tra kết quả bằng cách nào (vẽ lại nhãn, đối chiếu bản đồ…).
13. **Bạn đã phát hiện lỗi nào trong code AI viết?** → Chuẩn bị sẵn 1–2 ví dụ thật trong quá trình làm (ví dụ tọa độ lệch, nhãn sai lớp). Câu chuyện này cho thấy bạn làm chủ được công cụ.
14. **Nếu có thêm 1 tháng?** → Dữ liệu đích, SAR, QAT, đo trên phần cứng thật có đo công suất, ghép AIS thật.
15. **Model này dùng được cho tàu cá Việt Nam không?** → Trả lời bằng phép đổi mét sang pixel ở §10.5: phụ thuộc GSD của cảm biến; DOTA gần như không có tàu dưới 10 px (kể cả v1.5) và chủ yếu là du thuyền; hướng xử lý là FAIR1M Fishing Boat và dữ liệu đích.

---

## 13. Checklist hoàn thành

**Hiểu biết (tự kiểm tra bằng cách giải thích to thành tiếng)**
- [ ] GSD, và tính được tàu dài bao nhiêu pixel
- [ ] OBB, vấn đề biên góc, ProbIoU
- [ ] P, R, AP, mAP50, mAP50-95
- [ ] PTQ vs QAT, vai trò dữ liệu hiệu chỉnh
- [ ] Hệ tọa độ, GeoTIFF, GeoJSON
- [ ] Nút thắt downlink và lợi ích on-board

**Sản phẩm**
- [ ] Thống kê và biểu đồ dữ liệu ship
- [ ] Đã kiểm tra nhãn sau khi cắt tile bằng mắt
- [ ] Bảng (A): E0, E1, E2
- [ ] Phân tích lỗi có hình và chú thích của bạn
- [ ] Bảng (B): FP32 / FP16 / INT8
- [ ] Ảnh lớn → bản đồ đúng vị trí, bảng (C), biểu đồ downlink vs recall
- [ ] Demo (link hoặc video)
- [ ] README có giấy phép và giới hạn
- [ ] Slide 5 phút, đã tập nói
- [ ] 1–2 câu chuyện về lỗi bạn tìm ra trong code AI

**Mở rộng (chọn 1)**
- [ ] SAR · [ ] Bảo mật / SEU · [ ] Đánh giá chéo HRSC2016 · [ ] Tàu cá kiểu Việt Nam (FAIR1M, §10.5)

---

## 14. Tài liệu tham khảo

**Tài liệu công cụ**
- Ultralytics OBB: https://docs.ultralytics.com/tasks/obb/
- Ultralytics DOTA và công cụ cắt tile: https://docs.ultralytics.com/datasets/obb/dota-v2/
- Ultralytics Export (ONNX, OpenVINO, TensorRT, INT8): https://docs.ultralytics.com/modes/export/
- rasterio, leafmap, Gradio, QGIS: xem trang chính thức của từng công cụ

**Dataset**
- DOTA: https://captain-whu.github.io/DOTA/
- xView3-SAR: https://iuu.xview.us/
- HRSC2016, ShipRSImageNet, SSDD, HRSID: trang chính thức hoặc GitHub của từng dataset
- Danh sách tổng hợp trên GitHub: `satellite-image-deep-learning` (robmarkcole), `awesome-satellite-imagery-datasets` (chrieke)

**Paper nên đọc (ít nhất phần tóm tắt và hình)**
- Xia et al., *DOTA: A Large-scale Dataset for Object Detection in Aerial Images* (CVPR 2018)
- Llerena et al., *Gaussian Bounding Boxes and Probabilistic IoU for Rotated Object Detection* (ProbIoU)
- Paolo et al., *xView3-SAR: Detecting Dark Fishing Activity Using Synthetic Aperture Radar Imagery* (NeurIPS 2022)
- Giuffrida et al., *The Φ-Sat-1 Mission: The First On-Board Deep Neural Network Demonstrator for Satellite Earth Observation*

**Từ cẩm nang VinSPACE trong Project:** mục 2.2 (các bài toán CV), 3.1 (Top 1: On-board Ship Detector), 3.4 (CV × Security), 4.1 (lộ trình tuần 2).
