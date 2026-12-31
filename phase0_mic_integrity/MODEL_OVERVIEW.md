# Tổng quan Model Giám sát Micro (`mic_integrity.onnx` — Phiên bản v3)

> Tài liệu này giải thích bằng ngôn ngữ dễ hiểu (không yêu cầu kiến thức chuyên sâu về AI) về mục đích, cách hoạt động, lý do chọn công nghệ và quá trình huấn luyện của model **`mic_integrity.onnx`** trong hệ thống vấn đáp tự động **PACE**.

---

## 1. Bối cảnh & Nhiệm vụ của Model trong hệ thống PACE

Trong kiến trúc mới của hệ thống thi vấn đáp **PACE**, **mỗi sinh viên sử dụng 1 máy tính riêng (1 micro riêng)** khi tham gia phòng thi.

Để hệ thống hoạt động trọn vẹn, có **3 thành phần AI phối hợp nối tiếp nhau** (mỗi thành phần làm 1 việc riêng, không chồng chéo):

| Thành phần AI | Tên model | Nhiệm vụ dễ hiểu |
| :--- | :--- | :--- |
| **1. Nghe chữ (ASR)** | Whisper (`large-v3`) | Nghe xem sinh viên đang nói **nội dung gì** để chuyển thành văn bản cho hệ thống chấm điểm. |
| **2. Nhận diện chất giọng (Đôi tai)** | WeSpeaker (`resnet34-LM` có sẵn trong PACE) | Không quan tâm nội dung; chỉ nghe **chất giọng** để tạo "dấu vân tay giọng nói" ở Pha 0 và chấm điểm xem giọng hiện tại giống ai bao nhiêu %. |
| **3. Ra quyết định cảnh báo (Bộ não)** | **`mic_integrity.onnx` (Model tự train — LightGBM)** | **Nhận điểm giống giọng nói từ WeSpeaker + độ ồn + so sánh âm lượng giữa các máy trong phòng** để bật đúng loại cảnh báo theo thời gian thực xuyên suốt buổi thi. |

### Cụ thể `mic_integrity.onnx` phân loại 4 trạng thái nào?
Cứ mỗi **1.5 giây** trong suốt buổi thi, model trả ra 1 trong 4 quyết định sau cho từng micro sinh viên:

1. **`OWNER_OK`** — Đúng giọng sinh viên chủ máy đang trả lời bình thường $\rightarrow$ **Cho qua**.
2. **`PEER_BLEED`** — Giọng của **sinh viên khác trong cùng phòng thi** bị lọt sang mic máy này $\rightarrow$ **Bật cảnh báo: *"Các sinh viên đang ngồi quá gần nhau"*** *(lỗi bố trí chỗ ngồi, không báo oan thành gian lận)*.
3. **`UNKNOWN_VOICE`** — Xuất hiện **giọng nói lạ không thuộc danh sách sinh viên phòng thi** (ví dụ: người ngoài nhắc bài, nói hộ) $\rightarrow$ **Bật cảnh báo: *"Phát hiện giọng nói lạ xuất hiện vào mic"***.
4. **`NOISE_UNCERTAIN`** — Tiếng ồn môi trường, quạt, gõ phím hoặc âm thanh quá ngắn chưa đủ kết luận $\rightarrow$ **Bỏ qua** để tránh làm phiền bằng cảnh báo giả.

---

## 2. Tại sao cần train Model này thay vì viết mấy dòng `if/else` đơn giản?

Thoạt nhìn, nhiều người sẽ nghĩ chỉ cần viết 1 dòng code: *"nếu độ giống chủ máy < 0.5 thì báo giọng lạ"*. Trong thực tế phòng thi, cách đó **rất dễ báo sai** vì 3 vấn đề vật lý:

1. **Giọng lọt từ xa bị méo:** Khi SV B ngồi gần và nói, giọng B truyền qua không khí lọt sang mic máy A sẽ bị nhỏ đi và vang phòng $\rightarrow$ điểm nhận diện giọng B trên máy A bị tụt xuống thấp $\rightarrow$ nếu chỉ dùng ngưỡng `if/else` đơn giản sẽ **báo oan SV B thành "giọng lạ / gian lận"**.
2. **Mỗi laptop/điện thoại có độ nhạy mic khác nhau:** Có máy thu âm rất to (`-15 dB`), có máy thu rất nhỏ (`-35 dB`), thậm chí trình duyệt bật sẵn tự kích âm (AGC) hút tiếng ồn xung quanh.
3. **Lợi thế "mỗi SV 1 máy" (Cross-Mic Sync):** Khi mic máy A nghe thấy tiếng nói nhỏ nhưng **tại đúng mili-giây đó mic máy B đang kêu rất to**, thì gần như chắc chắn đó là **giọng B lọt sang A (`PEER_BLEED`)** chứ không phải người lạ! Ngược lại, nếu mic A có giọng khác chủ máy nhưng **tất cả các máy khác trong phòng đều im lặng**, đó mới là **giọng lạ (`UNKNOWN_VOICE`)**.

Model `mic_integrity.onnx` được huấn luyện để **kết hợp đồng thời cả 12 tín hiệu** (độ khớp giọng với chủ máy, độ khớp với các bạn cùng phòng, mức chênh lệch giữa người khớp nhất và người đứng nhì, độ ồn SNR, tỷ lệ tiếng nói, và so sánh âm lượng giữa các máy) — việc mà con người không thể tự ngồi mò bằng tay cho chính xác trong mọi tình huống được.

---

## 3. Tại sao lại chọn thuật toán LightGBM (xuất sang ONNX)?

Nhiều người thắc mắc: *"Thời đại của Deep Learning và LLM rồi, sao lại chọn LightGBM — nó có bị cũ không?"*

**Câu trả lời là KHÔNG — đây chính là lựa chọn chuẩn mực nhất trong công nghiệp AI hiện nay cho bài toán này:**

- **Deep Learning / AI lớn** dùng cho dữ liệu thô (*âm thanh, ảnh, văn bản*). Hệ thống PACE **đã dùng Deep Learning** ở đúng chỗ cần dùng (`WeSpeaker ResNet34` nghe âm thanh thô, `Whisper large-v3` nghe chữ).
- **LightGBM (Gradient Boosted Decision Trees)** là thuật toán "vua" cho **dữ liệu dạng bảng số** (ở đây là bảng **12 con số** đầu vào). Nó hoạt động bằng cách xây **300 cây quyết định nối tiếp nhau**: Cây 1 tìm quy tắc tổng quát nhất, Cây 2 tập trung sửa các ca khó mà Cây 1 đoán sai, Cây 3 sửa tiếp cho Cây 1+2... lặp lại 300 vòng.
- **Định dạng ONNX:** Sau khi train xong, 300 cây quyết định đó được đóng gói thành 1 file nhẹ duy nhất **`mic_integrity.onnx` (1.67 MB)**, chạy độc lập trên CPU thông thường, **không cần GPU** và **không tranh tài nguyên với Whisper**.

### Bằng chứng thực nghiệm (So kè 4 trường phái thuật toán trên cùng 1.600 mẫu test)

Để không chọn theo cảm tính, nhóm đã huấn luyện và so sánh trực tiếp 4 họ thuật toán khác nhau (Tuyến tính, Bagging, Boosting, Mạng nơ-ron) trên cùng tập dữ liệu:

| Thuật toán | Macro-F1 (Tổng thể) | Bắt lỗi ngồi gần (`PEER_BLEED`) | Bắt giọng lạ (`UNKNOWN_VOICE`) | Thời gian train |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM (Được chọn)** | **93.78%** | 91.40% | **88.54%** *(Cao nhất)* | 0.76 giây |
| **MLP (Mạng nơ-ron 64-32)** | 93.75% | 92.45% | 87.00% | 0.40 giây |
| **RandomForest** | 93.71% | 92.24% | 86.07% | 0.60 giây |
| **LogisticRegression** | 93.36% | 92.87% | 84.83% | 0.04 giây |

**4 lý do chốt chọn LightGBM + ONNX:**
1. **Chính xác cao nhất** về cả điểm tổng thể (`Macro-F1 = 93.78%`) lẫn khả năng phát hiện giọng lạ (`88.54%`), vượt qua cả mạng nơ-ron `MLP`.
2. **Siêu nhanh & siêu nhẹ:** Chạy thực tế trên CPU chỉ mất **`0.17 ms`** (chưa tới 1/5000 giây), nặng chỉ **1.67 MB**.
3. **Ổn định trên mọi thiết bị (Gain-Invariant):** Không bị phụ thuộc vào âm lượng mic to hay nhỏ.
4. **Dễ bảo trì & nâng cấp:** Khi có thêm log dữ liệu thi thật, chỉ mất **< 1 giây trên CPU** để huấn luyện lại bản mới.

---

## 4. Model đã được huấn luyện (Train) như thế nào?

Toàn bộ bước xử lý âm thanh nặng được chạy trên máy chủ đám mây **Kaggle**, trải qua **4 bước khép kín**:

```mermaid
flowchart LR
    S1["1. Gom dữ liệu thật<br/>VIVOS + Mozilla v28<br/>+ MUSAN + RIRS"] --> S2["2. Giả lập 11.200<br/>phòng thi 3D ảo<br/>(pyroomacoustics)"]
    S2 --> S3["3. Trích 12 chỉ số<br/>bằng WeSpeaker<br/>resnet34-LM của PACE"]
    S3 --> S4["4. Train LightGBM<br/>300 cây quyết định<br/>-> mic_integrity.onnx"]
```

### Bước 1: Nguồn dữ liệu thực tế & Chống gian lận tập test
- **Giọng nói tiếng Việt thật (>200 người nói):** Kết hợp bộ **VIVOS** (65 người nói chuẩn, Zenodo) và **Mozilla Common Voice Vietnamese v28.0** (tải chính chủ từ Mozilla Data Collective, đa dạng vùng miền và nhiều loại mic laptop/điện thoại).
- **Nhiễu & Vang phòng thật:** Kết hợp **OpenSLR RIRS_NOISES** và **MUSAN** (tiếng ồn môi trường, tạp âm sinh hoạt).
- **Chia tách tuyệt đối theo người nói (Speaker-Disjoint Split):** 70% người nói vào tập `train` (8.000 mẫu), 15% vào `val` (1.600 mẫu), 15% vào `test` (1.600 mẫu). Nhờ vậy lúc kiểm định, model phải đánh giá trên **100% giọng người mới chưa từng nghe qua**.

### Bước 2: Giả lập phòng thi 3D bằng vật lý âm học (`pyroomacoustics`)
- Thay vì phải đi ghi âm thủ công hàng chục nghìn buổi thi, hệ thống dùng công thức vật lý âm học dựng **11.200 phòng thi 3D ảo** (diện tích 5–9m, độ vang phòng RT60 tự nhiên, đặt 4–5 bàn sinh viên với 4–5 mic riêng, cộng sai lệch độ nhạy mic ±6 dB, nhiễu nền và hiệu ứng AGC).
- Hệ thống tự dàn dựng đủ 4 tình huống (`OWNER_OK`, `PEER_BLEED`, `UNKNOWN_VOICE`, `NOISE_UNCERTAIN`) nên **tự động có nhãn đúng 100%**.

### Bước 3: Trích xuất đúng 12 chỉ số "Bất biến với độ lớn mic" (Gain-Invariant)
- Dùng **chính model `onnx-community/wespeaker-voxceleb-resnet34-LM` của PACE** để chấm điểm độ giống giọng nói (đảm bảo lúc train và lúc chạy thật trên PACE dùng chung 1 thước đo).
- **Quá trình tiến hóa thực tế qua 3 phiên bản (v1 $\rightarrow$ v2 $\rightarrow$ v3):**
  - *Phiên bản v1:* Đạt 98% trên dữ liệu mô phỏng nhưng khi kiểm tra hành vi bị phát hiện "học vẹt" theo ngưỡng âm lượng quá to (`> -12 dB`).
  - *Phiên bản v2:* Chuẩn hóa lại độ nhạy mic laptop ngẫu nhiên ±6 dB $\rightarrow$ vượt qua `5/5` kịch bản chuẩn, nhưng khi test bằng **file `.m4a` thu thật bằng điện thoại** (âm lượng nhỏ `-33/-41 dB`) vẫn bị lệch do có 4 cột dBFS tuyệt đối.
  - *Phiên bản v3 (Hiện tại):* **Loại bỏ hoàn toàn 4 cột dBFS tuyệt đối**, chỉ giữ **12 chỉ số tương đối** (độ khớp giọng nói, chênh lệch điểm giữa chủ máy & bạn, SNR trên nền ồn, hiệu số dB giữa các máy, số máy đang nói đồng thời). Kết quả: **PASS `6/6` kịch bản** và **đoán chuẩn 100% trên file `.m4a` thu thật bằng điện thoại + laptop**!

### Bước 4: Huấn luyện LightGBM & Xuất ONNX
- LightGBM học từ 8.000 mẫu của tập `train`, đặt trọng số ưu tiên nhẹ cho lớp `PEER_BLEED` (`1.6x`) để tránh báo oan "ngồi gần" thành "giọng lạ", sau đó đóng gói sang **`mic_integrity.onnx`**.

---

## 5. Quá trình chạy chi tiết trong hệ thống PACE (Production Flow)

```mermaid
flowchart TD
    P0["PHA 0: Trước khi thi<br/>• Mỗi máy đo nhiễu nền (3s)<br/>• Từng SV đọc mẫu giọng (6s) -> WeSpeaker lưu dấu vân tay<br/>• Active Bleed Test: báo ngay nếu lúc A đọc mà mic B thu quá to"]
    --> RT["TRONG LÚC THI (Lặp mỗi 1.0–1.5 giây)<br/>• Thu đồng thời cửa sổ 1.5s trên tất cả mic trong phòng<br/>• WeSpeaker chấm SimOwn, SimPeer<br/>• Tính 12 chỉ số Gain-Invariant"]
    --> ONNX["mic_integrity.onnx (0.17 ms trên CPU)<br/>Phân loại: OWNER_OK / PEER_BLEED / UNKNOWN_VOICE / NOISE"]
    --> DEB["Bộ lọc chống nhiễu (Debounce 2 cửa sổ liên tiếp)<br/>Chỉ bật cảnh báo khi 2 cửa sổ liên tiếp cùng báo lỗi (conf >= 0.60)"]
    --> UI["Gửi JSON Event sang PACE-BE<br/>• WARNING_PROXIMITY (Ngồi quá gần)<br/>• ALERT_UNKNOWN_SPEAKER (Giọng nói lạ)"]
```

### Điểm mấu chốt giúp hệ thống ổn định ngoài đời thật:
1. **Kiểm tra ngay từ Pha 0 (`check_phase0_active_bleed`):** Phát hiện và yêu cầu giãn khoảng cách **trước khi bắt đầu thi** nếu 2 máy ngồi quá sát nhau.
2. **Chống báo động giả (`Debounce 2 cửa sổ liên tiếp`):** Vì một lát cắt 1.5 giây đơn lẻ đôi lúc có thể bị nhiễu nhẹ, hệ thống chỉ đẩy cảnh báo lên giao diện khi **2 cửa sổ liên tiếp** đều xác nhận cùng một lỗi với độ tin cậy $\ge 60\%$.
3. **Đóng gói siêu gọn cho `WhisperLiveKit-PACE`:** Toàn bộ gói tích hợp nằm gọn trong `phase0_mic_integrity/pace_package/` gồm đúng 3 file (`mic_integrity.onnx`, `mic_integrity_guard.py`, `metadata.json`), không cần cài thêm bất kỳ thư viện nào mới cho PACE.
