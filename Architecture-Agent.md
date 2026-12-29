# Thiết kế Kiến trúc Hệ thống AI Vấn Đáp Tự Động (Oral Exam Agent)

---

## 1. Các bài toán lớn cần giải quyết

Để hệ thống hoạt động ổn định trong thực tế (môi trường thi/vấn đáp trực tiếp với nhiều sinh viên), cần giải quyết 4 bài toán cốt lõi:

1. **Bài toán nhận diện người nói & đồng bộ lượt (Speaker Attribution & Turn-taking):**
   * Phân biệt chính xác ai đang nói (SV A, SV B, hay giám khảo) và đối chiếu đúng với `student_id` trong DB.
   * Xác định chính xác khi nào sinh viên *dứt lời* (End of Turn) để AI không ngắt lời quá sớm hoặc chờ quá lâu.
2. **Bài toán quản lý Context & Trạng thái (State & Context Management):**
   * Tránh phình context (context bloat) và quên thông tin (context drift) khi phiên vấn đáp kéo dài hoặc có nhiều sinh viên nói xen kẽ.
   * Tách biệt rõ dữ liệu lưu trữ có cấu trúc (`Memory State` gồm trạng thái, `proof`, `note`) và lịch sử hội thoại thô (`raw_transcript_log`).
3. **Bài toán đánh giá & hỏi xoáy (Rubric Evaluation & Guardrailed Follow-up):**
   * So khớp tài liệu để trích xuất **bằng chứng (`proof`)** và phân loại câu trả lời thành 3 trạng thái: **`PASS`**, **`PASS + EXTEND`**, và **`NOT_PASS`**.
   * Sinh câu hỏi mở rộng (với câu `PASS + EXTEND`) hoặc hỏi xoáy gợi mở ý thiếu (với câu `NOT_PASS`) mà **không được lộ đáp án** trong Rubric.
4. **Bài toán độ trễ & điều kiện dừng (Latency & Stop Condition):**
   * Đảm bảo thời gian phản hồi giữa các lượt hỏi - đáp đủ nhanh để giữ trải nghiệm hội thoại tự nhiên.
   * Ngăn chặn vòng lặp hỏi vô tận bằng ngưỡng cụ thể (`max_turns`, giới hạn thời gian).

---

## 2. Workflow Agent (Không bao gồm phần Voice)

Trong luồng này, **Main Agent** giữ **list câu hỏi** và **Memory**. Với mỗi câu hỏi, hệ thống luôn gọi **Sub-Agent 1 (Evaluator)** trước để so khớp tài liệu, trích xuất `proof` lưu vào Memory và phân loại thành 3 loại. **Sub-Agent 2 (Examiner)** xử lý vòng lặp hỏi tiếp cho Loại 2 & Loại 3 kèm ghi `note`. Cuối cùng, **Sub-Agent 3 (Grader)** tổng hợp toàn bộ `proof` và `note` trong Memory để xuất feedback và bảng điểm.

```mermaid
flowchart TD
    Start([Bắt đầu buổi vấn đáp]) --> Main[Main Agent<br/>• Giữ List câu hỏi<br/>• Giữ Memory: Proof, Note, Trạng thái]

    Main -->|Lấy câu hỏi hiện tại<br/>+ câu trả lời SV| Sub1[Sub-Agent 1: Evaluator<br/>• So khớp tài liệu / Rubric<br/>• Tìm proof bằng chứng<br/>• Phân loại 3 trạng thái]

    Sub1 -->|Lưu proof + kết quả<br/>vào Memory| Decision{Phân loại<br/>3 trạng thái?}

    Decision -->|Loại 1: PASS<br/>Đạt đủ ý| NextQ[Chuyển câu kế tiếp]

    Decision -->|Loại 2: PASS + EXTEND<br/>Có thể mở rộng thêm| Sub2[Sub-Agent 2: Examiner<br/>• mode = extend: Hỏi sâu/mở rộng<br/>• mode = remediate: Hỏi xoáy ý thiếu]
    Decision -->|Loại 3: NOT_PASS<br/>Thiếu ý / chưa đạt| Sub2

    Sub2 -->|Ghi note & proof mới<br/>vào Memory| LoopCheck{Trả lời OK<br/>HOẶC đạt ngưỡng<br/>max_turns?}

    LoopCheck -->|Chưa đạt &<br/>chưa hết lượt| WaitSV[Chờ SV trả lời tiếp]
    WaitSV --> Sub2

    LoopCheck -->|Trả lời OK -> PASS<br/>HOẶC hết ngưỡng| NextQ

    NextQ -->|Còn câu hỏi| Main
    NextQ -->|Hết list câu hỏi| Sub3[Sub-Agent 3: Grader<br/>• Đọc Memory: Proof + Note<br/>• Tổng hợp điểm & Feedback]
    Sub3 --> End([Xuất Báo cáo & Kết thúc])
```

---

### 2.1. Phân tích từng Node: Hướng phát triển & Tham khảo

| Node | Vai trò chính | Hướng có thể phát triển thêm | Công nghệ / Pattern tham khảo |
| :--- | :--- | :--- | :--- |
| **Main Agent (List & Memory)** | Giữ danh sách câu hỏi, lưu `Memory` (trạng thái, `proof`, `note`), điều phối gọi Sub-Agent. | Nâng cấp sang **Adaptive Difficulty**: tự động chọn câu hỏi tiếp theo trong list dựa trên phong độ SV (dễ/khó dần); thêm cơ chế **checkpoint/replay** để phúc khảo. | **Supervisor / Router Pattern** (LangGraph, CrewAI), **Redis / Structured State** (Pydantic / TypedDict). |
| **Sub-Agent 1: Evaluator** | So khớp câu trả lời với tài liệu/rubric, trích xuất **`proof`**, phân loại thành 3 nhánh (`PASS`, `PASS + EXTEND`, `NOT_PASS`). | Hỗ trợ chấm các câu hỏi mở có **nhiều cách diễn đạt tương đương**; gắn chính xác đoạn trích/số trang tài liệu vào `proof`. | **LLM-as-a-Judge**, **Structured Outputs** (JSON mode), **Rubric-based Grading**. |
| **Sub-Agent 2: Examiner** | Nhận nhánh 2 (`PASS + EXTEND`) và nhánh 3 (`NOT_PASS`) để hỏi tiếp tới ngưỡng `max_turns` và ghi **`note`**. | Phân biệt rõ giọng điệu qua biến `mode` (`extend`: gợi mở tư duy nâng cao; `remediate`: hỏi xoáy kéo lại ý thiếu); chống hỏi lặp ý và cấm lộ đáp án. | **Socratic Questioning Prompting**, **Guardrails AI / NeMo Guardrails**. |
| **Sub-Agent 3: Grader** | Tổng hợp toàn bộ **`proof`** và **`note`** trong Memory sau khi hết list câu hỏi để xuất điểm và feedback. | Tự động sinh **lộ trình ôn tập** gợi ý tài liệu/slide môn học tương ứng với các ý sinh viên bị `NOT_PASS` hoặc chưa mở rộng được. | **Report Generation Pipeline**, **RAG** (map ý thiếu với trang slide/giáo trình). |

---

### 2.2. Một số cải tiến khả thi & Trade-off của từng Node

| Node | Cải tiến khả thi | Lợi ích (Pros) | Đánh đổi (Trade-off) |
| :--- | :--- | :--- | :--- |
| **Main Agent** | Chuyển logic rẽ nhánh (Loại 1/2/3, kiểm tra `max_turns`, chuyển câu) sang **Rule-based (`if/else`)** thay vì gọi LLM. | Độ trễ gần như **0ms**, tiết kiệm token, không bao giờ rẽ nhánh sai. | Kém linh hoạt với ngoại lệ (ví dụ: SV xin bỏ qua câu hoặc hỏi lại đề) — cần thêm intent classifier nhỏ nếu muốn xử lý. |
| **Sub-Agent 1 (Evaluator)** | Dùng **model nhỏ/nhanh** (ví dụ: Flash/Mini) kết hợp **Structured JSON Output** để trả `{ label, proof }`. | Giảm mạnh thời gian chờ giữa các lượt nói (latency), chi phí thấp. | Có thể giảm độ nhạy với các câu trả lời quá chuyên sâu hoặc nhiều thuật ngữ khó/mơ hồ. |
| **Sub-Agent 2 (Examiner)** | Áp dụng **Context Slicing** (chỉ truyền `mode`, `proof`/ý thiếu + 1 lượt gần nhất) và thêm **lớp check Guardrail** chống lộ đáp án. | Tránh loạn context, câu hỏi ngắn gọn và bám sát mục tiêu hơn, an toàn hơn. | Nếu SV nhắc lại ý từ rất nhiều lượt trước, Examiner có thể thiếu ngữ cảnh để kết nối tự nhiên. |
| **Sub-Agent 2 (Examiner)** | **Streaming** câu hỏi thẳng sang TTS ngay khi LLM vừa sinh những từ đầu tiên. | Trải nghiệm hội thoại thời gian thực (real-time), giảm cảm giác chờ đợi. | Khó chạy bộ lọc kiểm tra "lộ đáp án" (post-generation guardrail) trước khi phát âm thanh ra loa. |
| **Sub-Agent 3 (Grader)** | Chạy **bất đồng bộ (Async/Background)** sau khi SV kết thúc buổi thi. | Không làm chậm luồng hỏi - đáp trực tiếp; có thể dùng model mạnh nhất để chấm và viết feedback sâu sắc. | Sinh viên không nhận được bảng điểm tổng kết tức thì trong giây đầu tiên sau khi vừa dứt lời. |

---

## 3. Phần Voice: Tổng quan nhận diện người nói (A, B trong DB)

Mục tiêu của tầng Voice là chuyển luồng âm thanh trực tiếp thành `{ student_id, text }` chính xác cho **Người A**, **Người B** (đã đăng ký mẫu giọng nói trong DB trước buổi thi).

### 3.1. Hướng 1: Sử dụng WhisperLiveKit (End-to-End Streaming)

Hướng này tận dụng **WhisperLiveKit** để gộp chung việc phát hiện giọng nói, chuyển văn bản thời gian thực (streaming STT) và tách người nói (diarization), sau đó mới map nhãn speaker với DB.

```mermaid
flowchart LR
    MIC[/"Audio Stream\n(Mic phòng thi)"/]

    subgraph WLK ["WhisperLiveKit Pipeline"]
        VAD_STT["LocalAgreement / Streaming STT\n(Whisper Real-time)"]
        DIAR["Diarization Module\n(Tách luồng Người 1, Người 2)"]
    end

    MAP["Speaker Matching\n(Map nhãn tạm -> A / B trong DB)"]
    DB_V[("Voiceprint DB\n(SV A, SV B)")]
    OUT[("Output chuẩn hóa\n{ student_id: A/B, text }")]

    MIC --> VAD_STT
    MIC --> DIAR
    VAD_STT --> MAP
    DIAR --> MAP
    DB_V -.->|So khớp mẫu giọng| MAP
    MAP --> OUT
```

* **Ưu điểm:** Triển khai nhanh, hỗ trợ streaming text theo thời gian thực tốt, ít phải tự ghép nối nhiều thư viện VAD/STT rời rạc.
* **Nhược điểm:** Khó tùy biến sâu ở bước lọc nhiễu hoặc tách giọng nếu sinh viên A và B nói chồng lên nhau; việc map nhãn tạm (`Speaker 1`, `Speaker 2`) cố định với SV A/B trong DB vẫn cần bước đối chiếu embedding.

---

### 3.2. Hướng 2: Sử dụng Silero VAD + Speaker Embedding + STT (Modular Pipeline)

Hướng này tách bạch từng khâu xử lý thành các module độc lập, cho phép kiểm soát chính xác **End of Turn** và đối chiếu trực tiếp giọng nói với DB.

```mermaid
flowchart LR
    MIC[/"Audio Stream\n(Mic phòng thi)"/]
    VAD["Silero VAD\n(Lọc khoảng lặng &\nCắt đoạn Speech Chunk)"]

    subgraph PARALLEL ["Xử lý song song trên từng Chunk"]
        EMB["Speaker Embedding\n(VD: ECAPA-TDNN / Resemblyzer)"]
        STT["STT Engine\n(Whisper / FastConformer)"]
    end

    DB_V[("Vector DB / Voiceprint DB\n(Embedding của SV A, SV B)")]
    MATCH["Cosine Similarity Query\n(Xác định A, B hay Unknown)"]
    OUT[("Output chuẩn hóa\n{ student_id: A/B, text }")]

    MIC --> VAD
    VAD -->|Audio Chunk khi dứt lời| EMB
    VAD -->|Audio Chunk khi dứt lời| STT

    EMB -->|Vector giọng nói| MATCH
    DB_V -.->|Query vector gần nhất| MATCH

    MATCH --> OUT
    STT -->|Transcript text| OUT
```

* **Ưu điểm:** Kiểm soát rất chặt bước cắt câu (**Silero VAD** nhẹ, chạy CPU nhanh, ít nhiễu), chạy **song song** bước nhận diện người nói và chuyển văn bản giúp tối ưu độ trễ, dễ mở rộng thêm nhiều sinh viên trong DB.
* **Nhược điểm:** Phải tự quản lý logic gom đoạn âm thanh (buffering), ngưỡng cắt khoảng lặng (silence threshold) và đồng bộ giữa kết quả `STT` với `Speaker Matching` khi có nhiều người nói nối tiếp nhau rất nhanh.