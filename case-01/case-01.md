I. Khởi tạo phòng thi và đăng kí giọng nói:

* Tiến hành lấy mẫu giọng nói, sinh viên sẽ đọc 1 đoạn văn ngắn (giới thiệu bản thân - 5-8s) để thu trọn âm sắc, cao độ đặc trưng của mỗi người.
* Ở bước này, mỗi người phải ngồi đúng vị trí của mình, nếu có xê dịch thì lúc thi thật giọng nói sẽ bị sai lệch khá nhiều.
* Tiếp theo là bước embedding, tiến hành **nén đặc trưng giọng nói của từng sinh viên thành 1 vector số**. Để giải quyết được bài toán nhận diện người nói, thì hệ thống hiện tại sẽ sử dụng 2 bộ công cụ:

&#x09;1. WeSpeaker: [github](https://github.com/wenet-e2e/wespeaker)

&#x09;- OpenSource phổ biến cho việc trích xuất đặc trưng người nói.

&#x09;2. CAM++: [paper](https://arxiv.org/pdf/2303.00332)

&#x09;- Kiến trúc mạng nơ-ron để trích xuất giọng nói.

* Hệ thống hiện tại xử lý bài toán như sau:

&#x09;+ Lưu giọng nói của sinh viên thành các vector.

&#x09;+ Khi phiên vấn đáp bắt đầu, có giọng nói của ai, thì hệ thống sẽ lấy đoạn voice đó chuyển thành vector rồi tính góc giữa vector đó với vector ban đầu thu được để nhận biết được sinh viên nào đang nói.

* Đo ngưỡng nhiễu nền bằng cách thu thử vài giây lúc cả phòng yên lặng để đo độ ồn môi trường, từ đó suy ra ngưỡng phát hiện giọng nói, để tránh nhận nhầm tiếng ồn thành lời nói.
* Chạy thêm 1 bước test độ tách giọng, đem các vector giọng nói của sinh viên vừa đăng ký để đem đi so sánh chéo với nhau, nếu có từ 2 vector giống nhau trở lên thì hệ thống sẽ cảnh báo để thu lại (xê dịch vị trí ngồi gần xa,...) để tránh nhầm lẫn trong quá trình thi.

###### **=> Kết thúc bước chuẩn bị, thứ hệ thống có là vector giọng nói của từng sinh viên, mức lọc ồn của phòng, đảm bảo phân biệt được các sinh viên với nhau ở mức tốt nhất.**



II. Tầng 3A:

* Nhiệm vụ của tầng này là cầm danh sách câu hỏi, chọn câu hỏi tiếp theo, đưa vào bộ tiêu chí rubric, theo dõi quá trình trả lời của sinh viên để xem ai đang trả lời nhiều ai đang ít và quyết định bằng rule xem ở **chế độ nào (TARGETED / OPEN\_FLOOR).**
* Đây là tầng sẽ chạy hoàn toàn bằng code logic thuần.
* Tầng này cũng sẽ bơm các từ vựng tiếng anh chuyên ngành hay sử dụng lên cloud STT để nó nhận dạng chính xác hơn (**sẽ triển khai theo cách gọi LLM để lấy các từ khóa keyword sinh viên có thể sử dụng từ bộ câu hỏi + rubric + các tài liệu mà sinh viên báo cáo, bộ từ vựng này sẽ được chia thành 2 lớp, lớp đầu tiên là global - chứa các techstack chung của toàn bộ project, lớp per-question - chứa key của câu hỏi đó**) - Bước này sẽ cần harness hoặc chạy test rất nhiều và rất kĩ.
* Gửi đi câu hỏi được chọn cho tầng 3B để đọc câu hỏi cho cả nhóm nghe.
* Ô "chốt câu hiện tại - còn câu hỏi ?" sẽ được gọi khi nhận tín hiệu từ 2 mũi tên trỏ vào nó. Nếu là mũi tên cam thì nhóm xin next câu hỏi. Còn mũi tên đen là câu trả lời đã đạt tiêu chí hoặc đã hỏi xong phần mở rộng hoặc đã hết lượt hỏi xoáy.
* Ô phía dưới cũng sẽ chốt kết quả trả lời của câu hiện tại. Ví dụ: câu gốc sinh viên đã trả lời đúng, nhưng phần extend bị sai thì vẫn lưu lại kết quả trả lời đúng trước đó. Đồng thời nó cũng sẽ thực hiện bước kiểm tra xem còn câu hỏi trong danh sách câu hỏi không, nếu còn và chưa hết giờ thì sẽ tiếp tục hỏi. Nếu như đã hết câu hỏi hoặc hết thời gian thì sẽ theo mũi tên xanh xuống pha cuối.



III. Tầng 3B (Audio Output \& Vòng khép kín âm học):

* Đóng vai trò là đầu ra âm thanh (loa) giúp AI giao tiếp trực tiếp với sinh viên bằng giọng nói.
* Sử dụng Cloud Streaming TTS API (Azure / Google / ElevenLabs — hỗ trợ đọc mượt tiếng Việt pha thuật ngữ tiếng Anh) để đọc nội dung từ 3 nguồn: câu hỏi mới từ Tầng 3A (Orchestrator), câu hỏi xoáy/bổ sung/mở rộng từ Sub-Agent 2 (Examiner), và các câu nhắc nhở điều phối nhanh từ Tầng 2 (Router).
* Tích hợp 2 cơ chế xử lý âm học với Tầng 1: gửi Echo Reference Signal về AEC để khử tiếng vọng loa AI, và nhận tín hiệu Barge-in từ VAD để ngắt loa ngay lập tức khi sinh viên cắt ngang.
* Sau khi phát xong câu hỏi, hệ thống chuyển sang trạng thái chờ/lắng nghe, đóng vòng lặp hội thoại quay lại Tầng 1 (Mic phòng thi) để thu câu trả lời của 4–5 sinh viên.



IV. Tầng 1 (Audio Input \& Nhận diện 4–5 người nói):

* Thu âm thanh từ 4–5 sinh viên qua Mic hội nghị 360°, sau đó đi qua Audio Front-End \& AEC (dùng Echo Ref từ loa AI để khử vọng và lọc nhiễu nền) rồi tới Silero VAD + Barge-in để phát hiện lúc SV bắt đầu nói, khoảng lặng và ngắt loa ngay nếu SV chen ngang.
* Sau VAD, luồng âm thanh giọng nói được tách chạy song song 2 nhánh:
* Streaming STT Engine (Cloud): nhận Hotwords Việt–Anh theo câu từ Tầng 3A để chuyển giọng nói thành Text kèm mốc thời gian từng từ (Word-level Timestamps).
* Sliding-Window Speaker ID (Local CPU): trượt cửa sổ ngắn 1.0–1.5s (bước trượt 0.5s) bằng CAM++ / WeSpeaker để so khớp với Voiceprint DB, xác định chính xác SV nào đang nói ở từng thời điểm.
* Cuối cùng, Align Timestamps + Semantic EOT ghép kết quả từ 2 nhánh theo mốc thời gian để gán đúng student\_id cho từng cụm từ, chốt thời điểm SV thật sự dứt lời theo ngữ nghĩa, và gắn cờ OVERLAP / LOW\_CONF nếu nói chồng nhau trước khi đẩy dữ liệu sạch sang Tầng 2.



V. Tầng 2: 

* Đây là bộ não xử lý chiính của buổi vấn đáp.
* Đầu tiên, dữ liệu đi qua Turn \& Floor Router để phân loại lượt nói: nếu bị nói đè (OVERLAP), nói sai lượt, hoặc SV xin nhắc lại/làm rõ đề thì đẩy sang Phản hồi điều phối nhanh để phát câu nhắc qua Tầng 3B (không trừ lượt, không chấm); nếu cả nhóm xin bỏ qua (Skip) thì báo sang Tầng 3A để chốt câu; còn nếu là câu trả lời hợp lệ thì đẩy xuống Sub-Agent 1 (Evaluator).
* Sub-Agent 1 (Evaluator) (Cloud LLM) đọc Rubric và bằng chứng cũ từ Structured Memory, so khớp câu trả lời để tách công riêng cho từng student\_id, trích Proof nguyên văn kèm Audio Timestamp rồi cập nhật ngược vào Structured Memory (gồm 2 tầng: QuestionState theo dõi tiến độ câu hiện tại và StudentLedger lưu bằng chứng riêng của từng SV A..E).
* Tiếp theo, Rule-based State \& Floor Check (chạy bằng code if/else) kiểm tra tiến độ Rubric và max\_turns: nếu đã đạt đủ tiêu chí, xong phần mở rộng, hoặc hết lượt thì đẩy sang Tầng 3A để chốt câu và chuyển câu mới; nếu cần hỏi tiếp thì gọi Sub-Agent 2 (Examiner) kèm chế độ phù hợp (remediate hỏi xoáy ý thiếu, open\_supplement mời bạn khác bổ sung, hoặc extend hỏi mở rộng).
* Sub-Agent 2 (Examiner) (Cloud LLM) chỉ nhận ý còn thiếu và tên SV (áp dụng cơ chế Information Barrier — không thấy đáp án gốc để tránh lộ đáp án), sau đó ghi note lượt hỏi vào Structured Memory và stream câu hỏi xuống Tầng 3B (TTS) để đọc ra loa cho sinh viên trả lời tiếp.



VI. Pha cuối:

* Pha này chỉ chạy ngầm (bất đồng bộ) sau khi hết danh sách câu hỏi hoặc hết giờ thi, dùng để tổng hợp nhận xét và hồ sơ đối chiếu cho 4–5 sinh viên mà không thực hiện chấm điểm.
* Deterministic Evidence Aggregator (Code): Đọc dữ liệu từ StudentLedger trong Structured Memory, tổng hợp toàn bộ tiêu chí Rubric đạt/thiếu riêng cho từng SV (A..E) và phân loại rõ vai trò đóng góp ở mỗi lượt (trả lời đích danh, bổ sung, giành trả lời, hay mở rộng).
* Sub-Agent 3: Reviewer / Report (Cloud — Strong Model, Async): Dựa trên bảng tổng hợp từ bước trên, StudentLedger và link đoạn audio gốc từ Audio \& Transcript Archive, viết nhận xét cá nhân hóa (điểm mạnh / ý còn thiếu) cho từng SV, đối chiếu độ nhất quán của bằng chứng và gợi ý lộ trình ôn tập.
* Đầu ra: Xuất Báo cáo Đánh giá cá nhân 4–5 SV \& Hồ sơ Phúc khảo gồm nhận xét chi tiết, trích dẫn bằng chứng (Proof) và link đoạn audio gốc theo mốc thời gian (để giảng viên xem lại và tự quyết định điểm nếu cần).

