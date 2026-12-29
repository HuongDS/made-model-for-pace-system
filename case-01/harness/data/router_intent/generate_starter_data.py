"""Generate realistic Vietnamese-English starter dataset for router_intent_model.

Splits:
  - train.jsonl       (600 samples)
  - val.jsonl         (150 samples)
  - golden_test.jsonl (150 samples — distinct phrasings to test generalization)

Labels:
  ANSWER | REPEAT | CLARIFY | SKIP | OFF_TOPIC
"""

from __future__ import annotations

import json
import random
from pathlib import Path

RNG = random.Random(42)

# ---------- Training / Val pool (diverse student oral-exam phrasings) ----------
TECH_TOPICS = [
    "JWT gồm 3 phần là Header Payload và Signature để xác thực stateless",
    "WebRTC dùng kết nối UDP peer to peer nên độ trễ âm thanh rất thấp",
    "ACID trong database đảm bảo tính nguyên tử nhất quán cô lập và bền vững",
    "TCP bắt tay 3 bước SYN SYN-ACK và ACK trước khi truyền dữ liệu",
    "REST API dùng các phương thức HTTP như GET POST PUT DELETE theo tài nguyên",
    "Deadlock xảy ra khi hai tiến trình giữ tài nguyên và chờ lẫn nhau",
    "Redis lưu dữ liệu trên RAM nên tốc độ đọc ghi nhanh hơn ổ cứng rất nhiều",
    "Docker đóng gói ứng dụng cùng môi trường vào container để chạy đồng nhất",
    "OAuth2 tách biệt bước ủy quyền bằng Access Token và Refresh Token",
    "Indexing trong SQL dùng B-Tree giúp truy vấn nhanh hơn nhưng tốn bộ nhớ hơn",
    "Load balancer phân phối request đều sang các server để tránh quá tải",
    "Microservices chia hệ thống thành các service độc lập dễ scale từng phần",
    "HTTPS mã hóa dữ liệu truyền tải bằng TLS để chống nghe lén man in the middle",
    "Cross-Encoder chấm trực tiếp cặp câu hỏi và câu trả lời nên chính xác hơn",
    "Silero VAD giúp phát hiện đoạn có tiếng người nói và lọc bỏ khoảng lặng",
    "Cosine Similarity đo góc giữa hai vector embedding để xem hai giọng có giống nhau không",
    "AEC khử tiếng vọng loa bằng cách trừ tín hiệu echo reference khỏi micro",
    "Cache giảm tải cho database bằng cách lưu tạm kết quả hay truy vấn",
    "Async giúp xử lý các tác vụ nặng ở nền mà không chặn luồng chính",
    "Primary key định danh duy nhất mỗi dòng còn foreign key liên kết hai bảng",
]

ANSWER_PREFIXES = [
    "dạ theo em thì",
    "em nghĩ là",
    "theo nhóm em tìm hiểu",
    "cái này là",
    "dạ em xin trả lời,",
    "em bổ sung thêm ý bạn A là",
    "theo em nhớ thì",
    "à",
    "dạ",
    "",
]

REPEAT_TRAIN = [
    "thầy đọc lại câu hỏi giúp em với ạ",
    "em nghe chưa rõ câu hỏi, đọc lại được không ạ",
    "mic hơi rè nên nhóm em không nghe kịp, nhắc lại đề giúp em",
    "cho em nghe lại câu hỏi vừa rồi với",
    "thầy nói lại đề bài một lần nữa được không",
    "em bị lỡ đoạn đầu câu hỏi, thầy nhắc lại ạ",
    "nhắc lại câu hỏi giúp nhóm em với",
    "đọc chậm lại câu hỏi giúp em được không ạ",
    "vừa nãy hơi ồn em chưa nghe kịp đề",
    "thầy lặp lại câu hỏi đi ạ",
    "cho nhóm em nghe lại câu này với",
    "em nghe không rõ, thầy nói lại được không",
    "lặp lại đề giúp em với thầy ơi",
    "câu hỏi vừa rồi là gì vậy thầy, em nghe chưa rõ",
    "thầy nhắc lại yêu cầu câu này đi ạ",
]

CLARIFY_TRAIN = [
    "ý thầy là hỏi về phần kiến trúc hay phần code ạ",
    "câu này cần giải thích chi tiết từng bước hay chỉ nêu ý chính thôi ạ",
    "cho em hỏi lại là thuật ngữ này đang xét trong mạng LAN hay WAN ạ",
    "thầy làm rõ giúp em từ khóa này trong đề được không",
    "em chưa hiểu rõ vế thứ hai của câu hỏi lắm ạ",
    "câu này có cần lấy ví dụ thực tế không thầy",
    "phạm vi câu hỏi là nói về phía client hay server ạ",
    "ý đề bài là so sánh hiệu năng hay so sánh bảo mật ạ",
    "câu hỏi này mình trả lời theo đồ án của nhóm hay lý thuyết chung ạ",
    "em muốn xác nhận lại là thầy đang hỏi bạn B hay hỏi cả nhóm ạ",
    "cho em hỏi rõ hơn một chút về điều kiện của bài toán này",
    "ý là chỉ cần phân tích ưu nhược điểm thôi đúng không thầy",
    "câu này có giới hạn thời gian trả lời không ạ",
    "thầy giải thích lại giúp em cụm từ này nghĩa là gì ạ",
    "mình chỉ cần nêu mô hình tổng quan hay đi sâu vào công thức ạ",
]

SKIP_TRAIN = [
    "câu này nhóm em chưa chuẩn bị kỹ, cho nhóm em bỏ qua ạ",
    "em xin phép skip câu này sang câu tiếp theo ạ",
    "phần này tụi em không nhớ rõ, qua câu khác đi thầy",
    "nhóm em bí câu này rồi, thầy chuyển câu tiếp giúp em",
    "dạ câu này em không biết, xin bỏ qua ạ",
    "cả nhóm thống nhất skip câu này ạ",
    "cho tụi em pass câu này sang câu kế tiếp nhé thầy",
    "phần này nhóm em chưa làm tới, bỏ qua được không ạ",
    "em chịu câu này rồi, thầy hỏi câu khác đi ạ",
    "nhóm em xin nhường qua câu tiếp theo ạ",
    "không ai trong nhóm nhớ phần này, cho qua câu sau ạ",
    "skip câu này giúp nhóm em với ạ",
    "dạ em xin bỏ qua câu hỏi này",
    "chuyển sang câu mới đi thầy ơi, câu này tụi em chịu",
    "tụi em xin pass câu này luôn ạ",
]

OFF_TOPIC_TRAIN = [
    "ê mày chỉnh lại cái mic gần chút coi",
    "khoan đã để tao uống ngụm nước cái",
    "máy lạnh phòng này lạnh quá trời",
    "mày nói trước đi tao quên mất rồi",
    "ơ cái màn hình nó bị chớp kìa",
    "đợi xíu mạng hơi lag hay sao á",
    "hôm nay thi xong đi ăn gì tụi bay",
    "im lặng cho bạn nói coi mấy đứa",
    "cái ghế này kêu cót két quá",
    "mấy giờ rồi nhỉ sắp hết tiết chưa",
    "ê kéo cái laptop qua đây tao nhìn với",
    "tắt giùm cái quạt đi ồn quá",
    "ủa nãy điểm danh chưa ta",
    "bạn kia ngồi dịch vào trong chút đi",
    "alo alo test mic một hai ba",
]

FILLER_SUFFIXES = ["", " ạ", " nha", " thầy ơi", " nhé", " giúp em"]

# ---------- Distinct Golden Test Set phrasings (unseen templates!) ----------
GOLDEN_ANSWER = [
    "theo kiến thức em học thì hashing một chiều không giải mã ngược được như encryption",
    "em xin giải thích cơ chế garbage collection là tự động thu hồi vùng nhớ không còn tham chiếu",
    "trong hệ thống phân tán thì CAP theorem chỉ chọn được tối đa hai trong ba tính chất",
    "bạn C nói đúng rồi em bổ sung thêm là WebSocket giữ kết nối hai chiều liên tục",
    "dạ DNS có nhiệm vụ phân giải tên miền thành địa chỉ IP để trình duyệt kết nối",
    "ở đây ta dùng ONNX Runtime để tối ưu tốc độ suy luận model ngay trên CPU",
    "theo em điểm khác biệt lớn nhất giữa process và thread là thread dùng chung bộ nhớ",
    "em trả lời phần này là SQL injection xảy ra khi nối chuỗi trực tiếp vào câu truy vấn",
    "mục đích của chuẩn hóa database là giảm dư thừa dữ liệu và tránh bất thường khi cập nhật",
    "trong Git thì rebase viết lại lịch sử commit thành đường thẳng còn merge tạo commit gộp",
    "khi dùng message queue như Kafka thì producer và consumer tách rời nhau không bị nghẽn",
    "em bổ sung là rate limiting chặn spam request để bảo vệ API khỏi bị quá tải",
    "cơ chế virtual memory cho phép chạy chương trình lớn hơn dung lượng RAM vật lý",
    "dạ theo em REST là kiểu kiến trúc còn GraphQL cho client tự chọn đúng field cần lấy",
    "kỹ thuật LoRA chỉ train thêm ma trận hạng thấp nên tiết kiệm VRAM hơn full fine-tune",
    "ở pha khởi tạo thì mỗi sinh viên đọc mẫu để trích voice embedding lưu vào cơ sở dữ liệu",
    "em hiểu là CDN đặt bản sao nội dung tĩnh ở các node gần người dùng để tải nhanh hơn",
    "dạ bộ nhớ đệm L1 L2 trong CPU nhanh hơn RAM rất nhiều nhưng dung lượng nhỏ",
    "theo nhóm em thì CI CD tự động hóa quy trình build test và deploy mỗi khi push code",
    "em xin trả lời câu này là Docker image là khuôn mẫu bất biến còn container là bản đang chạy",
    "điểm mạnh của LightGBM là chia cây theo lá nên train rất nhanh trên dữ liệu dạng bảng",
    "khi sử dụng HTTPS thì chứng chỉ số SSL giúp xác minh danh tính của máy chủ",
    "em thấy sự khác nhau là UDP không đảm bảo thứ tự gói tin nhưng bù lại rất nhanh",
    "dạ kỹ thuật sharding chia ngang dữ liệu sang nhiều máy chủ database để mở rộng tải",
    "theo em hiểu thì embedding biến văn bản hoặc giọng nói thành vector số nhiều chiều",
    "ở bài toán phân loại mất cân bằng thì Macro F1 đánh giá công bằng hơn Accuracy",
    "em trả lời là reverse proxy như Nginx đứng trước backend để định tuyến và bảo mật",
    "dạ deadlock có bốn điều kiện cần trong đó có giữ và chờ cùng chu trình chờ vòng",
    "theo em thì transaction phải rollback toàn bộ nếu một bước ở giữa bị lỗi",
    "em bổ sung ý là batch normalization giúp ổn định phân phối đầu vào các tầng mạng nơ ron",
]

GOLDEN_REPEAT = [
    "thầy vui lòng phát lại câu hỏi được không ạ",
    "em bị mất tập trung đoạn vừa rồi, đọc lại đề giúp em",
    "âm thanh hơi nhỏ nên tụi em chưa nghe rõ câu hỏi",
    "cho em nghe lại nguyên văn câu hỏi vừa nãy với ạ",
    "nhắc lại đề bài giùm nhóm em một lượt nữa ạ",
    "em không nghe kịp vế cuối câu hỏi, thầy nói lại nhé",
    "phiền thầy đọc lại câu vừa rồi chậm hơn chút ạ",
    "loa vừa bị giật nên em không nghe rõ đề bài",
    "thầy lặp lại giúp em câu hỏi hiện tại với",
    "em chưa kịp nghe rõ câu hỏi, xin đọc lại ạ",
    "câu hỏi nãy bị rè quá, thầy nhắc lại giùm em",
    "nhóm em muốn nghe lại câu hỏi thêm một lần nữa",
    "thầy đọc lại đề giúp tụi em nắm chắc hơn ạ",
    "vừa có tiếng ồn bên ngoài nên em không nghe rõ câu hỏi",
    "xin phép cho em nghe lại đề câu này ạ",
    "đọc lại câu hỏi giùm em với ạ em lỡ mất đoạn đầu",
    "thầy nói lại câu vừa rồi được không em nghe không rõ",
    "nhắc lại giùm tụi em câu hỏi số này với",
    "em nghe chưa thủng câu hỏi, thầy phát lại giúp em",
    "cho tụi em nghe lại câu hỏi vừa xong đi ạ",
    "thầy nhắc lại câu hỏi giùm em một lần nữa nha",
    "loa nhỏ quá em chưa nghe rõ đề thầy đọc lại ạ",
    "bị ngắt tiếng giữa chừng rồi, thầy đọc lại câu hỏi nhé",
    "em xin nghe lại đề bài câu vừa rồi ạ",
    "thầy phát lại câu hỏi giúp cả nhóm với ạ",
    "không nghe rõ câu hỏi lắm, đọc lại hộ em với",
    "thầy nhắc lại đề giúp em nghe chưa kịp",
    "cho em xin nghe lại câu hỏi lúc nãy ạ",
    "nhắc lại câu hỏi vừa rồi giùm em được không",
    "em bỏ lỡ đoạn đầu, thầy đọc lại câu hỏi nhé",
]

GOLDEN_CLARIFY = [
    "thầy cho em hỏi câu này chỉ cần nói khái niệm hay phải nêu cả ứng dụng ạ",
    "phần này mình xét trong ngữ cảnh hệ thống nhỏ hay hệ thống lớn vậy thầy",
    "em chưa rõ ý thầy muốn tụi em phân tích theo góc độ kỹ thuật hay nghiệp vụ",
    "câu này có bắt buộc phải kể tên công cụ cụ thể không ạ",
    "ý câu hỏi là so sánh hai thuật toán về bộ nhớ hay thời gian chạy ạ",
    "cho em xác nhận lại là chỉ cần trả lời một ý hay phải đủ cả hai vế ạ",
    "thầy giải thích giúp em yêu cầu của vế sau với ạ",
    "câu này tụi em trả lời dựa trên slide bài giảng hay mở rộng ngoài cũng được ạ",
    "em hỏi chút là câu này dành riêng cho bạn A hay ai trả lời cũng được",
    "ý đề là nói về nguyên nhân gây lỗi hay cách khắc phục lỗi vậy ạ",
    "mình có cần vẽ hay mô tả chi tiết luồng dữ liệu không thầy",
    "em chưa hiểu rõ phạm vi của câu hỏi này lắm, thầy gợi ý phạm vi giúp em",
    "câu này yêu cầu nêu định nghĩa ngắn gọn thôi đúng không ạ",
    "thầy nói rõ hơn giúp em chỗ điều kiện biên trong câu hỏi với",
    "phần này mình đang nói về lớp mạng hay lớp ứng dụng ạ",
    "em muốn hỏi lại là ví dụ minh họa có bắt buộc không ạ",
    "câu hỏi này đang nhắm tới nhược điểm hay ưu điểm của mô hình vậy thầy",
    "cho em làm rõ là thuật ngữ này thầy đang dùng theo nghĩa nào ạ",
    "ý thầy là nhóm em phải trình bày cả quy trình triển khai luôn ạ",
    "em chưa rõ câu này hỏi về phía người dùng hay phía máy chủ",
    "mình chỉ cần so sánh hai phương án thôi phải không thầy",
    "thầy làm rõ giúp tụi em tiêu chí cần tập trung trong câu này ạ",
    "em hỏi lại chút là câu này có tính vào phần mở rộng không ạ",
    "câu này cần nêu công thức toán học hay giải thích bằng lời là được ạ",
    "ý của câu hỏi là hỏi về bảo mật dữ liệu hay hiệu năng hệ thống ạ",
    "cho em hỏi lại phạm vi trả lời của câu này đến mức nào ạ",
    "thầy giải thích thêm chút về bối cảnh câu hỏi giúp nhóm em",
    "em chưa hiểu từ khóa thứ hai trong đề lắm thầy nói rõ hơn được không",
    "câu này mình tập trung vào giải pháp hiện tại hay hướng phát triển ạ",
    "thầy xác nhận giúp em là câu này hỏi riêng em đúng không ạ",
]

GOLDEN_SKIP = [
    "câu này vượt quá phần chuẩn bị của nhóm, cho tụi em bỏ qua ạ",
    "tụi em xin phép không trả lời câu này và chuyển sang câu kế tiếp",
    "phần kiến thức này cả nhóm đều quên mất, thầy cho qua câu khác nhé",
    "em không nắm được phần này nên xin skip ạ",
    "nhóm em thống nhất bỏ qua câu hỏi này luôn ạ",
    "thầy chuyển giúp tụi em sang câu tiếp theo, câu này chịu rồi",
    "dạ tụi em xin pass câu này để tiết kiệm thời gian ạ",
    "không bạn nào trong nhóm trả lời được câu này, cho qua đi thầy",
    "em xin phép bỏ qua câu này vì chưa đọc tới phần đó",
    "chuyển câu kế tiếp giúp nhóm em với ạ, câu này tụi em bí",
    "dạ nhóm em bỏ qua câu này luôn nhé thầy",
    "em chịu thua câu này rồi, thầy sang câu mới đi ạ",
    "câu này khó quá nhóm em xin pass ạ",
    "cho tụi em skip câu hỏi hiện tại sang câu sau nhé",
    "phần này em chưa ôn nên xin phép không trả lời ạ",
    "cả nhóm không nhớ phần này, thầy bỏ qua giùm tụi em",
    "xin chuyển thẳng sang câu tiếp theo luôn ạ",
    "tụi em đầu hàng câu này, sang câu khác đi thầy",
    "em xin pass câu này ạ",
    "nhóm em không trả lời được câu này, thầy cho qua nhé",
    "bỏ qua câu hiện tại giúp tụi em với ạ",
    "phần này tụi em chưa kịp xem lại, xin skip ạ",
    "dạ em không biết câu này, chuyển câu khác giúp em",
    "nhóm em xin bỏ câu này để qua câu mới ạ",
    "thầy cho tụi em qua câu tiếp theo luôn đi ạ",
    "em không nhớ kiến thức chỗ này nên xin bỏ qua",
    "tụi em xin phép skip luôn câu hỏi này",
    "câu này cả nhóm bó tay rồi, qua câu sau thôi ạ",
    "cho nhóm em bỏ qua câu này sang câu kế nhé",
    "dạ xin skip câu này ạ",
]

GOLDEN_OFF_TOPIC = [
    "ê đưa tao mượn cây bút ghi lại cái",
    "chỉnh cái micro xích qua giữa bàn đi mày",
    "phòng này ồn quá ngoài hành lang nói to ghê",
    "để tao tắt chuông điện thoại cái quên mất",
    "mày ngồi gần máy tính bấm nút giùm tao đi",
    "ủa pin laptop còn bao nhiêu phần trăm vậy",
    "đừng rung chân nữa rung cả cái bàn kìa",
    "khoan uống miếng nước đã khô cổ quá",
    "trời ơi ngoài kia sắp mưa rồi kìa",
    "nhích cái ghế ra cho tao đi qua chút",
    "mày nói nhỏ thôi coi chừng mic thu hết bây giờ",
    "đợi xíu tao chỉnh lại kính đã",
    "cái đèn trên trần nhà nhấp nháy khó chịu ghê",
    "nãy quên gửi slide lên nhóm lớp rồi",
    "im lặng chút đi mấy đứa bên cạnh ơi",
    "cắm sạc laptop vô đi kẻo sập nguồn bây giờ",
    "ê tao ngồi chỗ này mic có bắt rõ không",
    "chờ xíu mở cửa sổ ra cho đỡ bí",
    "mày ho thì che miệng lại né cái mic ra",
    "hình như quạt điều hòa kêu hơi to nhỉ",
    "bấm lại nút nguồn cái loa coi nó sáng đèn chưa",
    "thôi đừng nói chuyện riêng nữa tập trung đi",
    "ê lát thi xong xuống căn tin mua nước nha",
    "cái dây mic hơi ngắn kéo nhẹ thôi đứt bây giờ",
    "để tao đẩy cái chai nước ra xa bàn phím",
    "mày đọc nhỏ nhỏ thôi ai cũng nghe kìa",
    "sao hôm nay phòng thi nóng hơn mọi hôm ta",
    "alo kiểm tra âm thanh coi có tín hiệu chưa",
    "đứng dậy đóng giùm cánh cửa lại đi ồn quá",
    "ê đừng bấm chuột lung tung nữa",
]


def _augment(base_list: list[str], target_count: int, label: str) -> list[dict]:
    rows: list[dict] = []
    for i in range(target_count):
        base = base_list[i % len(base_list)]
        if label == "ANSWER":
            prefix = RNG.choice(ANSWER_PREFIXES)
            text = f"{prefix} {base}".strip()
        else:
            suffix = RNG.choice(FILLER_SUFFIXES)
            text = f"{base}{suffix}".strip()
        rows.append({"text": text, "label": label})
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    out_dir = Path(__file__).resolve().parent

    # Train: 120 samples per class = 600 samples
    train_rows = (
        _augment(TECH_TOPICS, 120, "ANSWER")
        + _augment(REPEAT_TRAIN, 120, "REPEAT")
        + _augment(CLARIFY_TRAIN, 120, "CLARIFY")
        + _augment(SKIP_TRAIN, 120, "SKIP")
        + _augment(OFF_TOPIC_TRAIN, 120, "OFF_TOPIC")
    )
    RNG.shuffle(train_rows)

    # Val: 30 samples per class + 25 harder unseen/noisy STT cases = 175 samples
    val_hard = [
        {"text": "em nghe bi re qua thay nhac lai de giup em", "label": "REPEAT"},
        {"text": "doc lai cau hoi di thay oi", "label": "REPEAT"},
        {"text": "cho em nghe lai de duoc khong", "label": "REPEAT"},
        {"text": "loa bi ngat tieng em chua nghe kip", "label": "REPEAT"},
        {"text": "nhac lai cau vua roi giup nhom em", "label": "REPEAT"},
        {"text": "y thay la hoi phan kien truc hay code", "label": "CLARIFY"},
        {"text": "cau nay co can lay vi du khong thay", "label": "CLARIFY"},
        {"text": "thay giai thich ro hon ve sau giup em", "label": "CLARIFY"},
        {"text": "cau nay hoi rieng em hay ca nhom vay", "label": "CLARIFY"},
        {"text": "pham vi cau hoi la client hay server a", "label": "CLARIFY"},
        {"text": "cau nay nhom em xin bo qua a", "label": "SKIP"},
        {"text": "skip cau nay sang cau khac di thay", "label": "SKIP"},
        {"text": "tui em bi cau nay roi cho qua nhe", "label": "SKIP"},
        {"text": "em khong nho phan nay xin pass a", "label": "SKIP"},
        {"text": "chuyen sang cau tiep theo giup em", "label": "SKIP"},
        {"text": "e may chinh lai cai mic gan chut coi", "label": "OFF_TOPIC"},
        {"text": "khoan uong ngum nuoc da kho co qua", "label": "OFF_TOPIC"},
        {"text": "phong nay lanh qua tat bot quat di", "label": "OFF_TOPIC"},
        {"text": "alo test mic mot hai ba", "label": "OFF_TOPIC"},
        {"text": "im lang cho ban noi coi may dua", "label": "OFF_TOPIC"},
        {"text": "theo em jwt gom header payload va signature", "label": "ANSWER"},
        {"text": "redis luu tren ram nen doc ghi rat nhanh", "label": "ANSWER"},
        {"text": "webrtc dung udp nen do tre am thanh thap", "label": "ANSWER"},
        {"text": "tcp bat tay 3 buoc syn syn ack va ack", "label": "ANSWER"},
        {"text": "docker dong goi ung dung vao container", "label": "ANSWER"},
    ]

    val_rows = (
        _augment(TECH_TOPICS, 30, "ANSWER")
        + _augment(REPEAT_TRAIN, 30, "REPEAT")
        + _augment(CLARIFY_TRAIN, 30, "CLARIFY")
        + _augment(SKIP_TRAIN, 30, "SKIP")
        + _augment(OFF_TOPIC_TRAIN, 30, "OFF_TOPIC")
        + val_hard
    )
    RNG.shuffle(val_rows)

    # Locked Golden Test: 30 unseen sentences/class + 20 harder noisy STT cases = 170 samples
    golden_hard = [
        {"text": "thay doc lai giup em voi a", "label": "REPEAT"},
        {"text": "em khong nghe ro de bai lam", "label": "REPEAT"},
        {"text": "phat lai cau hoi giup tui em", "label": "REPEAT"},
        {"text": "vua on qua em lo mat cau hoi", "label": "REPEAT"},
        {"text": "cau nay tra loi theo slide hay ngoai cung duoc", "label": "CLARIFY"},
        {"text": "y thay la so sanh bao mat hay toc do", "label": "CLARIFY"},
        {"text": "cho em hoi lai pham vi cau nay", "label": "CLARIFY"},
        {"text": "co bat buoc neu cong thuc khong thay", "label": "CLARIFY"},
        {"text": "nhom em xin skip cau nay luon", "label": "SKIP"},
        {"text": "bo qua cau nay sang cau sau di thay", "label": "SKIP"},
        {"text": "em chiu cau nay roi cho qua a", "label": "SKIP"},
        {"text": "xin pass cau hoi hien tai", "label": "SKIP"},
        {"text": "e keo cai laptop qua day coi", "label": "OFF_TOPIC"},
        {"text": "cam sac vo di sap het pin roi", "label": "OFF_TOPIC"},
        {"text": "dung rung chan nua may oi", "label": "OFF_TOPIC"},
        {"text": "ngoai hanh lang on qua dong cua lai di", "label": "OFF_TOPIC"},
        {"text": "em tra loi la https ma hoa bang tls", "label": "ANSWER"},
        {"text": "bo sung them la cache giam tai cho database", "label": "ANSWER"},
        {"text": "deadlock xay ra khi hai tien trinh cho nhau", "label": "ANSWER"},
        {"text": "acid dam bao tinh nguyen tu va ben vung", "label": "ANSWER"},
    ]

    golden_rows = (
        [{"text": t, "label": "ANSWER"} for t in GOLDEN_ANSWER]
        + [{"text": t, "label": "REPEAT"} for t in GOLDEN_REPEAT]
        + [{"text": t, "label": "CLARIFY"} for t in GOLDEN_CLARIFY]
        + [{"text": t, "label": "SKIP"} for t in GOLDEN_SKIP]
        + [{"text": t, "label": "OFF_TOPIC"} for t in GOLDEN_OFF_TOPIC]
        + golden_hard
    )
    RNG.shuffle(golden_rows)

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)
    write_jsonl(out_dir / "golden_test.jsonl", golden_rows)

    print(
        f"Generated datasets in {out_dir}:\n"
        f"  train.jsonl       : {len(train_rows)} samples\n"
        f"  val.jsonl         : {len(val_rows)} samples\n"
        f"  golden_test.jsonl : {len(golden_rows)} samples (LOCKED)"
    )


if __name__ == "__main__":
    main()
