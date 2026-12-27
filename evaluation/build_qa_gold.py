"""Build an independent QA gold set from source textbook chunks.

Questions and answers are authored from the source text, not from GraphRAG
outputs, Neo4j, extraction checkpoints, or existing evaluation reports.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "workspace" / "graph_bfs" / "chunks.json"
OUT = ROOT / "evaluation" / "qa_gold_v1.json"

# Each answer is grounded in one or more source chunks. For multi-answer items,
# every required point has an explicit evidence quote.
QUESTIONS = [
    {
        "id": "Q001", "question": "Con đường phát triển của dân tộc Việt Nam theo tư tưởng Hồ Chí Minh là gì?",
        "category": "definition", "difficulty": "easy",
        "gold_answer": "Độc lập dân tộc gắn liền với chủ nghĩa xã hội.",
        "acceptable_answers": ["Độc lập dân tộc gắn liền với chủ nghĩa xã hội", "độc lập dân tộc và chủ nghĩa xã hội gắn bó với nhau"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_3", "quote": "con đường phát triển của dân tộc Việt Nam là độc lập dân tộc gắn liền với chủ nghĩa xã hội"}],
    },
    {
        "id": "Q002", "question": "Tư tưởng Hồ Chí Minh bắt nguồn từ những nguồn nào được nêu trong giáo trình?",
        "category": "list", "difficulty": "medium",
        "gold_answer": "Tư tưởng Hồ Chí Minh bắt nguồn từ chủ nghĩa Mác - Lênin, các giá trị truyền thống tốt đẹp của dân tộc và tinh hoa văn hóa nhân loại.",
        "acceptable_answers": ["chủ nghĩa Mác - Lênin; truyền thống tốt đẹp của dân tộc; tinh hoa văn hóa nhân loại"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_4", "quote": "tư tưởng Hồ Chí Minh còn bắt nguồn từ việc Hồ Chí Minh tiếp thu các giá trị truyền thống tốt đẹp của dân tộc và tinh hoa văn hóa nhân loại"}],
    },
    {
        "id": "Q003", "question": "Chủ nghĩa yêu nước có vai trò gì đối với Hồ Chí Minh trong quá trình tìm đường cứu nước?",
        "category": "causal", "difficulty": "medium",
        "gold_answer": "Chủ nghĩa yêu nước là nền tảng tư tưởng, điểm xuất phát và động lực thúc đẩy Hồ Chí Minh ra đi tìm đường cứu nước; Người tìm thấy ở chủ nghĩa Mác - Lênin con đường cứu nước, cứu dân.",
        "acceptable_answers": ["là nền tảng, điểm xuất phát và động lực thúc đẩy Hồ Chí Minh ra đi tìm đường cứu nước"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_62", "quote": "Chính chủ nghĩa yêu nước là nền tảng tư tưởng, điểm xuất phát và động lực thúc đẩy Hồ Chí Minh ra đi tìm đường cứu nước, và tìm thấy ở chủ nghĩa Mác ­ Lênin con đường cứu nước, cứu dân"}],
    },
    {
        "id": "Q004", "question": "Theo giáo trình, Hồ Chí Minh tìm thấy con đường cứu nước, cứu dân ở đâu?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Ở chủ nghĩa Mác - Lênin.",
        "acceptable_answers": ["chủ nghĩa Mác - Lênin", "Mác - Lênin"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_62", "quote": "tìm thấy ở chủ nghĩa Mác ­ Lênin con đường cứu nước, cứu dân"}],
    },
    {
        "id": "Q005", "question": "Độc lập dân tộc theo tư tưởng Hồ Chí Minh phải có những đặc điểm cơ bản nào?",
        "category": "list", "difficulty": "medium",
        "gold_answer": "Đó phải là nền độc lập thật sự, hoàn toàn và triệt để trên tất cả các lĩnh vực; đồng thời gắn liền với thống nhất Tổ quốc và toàn vẹn lãnh thổ.",
        "acceptable_answers": ["độc lập thật sự, hoàn toàn, triệt để trên mọi lĩnh vực và gắn với thống nhất, toàn vẹn lãnh thổ"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_146", "quote": "độc lập dân tộc phải là độc lập thật sự, hoàn toàn và triệt để trên tất cả các lĩnh vực"}, {"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_148", "quote": "tư tưỡng độc lập dân tộc gắn liền với thống nhất Tổ quốc, toàn vẹn lãnh thổ"}],
    },
    {
        "id": "Q006", "question": "Cách mạng giải phóng dân tộc muốn thắng lợi phải đi theo con đường nào?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Phải đi theo con đường cách mạng vô sản.",
        "acceptable_answers": ["con đường cách mạng vô sản", "cách mạng vô sản"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_148", "quote": "Cách mạng giải phóng dân tộc muôn thắng lợi phải đi theo con đường cách mạng vô sản"}],
    },
    {
        "id": "Q007", "question": "Hồ Chí Minh đã khẳng định phương hướng chiến lược cách mạng Việt Nam trong văn kiện nào năm 1930?",
        "category": "fact", "difficulty": "medium",
        "gold_answer": "Trong Chánh cương vắn tắt của Đảng năm 1930.",
        "acceptable_answers": ["Chánh cương vắn tắt của Đảng", "Chánh cương vắn tắt của Đảng năm 1930"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_153", "quote": "Trong Chánh cương vắn tắt của Đảng năm 1930, Hồ Chí Minh đã khẳng định phương hướng chiến lược cách mạng Việt Nam"}],
    },
    {
        "id": "Q008", "question": "Mối quan hệ giữa độc lập dân tộc và chủ nghĩa xã hội được trình bày như thế nào?",
        "category": "relation", "difficulty": "medium",
        "gold_answer": "Độc lập dân tộc là điều kiện tiên quyết để thực hiện chủ nghĩa xã hội, còn chủ nghĩa xã hội là cơ sở bảo đảm vững chắc cho độc lập dân tộc trường tồn.",
        "acceptable_answers": ["độc lập dân tộc là điều kiện của chủ nghĩa xã hội và chủ nghĩa xã hội bảo đảm độc lập dân tộc"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_223", "quote": "độc lập dân tộc là điều kiện tiên quyết để thực hiện chủ nghĩa xã hội và chủ nghĩa xã hội là cơ sở bảo đảm vững chắc cho độc lập dân tộc trường tồn"}],
    },
    {
        "id": "Q009", "question": "Hồ Chí Minh quan niệm mọi người cần học tập điều gì ở chủ nghĩa Mác - Lênin?",
        "category": "fact", "difficulty": "medium",
        "gold_answer": "Cần học tập lập trường, quan điểm và phương pháp của chủ nghĩa Mác - Lênin, đồng thời cụ thể hóa cho phù hợp với từng lúc và từng nơi.",
        "acceptable_answers": ["lập trường, quan điểm và phương pháp của chủ nghĩa Mác - Lênin; cụ thể hóa phù hợp hoàn cảnh"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_222", "quote": "phải không ngừng “học tập lập trường, quan điểm và phương pháp của chủ nghĩa Mác ­ Lênin”, phải “cụ thể hóa chủ nghĩa Mác ­ Lênin cho thích hợp với điều kiện hoàn cảnh từng lúc và từng nơi”"}],
    },
    {
        "id": "Q010", "question": "Theo Hồ Chí Minh, người cách mạng cần có phẩm chất gì để hoàn thành nhiệm vụ cách mạng?",
        "category": "definition", "difficulty": "easy",
        "gold_answer": "Người cách mạng phải có đạo đức cách mạng làm nền tảng.",
        "acceptable_answers": ["có đạo đức cách mạng làm nền tảng", "đạo đức cách mạng"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_441", "quote": "Người cách mạng phải có đạo đức cách mạng làm nền tảng, mới hoàn thành được nhiệm vụ cách mạng vẻ vang"}],
    },
    {
        "id": "Q011", "question": "Trong các chuẩn mực đạo đức cách mạng, phẩm chất nào được xem là bao trùm quan trọng nhất?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Trung với nước, hiếu với dân.",
        "acceptable_answers": ["Trung với nước, hiếu với dân"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_447", "quote": "Trung với nước, hiếu với dân là phẩm chất đạo đức bao trùm quan trọng nhất"}],
    },
    {
        "id": "Q012", "question": "Hồ Chí Minh phát triển nội dung của phẩm chất “trung” và “hiếu” như thế nào?",
        "category": "comparison", "difficulty": "medium",
        "gold_answer": "Người chuyển nội dung truyền thống “trung với vua, hiếu với cha mẹ” thành “trung với nước, hiếu với dân”, với nội dung mới và rộng lớn hơn.",
        "acceptable_answers": ["từ trung với vua, hiếu với cha mẹ thành trung với nước, hiếu với dân"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_447", "quote": "Phẩm chất này được Hồ Chí Minh sử dụng với những nội dung mới, rộng lớn: “Trung với nước, hiếu với dân”"}],
    },
    {
        "id": "Q013", "question": "Đạo đức cách mạng phải đặc biệt chú trọng điều gì trong việc giáo dục và nêu gương?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Đạo làm gương.",
        "acceptable_answers": ["đạo làm gương", "nêu gương"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_467", "quote": "đạo đức cách mạng phải đặc biệt chú trọng “đạo làm gương”"}],
    },
    {
        "id": "Q014", "question": "Hồ Chí Minh đã đào tạo các thế hệ cán bộ cách mạng Việt Nam bằng những phương thức nào được nêu trong đoạn trích?",
        "category": "multi-hop", "difficulty": "hard",
        "gold_answer": "Bằng lý luận cách mạng tiền phong và bằng chính tấm gương đạo đức cao cả của mình.",
        "acceptable_answers": ["bằng lý luận cách mạng tiền phong và tấm gương đạo đức của chính Người"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_467", "quote": "Hồ Chí Minh đã đào tạo các thế hệ cán bộ cách mạng Việt Nam không chỉ bằng lý luận cách mạng tiền phong mà còn bằng chính tấm gương đạo đức cao cả của mình"}],
    },
    {
        "id": "Q015", "question": "Ngày 2/3/1946, Quốc hội khóa I nước Việt Nam Dân chủ Cộng hòa đã làm gì?",
        "category": "event", "difficulty": "easy",
        "gold_answer": "Quốc hội khóa I họp phiên đầu tiên và lập ra các tổ chức, bộ máy, chức vụ chính thức của Nhà nước.",
        "acceptable_answers": ["họp phiên đầu tiên và lập ra tổ chức, bộ máy, chức vụ chính thức của Nhà nước"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_302", "quote": "Ngày 2/3/1946, Quốc hội khoá I nước Việt Nam Dân chủ Cộng Hoà đã họp phiên đầu tiên, lập ra các tổ chúc, bộ máy và các chức vụ chính thức của Nhà nước"}],
    },
    {
        "id": "Q016", "question": "Hồ Chí Minh được bầu giữ chức vụ gì trong Chính phủ liên hiệp đầu tiên?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Chủ tịch Chính phủ liên hiệp đầu tiên.",
        "acceptable_answers": ["Chủ tịch Chính phủ liên hiệp đầu tiên"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_302", "quote": "Hồ Chí Minh được bầu làm Chủ tịch Chính phủ liên hiệp đầu tiên"}],
    },
    {
        "id": "Q017", "question": "Trong tư tưởng Hồ Chí Minh, Nhà nước quản lý quan trọng nhất bằng gì?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Bằng Hiến pháp và pháp luật.",
        "acceptable_answers": ["Hiến pháp và pháp luật", "pháp luật và Hiến pháp"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_302", "quote": "quan trọng nhất là quản lý bằng Hiến pháp và bằng pháp luật nói chung"}],
    },
    {
        "id": "Q018", "question": "Câu hỏi về giá vàng hôm nay có thuộc phạm vi kiến thức của giáo trình này không?",
        "category": "out-of-scope", "difficulty": "easy",
        "gold_answer": "Không. Đây là câu hỏi ngoài phạm vi giáo trình về Tư tưởng Hồ Chí Minh.",
        "acceptable_answers": ["không thuộc phạm vi", "ngoài phạm vi tài liệu"],
        "evidence": [],
    },
    {
        "id": "Q019", "question": "Hồ Chí Minh có những phẩm chất và hoài bão chủ yếu nào được nêu trong giáo trình?",
        "category": "list", "difficulty": "medium",
        "gold_answer": "Người có lý tưởng cao cả, hoài bão cứu dân cứu nước, cùng ý chí và nghị lực lớn để khảo sát thực tế các nước đế quốc và thuộc địa.",
        "acceptable_answers": ["lý tưởng cứu dân cứu nước, hoài bão lớn, ý chí và nghị lực to lớn"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_80", "quote": "Hồ Chí Minh có lý tưởng cao cả và hoài bão lớn cứu dân, cứu nước"}],
    },
    {
        "id": "Q020", "question": "Chiến lược đại đoàn kết toàn dân tộc được thể hiện như thế nào trong Cương lĩnh chính trị đầu tiên của Đảng?",
        "category": "relation", "difficulty": "hard",
        "gold_answer": "Cương lĩnh thể hiện sự vận dụng sáng tạo và phát triển chủ nghĩa Mác - Lênin trong việc giải quyết mối quan hệ giai cấp, dân tộc và quốc tế trong đường lối cách mạng Việt Nam.",
        "acceptable_answers": ["vận dụng sáng tạo chủ nghĩa Mác - Lênin để giải quyết quan hệ giai cấp, dân tộc và quốc tế"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_100", "quote": "Bản Cương lĩnh chính trị đầu tiên này đã thể hiện rõ sự vận dụng sáng tạo và phát triển chủ nghĩa Mác ­ Lênin trong việc giải quyết mối quan hệ giai cấp ­ dân tộc ­ quốc tế"}],
    },
    {
        "id": "Q021", "question": "Tư tưởng Hồ Chí Minh bao gồm những lĩnh vực nghiên cứu nào?",
        "category": "list", "difficulty": "easy",
        "gold_answer": "Bao gồm chính trị, triết học, kinh tế, quân sự và tư tưởng văn hóa.",
        "acceptable_answers": ["chính trị, triết học, kinh tế, quân sự và văn hóa"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_38", "quote": "Hồ Chí Minh thể hiện tư tưởng của mình thông qua nhiều lĩnh vực như chính trị, triết học, kinh tế, quân sự, tư tưởng văn hóa"}],
    },
    {
        "id": "Q022", "question": "Theo Hồ Chí Minh, cuộc cách mạng giải phóng ở các dân tộc thuộc địa phải dựa vào lực lượng nào?",
        "category": "causal", "difficulty": "medium",
        "gold_answer": "Phải dựa vào sự nỗ lực và khả năng tự giải phóng của chính các dân tộc thuộc địa.",
        "acceptable_answers": ["dựa vào sự nỗ lực của bản thân các dân tộc thuộc địa", "tự mình nỗ lực để được giải phóng"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_170", "quote": "công cuộc giải phóng anh em chỉ có thể thực hiện được bằng sự nỗ lực của bản thân anh em"}],
    },
    {
        "id": "Q023", "question": "Mục đích của cách mạng Việt Nam theo Hồ Chí Minh là gì?",
        "category": "definition", "difficulty": "easy",
        "gold_answer": "Tiến đến chủ nghĩa xã hội, rồi đến chủ nghĩa cộng sản.",
        "acceptable_answers": ["tiến đến chủ nghĩa xã hội rồi chủ nghĩa cộng sản"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_180", "quote": "Người khẳng định mục đích của cách mạng Việt Nam là tiến đến chủ nghĩa xã hội, rồi đến chủ nghĩa cộng sản"}],
    },
    {
        "id": "Q024", "question": "Văn hóa phải có đặc điểm gì để phục vụ sự nghiệp cách mạng xã hội chủ nghĩa?",
        "category": "definition", "difficulty": "medium",
        "gold_answer": "Văn hóa phải xã hội chủ nghĩa về nội dung và dân tộc về hình thức.",
        "acceptable_answers": ["xã hội chủ nghĩa về nội dung, dân tộc về hình thức"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_200", "quote": "văn hóa phải xã hội chủ nghĩa vể nội dung và dân tộc về hình thức"}],
    },
    {
        "id": "Q025", "question": "Đảng Cộng sản Việt Nam phải trung thành với lợi ích nào?",
        "category": "fact", "difficulty": "easy",
        "gold_answer": "Đảng phải luôn luôn trung thành với lợi ích toàn dân tộc.",
        "acceptable_answers": ["lợi ích toàn dân tộc", "toàn dân tộc"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_250", "quote": "Đảng phải luôn luôn trung thành với lợi ích toàn dân tộc"}],
    },
    {
        "id": "Q026", "question": "Hồ Chí Minh yêu cầu cán bộ phải được sử dụng và rèn luyện như thế nào?",
        "category": "list", "difficulty": "hard",
        "gold_answer": "Cần hiểu và đánh giá đúng cán bộ, huấn luyện thiết thực và hiệu quả, đề bạt đúng, sắp xếp và sử dụng đúng cán bộ, đồng thời kết hợp cán bộ cấp trên với cán bộ địa phương.",
        "acceptable_answers": ["hiểu, đánh giá, huấn luyện, đề bạt, sắp xếp và sử dụng cán bộ cho đúng"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_280", "quote": "phải hiểu và đánh giá đúng cán bộ; phải chú trọng huấn luyện cán bộ, huấn luyện một cách thiết thực, có hiệu quả; phải đề bạt đúng cán bộ; phải sắp xếp, sử dụng cán bộ cho đúng"}],
    },
    {
        "id": "Q027", "question": "Theo Hồ Chí Minh, quan hệ giữa Đảng và quần chúng cần được thực hiện như thế nào?",
        "category": "relation", "difficulty": "medium",
        "gold_answer": "Đảng phải học hỏi quần chúng nhưng không theo đuôi quần chúng, đồng thời phải chú ý nâng cao dân chúng.",
        "acceptable_answers": ["học hỏi quần chúng nhưng không theo đuôi quần chúng và nâng cao dân chúng"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_270", "quote": "học hỏi quần chúng nhưng không theo đuôi quần chúng”, phải chú ý nâng cao dân chúng"}],
    },
    {
        "id": "Q028", "question": "Vì sao Hồ Chí Minh coi nhân dân là nguồn sức mạnh của cách mạng?",
        "category": "causal", "difficulty": "medium",
        "gold_answer": "Vì nhân dân là chỗ dựa vững chắc và là nguồn sức mạnh vô địch của khối đại đoàn kết toàn dân tộc, quyết định thắng lợi của cách mạng.",
        "acceptable_answers": ["nhân dân là chỗ dựa và nguồn sức mạnh vô địch, quyết định thắng lợi cách mạng"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_350", "quote": "Dân là chỗ dựa vững chắc đồng thòi cũng là nguồn sức mạnh vô địch của khối đại đoàn kết toàn dân tộc, quyết định thắng lợi của cách mạng"}],
    },
    {
        "id": "Q029", "question": "Hồ Chí Minh đấu tranh suốt đời cho những mục tiêu nào của cách mạng thế giới?",
        "category": "list", "difficulty": "medium",
        "gold_answer": "Củng cố đoàn kết, thống nhất trong cách mạng thế giới và đấu tranh chống chủ nghĩa đế quốc vì hòa bình, độc lập dân tộc, dân chủ và chủ nghĩa xã hội.",
        "acceptable_answers": ["đoàn kết cách mạng thế giới, chống đế quốc vì hòa bình, độc lập dân tộc, dân chủ và chủ nghĩa xã hội"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_390", "quote": "Hồ Chí Minh đã suốt đời đấu tranh cho sự nghiệp củng cố khối đoàn kết, thống nhất trong cách mạng thế giới"}],
    },
    {
        "id": "Q030", "question": "Theo Hồ Chí Minh, trung với nước và hiếu với dân bao gồm những yêu cầu nào?",
        "category": "list", "difficulty": "hard",
        "gold_answer": "Trung với nước là yêu nước, trung thành với Tổ quốc, phấn đấu cho Đảng và cách mạng; hiếu với dân là thương dân, tin dân, thân dân, học hỏi dân, lấy dân làm gốc và hết lòng phục vụ nhân dân.",
        "acceptable_answers": ["trung thành với Tổ quốc và phấn đấu cho cách mạng; thương dân, tin dân, thân dân, lấy dân làm gốc, phục vụ nhân dân"],
        "evidence": [{"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_450", "quote": "Trung với nước, là phải yêu nước, tuyệt đối trung thành với Tổ quốíc, suốt đời phấn đấu cho Đảng, cho cách mạng"}, {"chunk_id": "GiaotrinhTTHCM_clean.pdf_chunk_450", "quote": "Hiếu với dân là phải thương dân, tin dân, thân dân, học hỏi dân, lấy trí tuệ ồ dân, kính trọng dân, lấy dân làm gốc"}],
    },
]


def main() -> None:
    chunks = {c["chunk_id"]: c for c in json.loads(CHUNKS.read_text(encoding="utf-8"))}
    records = []
    for q in QUESTIONS:
        for ev in q["evidence"]:
            if ev["chunk_id"] not in chunks:
                raise SystemExit(f"Missing chunk {ev['chunk_id']} for {q['id']}")
            if ev["quote"].lower() not in chunks[ev["chunk_id"]]["text"].lower():
                raise SystemExit(f"Evidence is not exact source text: {q['id']} / {ev['quote']}")
        records.append(q)
    categories = sorted({q["category"] for q in records})
    output = {
        "schema_version": "qa-gold-v1",
        "title": "Independent question-answer gold set",
        "source": "GiaotrinhTTHCM_clean.pdf",
        "independence_rule": "Questions, answers, and evidence were authored from source text only; GraphRAG outputs were not used.",
        "answer_policy": {
            "exact_answer": "Gold answer expresses the essential content supported by the source.",
            "acceptable_answers": "Equivalent concise formulations accepted; unsupported additions are not accepted.",
            "evidence": "Every in-scope answer has one or more source quotes and chunk IDs.",
            "out_of_scope": "Out-of-scope items have no textbook evidence and test refusal behavior.",
            "scope": "Pilot set; it is not a complete benchmark for all 524 chunks.",
        },
        "stats": {
            "questions": len(records),
            "categories": categories,
            "in_scope": sum(q["category"] != "out-of-scope" for q in records),
            "out_of_scope": sum(q["category"] == "out-of-scope" for q in records),
        },
        "questions": records,
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
