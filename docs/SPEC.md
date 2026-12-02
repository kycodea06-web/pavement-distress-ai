ĐỀ CƯƠNG DỰ ÁN
Dự án hệ thống đánh giá mức độ hư hỏng mặt đường
0. Định hướng tổng thể của dự án
0.1 Bài toán cần giải thích
Hệ thống đầu vào là:
- Luồng dữ liệu ảnh được thu thập liên tục từ camera của smartphone
- Dữ liệu siêu dữ liệu & định vị (Metadata): Tọa độ không gian thời gian thực
từ GPS RTK (hoặc luồng dữ liệu GPS nhúng trong video), dấu thời gian
(timestamp) và thông số góc nghiêng camera phục vụ hiệu chuẩn
Sau đó thực hiện các nhiệm vụ :
1.Phát hiện và khoanh vùng nhanh tại Tầng Biên (Stage 1 – Edge Object
Detection): Sử dụng mô hình nhận diện nhẹ (huấn luyện trên bộ dữ liệu RDD2022)
chạy trực tiếp trên thiết bị để phát hiện hư hỏng theo thời gian thực, phân loại sơ bộ 4
nhóm bệnh lý (D00 – nứt dọc, D10 – nứt ngang, D20 – nứt lưới/mai rùa, D40 – ổ gà)
và cắt vùng ảnh chứa hư hỏng (Crop ROI kèm lề 10–15%).
2.Đồng bộ và hiệu chỉnh phối cảnh trên Đám mây (Sync & Preprocessing):
Truyền gói tin nhẹ (ảnh đã cắt + nhãn + tọa độ GPS) qua mạng 4G/5G về máy chủ;
thực hiện biến đổi phối cảnh ngược (IPM – Inverse Perspective Mapping) để duỗi
ảnh góc nhìn xiên từ xe thành góc nhìn phẳng thẳng đứng (Top-down).
3.Phân vùng điểm ảnh và đo lường định lượng (Stage 2 – Cloud Semantic
Segmentation): Đưa ảnh đã hiệu chỉnh qua mô hình phân vùng chuyên sâu (huấn
luyện trên bộ dữ liệu UAV-SEG-2025) để bóc tách mặt nạ viền hư hỏng ở cấp độ từng
điểm ảnh (pixel-level mask), sau đó quy đổi số điểm ảnh sang kích thước hình học
thực tế (chiều dài, bề rộng vết nứt và diện tích ổ gà).
4.Ánh xạ không gian (Geo-tagging & GIS Mapping): Gắn tọa độ địa lý cho từng hư
hỏng đã định lượng và tự động đối chiếu quy đổi sang lý trình tuyến đường (vị trí Cột
Km).
Đầu ra của hệ thống:
1.Hồ sơ số hóa từng hư hỏng mặt đường: Bao gồm hình ảnh minh chứng đã khoanh
vùng viền, mã phân loại hư hỏng, thông số kích thước thực tế (𝑚, 𝑚𝑚, 𝑚 ) và mức độ
2
nghiêm trọng.
2.Dữ liệu bản đồ số thời gian thực: Hiển thị trực quan vị trí và mật độ hư hỏng lên
bản đồ nền GIS theo đúng lý trình tuyến.
3.Dữ liệu đầu vào chuẩn hóa cho hệ thống RAMS: Nạp trực tiếp vào Lớp Tình
trạng (PMS – Pavement Management System) để đánh giá sức khỏe mặt đường,
tính toán khối lượng vật tư và tự động kích hoạt kế hoạch bảo trì, sửa chữa chủ động.
PIPELINE TỔNG QUÁT
[1. THIẾT BỊ THU THẬP (Smartphone App / Dashcam)]
│ (Video 60 fps + Tọa độ GPS RTK)
▼
[2. TẦNG BIÊN - EDGE AI (Stage 1: Object Detection)]
• Mô hình: YOLOv8n (Train trên RDD2022)
• Nhiệm vụ: Phát hiện nhanh hư hỏng, phân loại (D00, D10, D20, D40)
• Xử lý: Cắt vùng ảnh hư hỏng (Crop ROI + 15% padding)
│ (Gửi gói tin nhẹ: Ảnh Crop + Nhãn + Tọa độ GPS qua 4G/5G)
▼
[3. TIỀN XỬ LÝ ĐÁM MÂY (Cloud Preprocessing)]
• Hiệu chỉnh phối cảnh (IPM): Duỗi ảnh góc xiên thành góc nhìn phẳng (Top-down)
│
▼
[4. TẦNG ĐÁM MÂY - CLOUD AI (Stage 2: Semantic Segmentation)]
• Mô hình: U-Net / DeepLabV3+ (Train trên UAV-SEG-2025 đã crop)
• Nhiệm vụ: Tách mặt nạ điểm ảnh (Binary Mask: Hư hỏng vs Nền đường)
│
▼
[5. ĐỊNH LƯỢNG & LƯU TRỮ (RAMS / Lớp Tình trạng PMS)]
• Quy đổi pixel → kích thước thực (chiều dài m, bề rộng mm, diện tích m²)
• Cập nhật lên bản đồ số GIS & kích hoạt kế hoạch bảo trì
Nguyên tắc quan trọng
1. Nguyên tắc phân tải Biên – Đám mây (Edge-Cloud Offloading & Bottleneck
Filtering):
● Thiết bị biên (Smartphone/Dashcam) chỉ thực hiện tác vụ nhận diện nhanh
(Stage 1) để lọc bỏ các khung hình mặt đường bình thường.
● Chỉ cắt và truyền tải các vùng ảnh chứa hư hỏng (ROI) kèm siêu dữ liệu (GPS,
nhãn bệnh lý) qua mạng 4G/5G, giúp duy trì tốc độ quét 60 khung hình/giây
trên thiết bị di động đồng thời tiết kiệm tối đa băng thông và chi phí lưu trữ
máy chủ.
2.Nguyên tắc tách bạch giữa Định danh và Định lượng (Decoupling Classification
& Quantification):
● Stage 1 (RDD2022) chịu trách nhiệm định danh và khoanh vùng (xác định
loại hư hỏng: nứt dọc, nứt ngang, nứt lưới hay ổ gà).
● Stage 2 (UAV-SEG-2025) chịu trách nhiệm định lượng hình học (tách viền
điểm ảnh để tính chiều dài, bề rộng vết nứt và diện tích ổ gà), giúp tối ưu độ
chính xác của từng mô hình mà không gây quá tải tính toán.
3.Nguyên tắc chuẩn hóa không gian và phối cảnh (Spatial & Perspective
Normalization):
● Mọi dữ liệu hình ảnh góc xiên thu thập từ phương tiện di chuyển bắt buộc phải
qua bước hiệu chỉnh phối cảnh ngược (IPM) sang góc nhìn phẳng (Top-down)
trước khi đo đạc, đảm bảo tỷ lệ quy đổi từ điểm ảnh (pixel) sang kích thước
thực (𝑚𝑚, 𝑚, 𝑚 ) là đồng nhất.
2
● Mọi hư hỏng đều phải gắn tọa độ định vị chính xác cao (GPS RTK) và ánh xạ
trực tiếp vào hệ tọa độ nền GIS theo đúng lý trình tuyến (Cột Km).
4.Nguyên tắc bản địa hóa dữ liệu và chống nhiễu (Localized AI & Noise
Filtering):
● Ưu tiên làm sạch dữ liệu đầu vào để loại bỏ các tác nhân gây nhận diện nhầm
đặc thù tại Việt Nam như vệt bóng râm, vạch kẻ đường bong tróc, nắp hố ga
hay vũng nước đọng sau mưa.
● Kết hợp tinh chỉnh mô hình trên tập dữ liệu thực tế trong nước (Localized AI)
và lọc trùng lặp theo không gian (tránh ghi nhận một ổ gà nhiều lần qua các
khung hình liên tiếp).
5.Nguyên tắc khép kín và chuẩn hóa dữ liệu đầu ra (Closed-Loop RAMS
Integration):
● Dữ liệu sau xử lý không lưu trữ rời rạc mà phải tuân theo cấu trúc phân lớp của
RAMS (nạp trực tiếp vào Lớp Tình trạng – PMS).
● Mọi thông số hư hỏng phải được số hóa 100% và định lượng khách quan để hệ
thống tự động kích hoạt quy trình lập kế hoạch bảo trì chủ động thay vì chờ báo
cáo thủ công.
1. XÁC ĐỊNH BÀI TOÁN VÀ DỮ LIỆU
1.1. Định nghĩa mục tiêu
Xây dựng một hệ thống prototype có khả năng:
● Phát hiện và phân loại tự động hư hỏng mặt đường: Nhận diện theo thời
gian thực 4 dạng hư hỏng phổ biến (D00 – nứt dọc, D10 – nứt ngang, D20 –
nứt lưới/mai rùa, D40 – ổ gà) từ luồng dữ liệu hình ảnh camera di động/camera
hành trình thông qua mô hình AI tại tầng biên (Stage 1).
● Tách viền và định lượng kích thước hình học: Hiệu chỉnh phối cảnh (IPM)
và phân vùng hư hỏng ở cấp độ từng điểm ảnh (Stage 2) để tính toán chính xác
chiều dài (𝑚), bề rộng (𝑚𝑚) vết nứt và diện tích (𝑚 ) ổ gà.
2
● Ánh xạ không gian và đánh giá rủi ro: Gắn tọa độ địa lý (GPS), đối chiếu lý
trình tuyến đường (Cột Km), phân loại mức độ nghiêm trọng của hư hỏng và
xuất dữ liệu chuẩn hóa lên bản đồ số GIS / Lớp Tình trạng (PMS) của hệ thống
RAMS để hỗ trợ ra quyết định bảo trì.
1.1.2. Các câu hỏi hệ thống cần trả lời
● Câu hỏi A – Identity (Nhận diện & Định danh thực thể):
○ Vùng bất thường xuất hiện trên bề mặt đường là loại hư hỏng nào (thuộc
nhóm D00, D10, D20, D40 hay chỉ là nhiễu môi trường như bóng râm,
vũng nước, nắp hố ga)?
○ Vị trí thực tế của hư hỏng đó nằm tại tọa độ không gian (kinh độ, vĩ độ)
và lý trình tuyến đường (Cột Km) nào?
● Câu hỏi B – Similarity (Độ tương đồng & Theo dõi trùng lặp):
○ Hư hỏng vừa phát hiện ở khung hình hiện tại có phải là cùng một thực
thể đã được ghi nhận ở các khung hình liền trước (khi xe đang di chuyển
ở tốc độ 60 fps) hay không, nhằm loại bỏ dữ liệu trùng lặp?
○ Khi đối chiếu với dữ liệu lịch sử tại cùng một tọa độ trên hệ thống
RAMS, vết nứt/ổ gà này có sự tương đồng hay đã lan rộng về kích thước
so với kỳ tuần đường trước?
● Câu hỏi C – Composition (Cấu thành & Định lượng hình học):
○ Hư hỏng được cấu thành từ bao nhiêu điểm ảnh (pixel mask) sau khi
tách nền?
○ Sau khi quy đổi qua ma trận phối cảnh phẳng (Top-down), các thông số
định lượng cụ thể của hư hỏng là bao nhiêu (chiều dài, bề rộng trung
bình vết nứt; diện tích ổ gà; tỷ lệ phần trăm hư hỏng trên diện tích đoạn
tuyến)?
● Câu hỏi D – Rights (Thẩm quyền quản lý, Quyền riêng tư & Phân quyền
dữ liệu):
○ Đoạn tuyến phát sinh hư hỏng thuộc phạm vi quản lý và trách nhiệm bảo
trì của đơn vị/hạt giao thông nào (dựa trên lớp dữ liệu nền GIS và hồ sơ
tài sản BIM)?
○ Dữ liệu hình ảnh thu thập ngoài hiện trường có đảm bảo tuân thủ quyền
riêng tư (che mờ biển số xe, khuôn mặt người tham gia giao thông nếu
lọt vào khung hình) và phân quyền truy cập/phê duyệt lệnh sửa chữa
trên hệ thống RAMS hay không?
● Câu hỏi E – Risk (Đánh giá mức độ rủi ro & Mức độ nghiêm trọng):
○ Dựa trên chủng loại hư hỏng (ổ gà sâu hay nứt chân chim) và kích thước
thực tế vừa đo được, hư hỏng này gây ra mức độ rủi ro mất an toàn giao
thông và nguy cơ phá hủy kết cấu nền móng mặt đường ở mức nào?
○ Hệ thống cần đưa ra khuyến nghị hành động gì: chỉ lưu hồ sơ theo dõi
định kỳ, lập kế hoạch vá sửa hay kích hoạt bảo trì khẩn cấp?
1.2. Các mức kết quả cuối cùng
Hệ thống phân loại trạng thái từng điểm hư hỏng (hoặc từng đoạn tuyến) thành 4 mức
đánh giá đầu ra để nạp vào Lớp Tình trạng (PMS):
● LOW – Mức rủi ro thấp (Mặt đường tốt / Hư hỏng nhẹ):
○ Đặc điểm: Chỉ xuất hiện các vết nứt đơn lẻ mảnh (D00, D10) có bề rộng
và chiều dài nhỏ, chưa hình thành nứt lưới (D20) hay ổ gà (D40), không
ảnh hưởng đến êm thuận và an toàn chạy xe.
○ Quyết định hệ thống: Ghi nhận tọa độ lên bản đồ GIS để lưu trữ lịch sử
xuống cấp và tiếp tục theo dõi định kỳ.
● CONDITIONAL – Có thể sử dụng/khai thác nhưng kèm điều kiện (Cảnh
báo trung bình):
○ Đặc điểm: Xuất hiện vết nứt mật độ trung bình, nứt mai rùa cục bộ hoặc
ổ gà kích thước nhỏ. Tuyến đường vẫn duy trì khai thác được nhưng kết
cấu mặt đường đã suy yếu, có nguy cơ phá hủy nhanh nếu gặp mưa lớn
ngập úng hoặc xe quá tải.
○ Quyết định hệ thống: Đưa vào danh sách ưu tiên lập kế hoạch duy tu, vá
sửa định kỳ; đề xuất đặt biển cảnh báo giảm tốc độ nếu nằm ở đoạn
đường cong hoặc tầm nhìn hạn chế.
● HIGH – Có rủi ro đáng kể (Hư hỏng nghiêm trọng / Nguy hiểm):
○ Đặc điểm: Xuất hiện ổ gà kích thước lớn, nứt lưới diện rộng hoặc bong
bật mặt đường nặng gây nguy cơ tai nạn trực tiếp cho phương tiện và đe
dọa kết cấu móng đường.
○ Quyết định hệ thống: Gửi cảnh báo đỏ thời gian thực về trung tâm điều
hành RAMS, tự động kích hoạt quy trình sửa chữa khẩn cấp.
● UNKNOWN – Không đủ thông tin (Dữ liệu nhiễu / Ngoài vùng tin cậy):
○ Đặc điểm: Khung hình bị mờ nhòe do rung lắc mạnh, ngược sáng, mặt
đường ngập nước che khuất bề mặt, bị che bởi bóng râm/vật cản hoặc
mất tín hiệu định vị GPS khiến điểm tin cậy (confidence score) của mô
hình AI nằm dưới ngưỡng an toàn.
○ Quyết định hệ thống: Gắn cờ dữ liệu cần kiểm tra lại (Flag for Review),
không tự động tính vào chỉ số sức khỏe mặt đường (PMS) và yêu cầu
nhân viên tuần đường xác minh thủ công.
1.3. Phạm vi của MVP
● MVP bắt buộc phải làm được:
○ Xây dựng và vận hành thông suốt Cascade Pipeline 2 giai đoạn: Stage
1 (YOLOv8n huấn luyện trên tập RDD2022) phát hiện, phân loại 4 nhãn
hư hỏng (D00, D10, D20, D40) và cắt vùng ảnh ROI; Stage 2 (U-Net
hoặc DeepLabV3+ huấn luyện trên tập UAV-SEG-2025) bóc tách mặt nạ
điểm ảnh (Binary Mask).
○ Cài đặt được thuật toán tiền xử lý hiệu chỉnh phối cảnh (IPM) để
chuyển đổi vùng ảnh cắt sang góc nhìn phẳng (Top-down) và quy đổi
kích thước từ pixel sang đơn vị đo thực tế (𝑚, 𝑚𝑚, 𝑚 ).
2
○ Tích hợp bộ quy tắc phân loại tự động kết quả đo lường thành 4 mức rủi
ro đầu ra (LOW, CONDITIONAL, HIGH, UNKNOWN).
○ Xây dựng giao diện trực quan (Dashboard/Web App mẫu) hiển thị được
danh sách hồ sơ hư hỏng kèm ảnh minh chứng đã vẽ viền mask, thông
số kích thước và chấm điểm vị trí lên bản đồ số GIS (sử dụng dữ liệu
GPS đồng bộ từ video/thiết bị quay).
● MVP chưa bắt buộc:
○ Chưa bắt buộc tích hợp phần cứng định vị chuyên dụng đắt tiền như bộ
thu GPS RTK độ chính xác mức centimet ngoài thực địa (sử dụng GPS
tiêu chuẩn của smartphone/dashcam hoặc file tọa độ GPS đồng bộ mẫu).
○ Chưa bắt buộc kết nối đa cảm biến vật lý phần cứng (Sensor Fusion
như Radar xuyên đất GPR, thiết bị đo độ gồ ghề IRI, trạm cân động
WIM hay cảm biến siêu âm).
○ Chưa bắt buộc tự thu thập và gán nhãn một bộ dữ liệu quy mô lớn hoàn
toàn mới tại Việt Nam (chỉ dừng ở mức sử dụng các tập dữ liệu chuẩn
quốc tế kết hợp tinh chỉnh nhẹ trên một tập mẫu nhỏ trong nước để kiểm
thử khả năng chống nhiễu).
○ Chưa bắt buộc đóng gói thành ứng dụng di động native (Android/iOS)
hoàn chỉnh chạy ở tốc độ 60 fps ngoài hiện trường; cho phép chạy
prototype kiểm thử trên luồng video quay sẵn từ smartphone/dashcam.
1.4. Thiết kế dữ liệu
1.4.1. Các thực thể phải phân biệt
Để giải quyết bài toán chống đếm trùng trên luồng video tốc độ cao (60 fps) và tách bạch giữa định
danh (Stage 1) với định lượng (Stage 2), hệ thống bắt buộc phân biệt rõ 3 thực thể cốt lõi và 1 bộ phân
loại bệnh lý:
● Inspection_Session (Phiên tuần đường): Đại diện cho một chuyến thu thập dữ liệu của
phương tiện, lưu thông tin thiết bị, tốc độ khung hình (fps), ma trận hiệu chuẩn phối cảnh
ngược (IPM) và hệ số quy đổi kích thước thực dùng chung cho toàn phiên.
● Frame_Detection (Phát hiện trên khung hình – Stage 1): Một vùng ảnh cắt (ROI) chứa hư
hỏng được mô hình Edge AI (YOLOv8n) phát hiện ở một khung hình cụ thể. Khi xe di
chuyển, một ổ gà hoặc vết nứt ngoài thực tế sẽ tạo ra nhiều Frame_Detection liên tiếp.
● Road_Distress (Thực thể hư hỏng vật lý ngoài hiện trường): Một vị trí hư hỏng duy nhất tại
tọa độ địa lý (GPS) và lý trình tuyến đường (Cột Km) xác định, được hợp nhất từ các
Frame_Detection trùng không gian và gắn kết quả đo hình học từ Stage 2. Do đó: distress_id
khác detection_id (quan hệ 1-N).
● Bộ nhãn phân loại bệnh lý mặt đường (Damage_Type Enum):
○ D00: Nứt dọc (Longitudinal Crack)
○ D10: Nứt ngang (Transverse Crack)
○ D20: Nứt lưới / mai rùa (Alligator Crack)
○ D40: Ổ gà (Pothole)
1.5. Cấu trúc database bắt buộc
1. Bảng road_segments (Danh mục đoạn tuyến & Quản lý GIS/RAMS)
Hệ thống sử dụng PostgreSQL kết hợp tiện ích không gian PostGIS để lưu trữ siêu dữ
liệu, thực hiện lọc trùng theo bán kính tọa độ và ánh xạ lý trình GIS. Các tệp ảnh gốc,
ảnh cắt ROI, ảnh sau IPM và ảnh mặt nạ nhị phân (Mask) được lưu trên Object
Storage (MinIO/S3) và chỉ lưu đường dẫn (path) trong cơ sở dữ liệu.
Field Kiểu dữ liệu Ý nghĩa
segment_id UUID (PK) Mã định danh đoạn tuyến
route_code VARCHAR
Mã tuyến đường (VD:
QL32, ĐT419)
km_start FLOAT Lý trình đầu đoạn (Km)
km_end FLOAT Lý trình cuối đoạn (Km)
managing_unit TEXT
Đơn vị / Hạt quản lý giao
thông phụ trách bảo trì
road_surface_type ENUM
Loại kết cấu mặt đường
(ASPHALT /
CONCRETE)
geom
GEOMETRY(LineString,
4326)
Dữ liệu hình học tuyến
đường trên bản đồ số GIS
2. Bảng inspection_sessions (Phiên thu thập dữ liệu hiện trường)
Lưu thông số thiết bị và ma trận hiệu chuẩn phục vụ thuật toán biến đổi phối cảnh
ngược (IPM).
Field Kiểu dữ liệu Ý nghĩa
session_id UUID (PK) Mã phiên thu thập / chuyến tuần đường
device_info TEXT
Thông tin thiết bị thu thập
(Smartphone / Dashcam)
fps INTEGER Tốc độ khung hình thu thập (VD: 60)
ipm_matrix JSONB
Ma trận hiệu chuẩn phối cảnh ngược
(Camera intrinsics/extrinsics)
pixel_to_mm_scale FLOAT
Hệ số quy đổi chuẩn từ pixel sang mm
sau khi duỗi Top-down
started_at
TIMESTAM
P
Thời điểm bắt đầu ghi hình
ended_at
TIMESTAM
P
Thời điểm kết thúc ghi hình
3. Bảng road_distresses (Thực thể hư hỏng vật lý duy nhất — Bảng trung tâm)
Mỗi dòng là 1 hư hỏng thực tế đã được lọc trùng, kết nối trực tiếp với Lớp Tình
trạng (PMS) của RAMS.
Field Kiểu dữ liệu Ý nghĩa
distress_id UUID (PK)
Mã định danh duy nhất của hư
hỏng ngoài thực địa
segment_id UUID (FK)
Liên kết đoạn tuyến quản lý
(road_segments)
damage_type ENUM
Nhóm bệnh lý: D00 (nứt dọc),
D10 (nứt ngang), D20 (nứt lưới),
D40 (ổ gà)
latitude DOUBLE
Vĩ độ chuẩn hóa (GPS / GPS
RTK)
longitude DOUBLE
Kinh độ chuẩn hóa (GPS / GPS
RTK)
geom
GEOMETRY(Point,
4326)
Điểm tọa độ không gian phục vụ
truy vấn bán kính & hiển thị GIS
chainage_km FLOAT
Lý trình quy đổi chính xác (vị trí
Cột Km)
status ENUM
Trạng thái vòng đời: NEW /
MONITORING / SCHEDULED /
REPAIRED
first_detected_at TIMESTAMP Thời điểm phát hiện lần đầu
last_updated_at TIMESTAMP Thời điểm cập nhật/đo lại gần nhất
4. Bảng frame_detections (Dữ liệu phát hiện tại Tầng Biên – Stage 1)
Lưu các gói tin nhẹ (ảnh ROI + nhãn + GPS) từ thiết bị biên gửi về trước khi gộp
trùng.
Field Kiểu dữ liệu Ý nghĩa
detection_id UUID (PK) Mã lần phát hiện trên từng khung hình
session_id UUID (FK)
Liên kết phiên thu thập
(inspection_sessions)
distress_id
UUID (FK,
Nullable)
Liên kết thực thể hư hỏng sau khi chạy
thuật toán lọc trùng không gian
frame_index INTEGER
Số thứ tự khung hình trong luồng
video
captured_at TIMESTAMP
Dấu thời gian chính xác của khung
hình
bbox_xywh JSONB
Tọa độ khung bao trên ảnh gốc [x, y,
w, h]
stage1_label ENUM
Nhãn phân loại sơ bộ (D00, D10, D20,
D40)
stage1_confidence FLOAT Điểm tin cậy của mô hình YOLOv8n
camera_tilt_angle FLOAT
Góc nghiêng cảm biến thiết bị tại thời
điểm chụp
roi_image_path TEXT
Đường dẫn lưu trữ ảnh vùng hư hỏng
đã cắt (kèm lề 10–15%)
privacy_verified BOOLEAN
Xác nhận đã kiểm tra/che mờ biển số
xe, khuôn mặt người dân
5. Bảng segmentation_measurements (Hiệu chỉnh IPM, Phân vùng Stage 2 &
Định lượng)
Lưu kết quả bóc tách điểm ảnh và kích thước hình học thực tế (Câu hỏi C).
Field Kiểu dữ liệu Ý nghĩa
measurement_id UUID (PK) Mã lần đo đạc định lượng
distress_id UUID (FK)
Liên kết thực thể hư hỏng
(road_distresses)
detection_id UUID (FK)
Liên kết khung hình ROI đại diện rõ nét
nhất được chọn để đo
ipm_image_path TEXT
Đường dẫn ảnh sau khi biến đổi phối
cảnh phẳng (Top-down)
mask_image_path TEXT
Đường dẫn mặt nạ nhị phân (Binary
Mask) từ Stage 2
mask_pixel_count INTEGER Tổng số điểm ảnh thuộc vùng hư hỏng
length_m FLOAT Chiều dài thực tế vết nứt (m)
width_mm FLOAT
Bề rộng trung bình/lớn nhất vết nứt
(mm)
area_m2 FLOAT
Diện tích thực tế vùng nứt lưới hoặc ổ gà
(m²)
stage2_confidence FLOAT
Điểm tin cậy trung bình của mặt nạ phân
vùng (U-Net / DeepLabV3+)
model_version VARCHAR
Phiên bản mô hình & cấu hình tiền xử lý
(VD: unet-uavseg-v1.0)
measured_at
TIMESTAM
P
Thời điểm thực hiện đo đạc
6. Bảng risk_assessments (Đánh giá Rủi ro, Rule Engine & Hồ sơ PMS)
Lưu kết luận cuối cùng, bằng chứng kích hoạt luật và khuyến nghị bảo trì (Câu hỏi E).
Field Kiểu dữ liệu Ý nghĩa
assessment_id UUID (PK) Mã hồ sơ đánh giá rủi ro
distress_id UUID (FK)
Liên kết thực thể hư hỏng
(road_distresses)
measurement_id UUID (FK)
Liên kết bộ số liệu kích thước dùng để
đánh giá
risk_level ENUM
Mức độ rủi ro: LOW /
CONDITIONAL / HIGH /
UNKNOWN
triggered_rule TEXT
Quy tắc & bằng chứng cụ thể (VD:
D40 AND area_m2 >= 0.25)
recommended_action ENUM
Khuyến nghị: MONITOR /
SCHEDULE_REPAIR /
EMERGENCY_REPAIR /
MANUAL_REVIEW
is_flagged_noise BOOLEAN
Gắn cờ nghi ngờ nhiễu (bóng râm,
vũng nước, mờ nhòe, mất GPS)
verified_by VARCHAR
SYSTEM_RULE_ENGINE hoặc mã
cán bộ tuần đường xác minh thủ công
assessed_at
TIMESTAM
P
Thời điểm xuất kết quả đánh giá
7. Bảng test_queries (Dữ liệu kiểm thử & Đánh giá thực nghiệm)
Phục vụ chạy các thí nghiệm đo độ chính xác phân loại, sai số đo kích thước và khả
năng chống nhiễu tại Việt Nam.
Field
Kiểu dữ
liệu
Ý nghĩa
query_id
UUID
(PK)
Mã mẫu kiểm thử
source_dataset ENUM
Nguồn tập dữ liệu (RDD2022 /
UAV_SEG_2025 / VN_FIELD_SAMPLE)
noise_condition ENUM
Điều kiện môi trường (CLEAN /
SHADOW / WET_ROAD / MANHOLE /
MOTION_BLUR)
image_path TEXT Đường dẫn ảnh đầu vào kiểm thử
gt_damage_type ENUM Nhãn bệnh lý chuẩn (Ground Truth)
gt_mask_path TEXT
Mặt nạ điểm ảnh chuẩn (Ground Truth
Mask)
gt_dimension_json JSONB
Kích thước thực tế đo thủ công chuẩn
(length_m, width_mm, area_m2)
1.6. Nguồn dữ liệu
Nguồn dữ liệu
Hệ thống sử dụng chiến lược kết hợp 2 bộ dữ liệu chuẩn quốc tế cho từng tầng AI
chuyên biệt và 1 tập mẫu thực địa tại Việt Nam để tinh chỉnh bản địa hóa, kiểm thử
chống nhiễu:
Dataset A – RDD-2022 (Road Damage Dataset 2022)
Vai trò trong hệ thống:
● Quy mô dữ liệu gốc: 47.420 ảnh thu thập từ 6 quốc gia (Nhật Bản, Ấn Độ,
Cộng hòa Séc, Na Uy, Hoa Kỳ, Trung Quốc) với hơn 55.000 đối tượng gán
nhãn Bounding Box (PASCAL VOC XML) cho 4 nhóm bệnh lý D00, D10,
D20, D40.
● Vai trò: Dataset chính để huấn luyện và đánh giá Stage 1 – Edge Object
Detection (YOLOv8n), giúp mô hình phát hiện nhanh và cắt vùng ROI dưới
góc nhìn xiên từ phương tiện đang di chuyển.
Metadata bắt buộc phải giữ lại:
● Metadata bắt buộc phải giữ: image_id, country_subset, image_width,
image_height, damage_class (lọc chuẩn 4 lớp D00/D10/D20/D40, loại bỏ nhãn
phụ D43/D44), bbox_coordinates (x_center, y_center, width, height),
acquisition_view (VEHICLE_OBLIQUE / DRONE_NADIR).
● Đề xuất lựa chọn cho MVP: Chọn 10.000 – 12.000 ảnh theo chiến lược lọc
miền dữ liệu thay vì lấy ngẫu nhiên:
○ Ưu tiên 85–90% ảnh từ các tập châu Á có mặt đường và điều kiện giao
thông gần Việt Nam nhất (India, China_MotorBike, Japan); loại bỏ hoàn
toàn tập Norway (ảnh tuyết phủ, dung lượng lớn gây nghẽn I/O) và hạn
chế ảnh Street View góc méo lớn của Hoa Kỳ.
○ Cân bằng nhãn: Gom tối đa ảnh chứa D40 (ổ gà) và D10 (nứt ngang)
(~3.500–4.000 ảnh), bổ sung ~6.000–7.000 ảnh chứa D00/D20 và giữ
khoảng 1.000 ảnh mặt đường bình thường (background / negative
samples) để giảm báo động giả.
Dataset B – UAV-SEG-2025 (Segmented Pavement Distress Dataset)
● Quy mô dữ liệu gốc: Khoảng 2.426 cặp ảnh – mặt nạ chụp bề mặt đường từ
góc nhìn thẳng đứng trên cao (Top-down / Nadir view) ở độ phân giải mức
điểm ảnh (pixel-level masks).
● Vai trò: Dataset chính để huấn luyện và đánh giá Stage 2 – Cloud Semantic
Segmentation (U-Net / DeepLabV3+). Do góc nhìn Top-down tương đồng trực
tiếp với ảnh ROI sau hiệu chỉnh phối cảnh IPM, mô hình bóc tách chính xác
biên dạng từng pixel hư hỏng để quy đổi kích thước thực tế.
● Metadata bắt buộc phải giữ: image_id, mask_path (khớp 1-1 với ảnh gốc),
damage_type, resolution (width × height), mask_pixel_ratio (tỷ lệ điểm ảnh hư
hỏng trên tổng khung hình), pixel_to_mm_ref (hệ số tham chiếu không gian
nếu có).
● Đề xuất lựa chọn cho MVP: Sử dụng 1.500 – 2.426 cặp ảnh – mask (ưu tiên
dùng toàn bộ tập sạch sau lọc nhiễu do ảnh đầu vào Stage 2 là các vùng ROI
nhỏ, huấn luyện nhanh trên GPU Colab/Kaggle).
Dataset C – VN-Road-Field & Hard-Negative Samples (Tập mẫu thực địa
& Chống nhiễu tại Việt Nam)
● Quy mô dữ liệu: Tự thu thập 300 – 500 khung hình từ smartphone/dashcam
trên các tuyến đường thực tế tại Việt Nam.
● Vai trò:
○ Nhóm C1 (200–300 ảnh có hư hỏng thực tế): Dùng cho Pha 2 tinh
chỉnh bản địa hóa (Domain Fine-tuning) với learning rate nhỏ sau khi
Stage 1 đã hội tụ trên RDD-2022, giúp mô hình không bị "loãng" đặc
trưng mặt đường Việt Nam.
○ Nhóm C2 (100–200 ảnh nhiễu âm tính – Hard Negatives): Chứa bóng
râm cây cối, vạch kẻ đường bong tróc, nắp hố ga, vũng nước đọng sau
mưa để kiểm thử tỷ lệ báo động giả (False Positive Rate).
● Metadata bắt buộc phải giữ: frame_id, route_name, gps_lat, gps_lon,
camera_tilt_angle, noise_category (SHADOW / WET_ROAD / MANHOLE /
ROAD_MARKING / CLEAN), gt_label.
1.7. Quy mô dataset MVP đề xuất
RDD-2022
(Đã lọc
miền châu
Á)
Stage 1
(YOLOv8n)
Quy
mô gốc
Quy
mô
MVP
đề xuất
Mục đích chính
RDD-2022
Stage 1 (Object
Detection)
47.420
ảnh
10.000
–
12.000
ảnh
Huấn luyện & đánh
giá nhận diện nhanh
4 nhóm D00, D10,
D20, D40 (kèm
~1.000 ảnh nền)
UAVSEG-2025
Stage 2
(Semantic
Segmentation)
~2.426
ảnh
1.500 –
2.426
cặp
ảnhmask
Huấn luyện & đánh
giá tách viền pixel
mask sau hiệu chỉnh
IPM
VN-RoadField (Có
hư hỏng)
Stage 1 (Pha 2
Fine-tuning)
Tự thu
thập
200 –
300
ảnh
Tinh chỉnh bản địa
hóa theo màu nhựa
đường, ánh sáng
thực tế tại Việt Nam
VN-HardNegatives
(Nhiễu)
Kiểm thử chống
nhiễu
Tự thu
thập
100 –
200
ảnh
Đánh giá tỷ lệ báo
động giả (FPR)
trước bóng râm, hố
ga, vũng nước, vạch
kẻ
Tổng quy
mô MVP
Toàn hệ thống —
11.800
–
14.926
mẫu
Đảm bảo độ phủ
Recall cao cho
Stage 1 và độ chính
xác đo đạc cho
Stage 2
1.8. Tiền xử lý dữ liệu
Module M1 – Video/Image Ingestion & Metadata Sync
- Đầu vào: Luồng video MP4/MOV (30–60 fps) hoặc chuỗi ảnh JPEG/PNG kèm
tệp log GPS (GPX/CSV/JSON) và thông số góc nghiêng camera.
- Thực hiện: Trích xuất khung hình theo bước nhảy động (frame sampling theo tốc
độ di chuyển hoặc trích xuất định kỳ), đồng bộ dấu thời gian giữa khung hình
với tọa độ GPS nội suy; lưu giữ nguyên vẹn tệp gốc.
- Kiểm tra chất lượng khung hình (Quality Gate): Tính phương sai toán tử
Laplacian (Laplacian Variance) để phát hiện ảnh mờ nhòe do rung lắc (motion
blur) và độ lệch histogram độ sáng để phát hiện lóa/ngược sáng; các khung
hình dưới ngưỡng chất lượng sẽ bị loại bỏ sớm hoặc gắn cờ UNKNOWN.
Module M2 – Chuẩn hóa cho Stage 1 (Edge Detection)
- Chuyển đổi nhãn PASCAL VOC XML của RDD-2022 sang định dạng YOLO
TXT chuẩn hóa [class_id, x_c, y_c, w, h] trong khoảng [0, 1].
- Resize theo cơ chế Letterbox về kích thước chuẩn 640 × 640 pixel, giữ nguyên tỷ
lệ khung hình để tránh làm biến dạng hình thái vết nứt dọc/ngang.
- Chuẩn hóa dải giá trị pixel về [0, 1].
Module M3 – Cắt vùng quan tâm (ROI Cropping) & Hiệu chỉnh phối cảnh
ngược (IPM)
- Từ khung bao dự đoán của Stage 1, thực hiện mở rộng biên thêm 10–15%
(padding) để không làm đứt đoạn đầu vết nứt hoặc viền ổ gà.
- Áp dụng ma trận biến đổi đồng nhất (Homography Matrix / IPM) hiệu chuẩn
theo góc đặt camera (camera_tilt_angle) và độ cao lắp đặt để chiếu ảnh góc
xiên sang góc nhìn phẳng thẳng đứng (Top-down).
- Chuẩn hóa ảnh ROI sau IPM và mặt nạ UAV-SEG-2025 về kích thước 256 × 256
hoặc 512 × 512 pixel; chuẩn hóa kênh màu theo trung bình/độ lệch chuẩn
ImageNet cho backbone của Stage 2.
Module M4 – Che mờ quyền riêng tư (Privacy Filtering)
- Trước khi lưu trữ dài hạn ảnh hiện trường lên hệ thống RAMS, chạy bộ lọc phát
hiện và làm mờ (Gaussian Blur) tự động đối với biển số phương tiện và khuôn
mặt người tham gia giao thông nếu lọt vào khung hình.
1.9. Chia Train/Validation/Test
Áp dụng tỷ lệ chuẩn 70% Train – 15% Validation – 15% Test với nguyên tắc chống rò
rỉ dữ liệu (Anti-Data Leakage):
Tuyệt đối không chia ngẫu nhiên theo từng khung hình (frame-level random split)
đối với dữ liệu video hoặc chuỗi ảnh chụp liên tiếp.
Sai: Khung hình t (ổ gà A) đưa vào Train, khung hình t+2 (vẫn là ổ gà A)
đưa vào Test.
Đúng: Chia theo phiên quay / đoạn tuyến (group split theo session_id hoặc
route_segment) đối với dữ liệu thực địa Việt Nam, và chia phân tầng
(stratified split theo damage_class kết hợp country_subset) đối với
RDD-2022 và UAV-SEG-2025.
Bảo lưu tập kiểm thử độc lập (Frozen Test Set): Bộ VN-Hard-Negatives và tập
kiểm thử có đo kích thước thực tế ngoài hiện trường chỉ dùng duy nhất cho
bước đánh giá cuối, tuyệt đối không tham gia quá trình huấn luyện hay tinh
chỉnh siêu tham số.
1.10. Data augmentation dành cho tập huấn luyện và tập kiểm thử độ bền
(Robustness)
1. Augmentation trong quá trình huấn luyện (Training Augmentation):
- Stage 1 (YOLOv8n): Sử dụng Mosaic (tắt ở 10 epochs cuối), thay đổi độ sáng/độ
tương phản/bão hòa (HSV jitter), lật ngang ngẫu nhiên (Horizontal Flip), xoay
nhẹ (±5° mô phỏng độ nghiêng xe). Hạn chế lật dọc (Vertical Flip) ở Stage 1 vì
làm đảo ngược phối cảnh đường và bầu trời.
- Stage 2 (UAV-SEG-2025 – góc nhìn Top-down): Cho phép xoay tự do (90°, 180°,
270°), lật ngang/lật dọc đồng thời cả ảnh và mask, biến dạng đàn hồi nhẹ
(Elastic Transform) và thay đổi ánh sáng cục bộ (Random Shadow/Brightness)
để mô phỏng bóng cây đổ lên mặt đường.
2. Bộ kiểm thử độ bền cố định (Robustness Test Set):
Tạo phiên bản biến đổi có kiểm soát từ tập Test sạch để đo độ suy giảm hiệu năng theo
từng điều kiện thực tế tại Việt Nam:
- Bóng râm cục bộ (Synthetic Shadow): Phủ vùng tối che 20–40% vết nứt.
- Mờ chuyển động (Motion Blur): Kernel size 5, 9, 15 (mô phỏng xe rung lắc ở
40–60 km/h).
- Điều kiện thiếu sáng / Ngược sáng (Brightness & Gamma Shift): Giảm sáng
-40% (trời âm u/chiều tối) và tăng sáng +40% (nắng gắt/lóa mặt đường).
- Nhiễu nén video (JPEG/H.264 Compression): Quality 50%, 30% (mô phỏng
truyền gói tin qua mạng 4G yếu).
JSON
- Mặt đường ướt / Tương phản thấp (Contrast Drop): Giảm độ tương phản 30–
50%.
2. PHÁT TRIỂN VÀ TỐI ƯU CORE AI
Hệ thống không dùng một mô hình khổng lồ duy nhất mà tổ chức thành kiến trúc
Cascade gồm 2 module AI cốt lõi (1 Module Phụ định danh tầng biên + 1 Module
Chính phân vùng định lượng tầng đám mây) kết hợp 1 Module Nâng cao lọc trùng và
bảo vệ quyền riêng tư.
2.1. Module AI-1 (Module Phụ – Tầng Biên): Edge Object Detection
- Mục tiêu: Đóng vai trò "bộ lọc cổng" (bottleneck filter) chạy nhanh tại tầng biên
nhằm phát hiện sự xuất hiện của hư hỏng mặt đường theo thời gian thực, phân
loại sơ bộ 4 nhóm bệnh lý (D00, D10, D20, D40) và cắt vùng ảnh ROI kèm lề
10–15% để gửi về đám mây.
- Baseline bắt buộc: YOLOv8n (chỉ sử dụng duy nhất kiến trúc YOLOv8n với
~3,2 triệu tham số, tối ưu độ trễ biên và dễ xuất sang ONNX/TFLite).
- Chiến lược huấn luyện 2 pha:
Pha 1 (Pre-training): Huấn luyện YOLOv8n trên 10.000–12.000 ảnh
RDD-2022 đã lọc (60–80 epochs, imgsz=640) để học chắc hình thái
tổng quát của vết nứt và ổ gà.
Pha 2 (Domain Fine-tuning): Tinh chỉnh từ trọng số best.pt của Pha 1 trong
15–20 epochs với learning rate nhỏ hơn trên tập VN-Road-Field kết hợp
Hard-Negatives để thích nghi bối cảnh Việt Nam.
- Pipeline:
Input Frame (60 fps) → Quality Gate (Lọc mờ/lóa) → Letterbox 640×640
→ YOLOv8n Inference → NMS → Crop ROI (+15% padding) → Gói
tin nhẹ (ROI + Nhãn + Conf + GPS + Tilt Angle).
- Output (JSON):
{
 "frame_index": 1420,
 "label": "D40",
 "bbox": [312, 410, 148, 96],
 "stage1_confidence": 0.89,
 "roi_path": "s3://rois/session_01/frame_1420_01.jpg",
 "gps": {"lat": 21.028511, "lon": 105.804817}
}
- Threshold (Ngưỡng quyết định): Không cố định cảm tính; tối ưu ngưỡng tin cậy
τ_det (dự kiến trong dải 0.35 – 0.45) và ngưỡng NMS IoU (0.45 – 0.50) trên
tập Validation sao cho tối ưu Recall (ưu tiên không bỏ sót hư hỏng nguy hiểm
như D40) trong khi kiểm soát False Positive Rate ở mức chấp nhận được.
2.2. Module AI-2 (Module Chính – Tầng Đám Mây): Cloud Semantic
Segmentation & Geometric Quantification
- Kích hoạt khi nào: Chỉ kích hoạt khi gói tin ROI từ Stage 1 có stage1_confidence
>= τ_det, vượt qua bước lọc trùng không gian và hoàn tất biến đổi phối cảnh
phẳng IPM.
- Mô hình chính & Baseline so sánh:
Baseline bắt buộc: U-Net (với backbone nhẹ pretrained như ResNet34 hoặc
MobileNetV3) huấn luyện trên UAV-SEG-2025.
Mô hình đối chứng nâng cao: DeepLabV3+ (tận dụng khối ASPP – Atrous
Spatial Pyramid Pooling để bắt tốt cả vết nứt mảnh kéo dài lẫn vùng ổ
gà diện rộng).
- Pipeline:
ROI Image → IPM Top-down Rectification → Resize 256×256 / 512×512
→ U-Net / DeepLabV3+ Inference → Probability Map → Binary Mask
(threshold τ_seg) → Morphological Post-processing (lọc nhiễu hạt nhỏ)
→ Geometric Quantification (Skeletonization + Distance Transform) →
Kích thước thực (length_m, width_mm, area_m2).
- Các chiến lược cấu hình & Hàm mất mát cần thử nghiệm (thay thế cho pooling):
So sánh hàm mất mát xử lý mất cân bằng pixel (do vết nứt chỉ chiếm 1–5%
diện tích ảnh): BCE Loss vs. Dice Loss vs. Combo Loss (BCE + Dice /
Focal + Tversky Loss).
So sánh thuật toán trích xuất kích thước từ Binary Mask:
None
Chiều dài vết nứt (length_m): Khung xương hóa hình thái (ZhangSuen Skeletonization) nhân với hệ số quy đổi
pixel_to_mm_scale.
Bề rộng vết nứt (width_mm): Biến đổi khoảng cách Euclid
(Euclidean Distance Transform) tại các điểm trục xương (2 × bán
kính cực đại/trung bình).
Diện tích ổ gà / nứt lưới (area_m2): Tổng số pixel thuộc mặt nạ
(hoặc bao lồi đối với D20) nhân với diện tích thực của 1 pixel
vuông sau IPM.
2.3. Module AI-3 (Module Nâng cao): Spatial Deduplication & Privacy Filtering
Chỉ triển khai mở rộng sau khi Stage 1 và Stage 2 đã chạy thông suốt end-to-end.
- Baseline bắt buộc:
Lọc trùng lặp đa khung hình và không gian (Spatial Deduplication): Kết
hợp thuật toán theo dõi đối tượng nhẹ (ByteTrack trên tọa độ khung bao
giữa các khung hình liên tiếp) với truy vấn gom cụm không gian
PostGIS (ST_DWithin trong bán kính R = 2.0 – 3.0 mét cùng loại bệnh
lý). Hệ thống chọn duy nhất khung hình ROI có độ nét (Laplacian score)
cao nhất và góc nhìn gần tâm nhất để đẩy vào Stage 2 đo kích thước.
Che mờ quyền riêng tư (Privacy Blurring): Tích hợp bộ phát hiện nhẹ cho
biển số xe và khuôn mặt để làm mờ vùng nhạy cảm trước khi lưu trữ hồ
sơ ảnh lên RAMS.
2.4. Quy tắc cascade (Luồng suy luận kết hợp)
Luồng xử lý tuần tự từ khung hình đầu vào tới kết luận cuối cùng:
INPUT FRAME + GPS + TILT ANGLE
 │
 ▼
[Quality Gate: Blur / Glare / GPS Check]
 ├── Không đạt chất lượng / Mất GPS ──▶ Gắn cờ UNKNOWN (Flag for Review)
 │
 ▼ Đạt chất lượng
[Stage 1: YOLOv8n Edge Detection]
 ├── score < τ_det ──────────────────▶ Mặt đường bình thường (Bỏ qua, không gửi Cloud)
 │
 ▼ score >= τ_det (Crop ROI + 15% padding)
[Module 3: Spatial Deduplication (ByteTrack + PostGIS)]
 ├── Trùng thực thể đang theo dõi ───▶ Cập nhật Frame_Detection (Giữ ROI nét nhất)
 │
 ▼ Hư hỏng mới / ROI đại diện tốt nhất
[Cloud Preprocessing: IPM Top-down Rectification]
 │
 ▼
[Stage 2: U-Net / DeepLabV3+ Segmentation]
 ├── mask_conf < τ_seg hoặc mask rỗng ▶ Gắn cờ UNKNOWN (Nghi ngờ nhiễu bóng râm/hố ga)
 │
 ▼ mask_conf >= τ_seg
[Geometric Quantification: Pixel → m / mm / m²]
 │
 ▼
[GIS Mapping (Cột Km) + Rule Engine]
 │
 ▼
OUTPUT: Hồ sơ hư hỏng + Mức rủi ro (LOW / CONDITIONAL / HIGH / UNKNOWN) + Bằng chứng
2.5. Rule Engine (Bộ luật đánh giá rủi ro & Khuyến nghị bảo trì)
Rule Engine là tầng suy luận xác định (deterministic, không dùng hộp đen ML) giúp
mọi quyết định trên hệ thống RAMS/PMS đều minh bạch, có thể kiểm toán theo tiêu
chuẩn kỹ thuật đường bộ:
- Nhóm 1 – UNKNOWN (Không đủ tin cậy / Nghi ngờ nhiễu):
IF gps_valid == FALSE OR image_quality_pass == FALSE OR
stage1_confidence < τ_det_high AND stage2_confidence < τ_seg OR
mask_pixel_count < MIN_VALID_PIXELS THEN risk_level =
UNKNOWN; recommended_action = MANUAL_REVIEW;
is_flagged_noise = TRUE
- Nhóm 2 – HIGH (Hư hỏng nghiêm trọng / Nguy hiểm trực tiếp):
IF (damage_type == D40 AND area_m2 >= 0.20) OR (damage_type ==
D20 AND area_m2 >= 1.00) OR (damage_type IN [D00, D10] AND
width_mm >= 15.0) THEN risk_level = HIGH; recommended_action =
EMERGENCY_REPAIR
- Nhóm 3 – CONDITIONAL (Cảnh báo trung bình / Cần lên kế hoạch duy tu):
ELSE IF (damage_type == D40 AND area_m2 < 0.20) OR (damage_type
== D20 AND 0.25 <= area_m2 < 1.00) OR (damage_type IN [D00,
D10] AND (5.0 <= width_mm < 15.0 OR length_m >= 2.0)) THEN
risk_level = CONDITIONAL; recommended_action =
SCHEDULE_REPAIR
- Nhóm 4 – LOW (Hư hỏng nhẹ / Theo dõi định kỳ):
ELSE IF (damage_type IN [D00, D10] AND width_mm < 5.0 AND
length_m < 2.0) OR (damage_type == D20 AND area_m2 < 0.25)
THEN risk_level = LOW; recommended_action = MONITOR
(Các ngưỡng kích thước có thể cấu hình linh hoạt qua tệp rules_config.yaml theo cấp
hạng đường cao tốc, quốc lộ hoặc đường nội đô).
2.6. Confidence Fusion (Hợp nhất độ tin cậy đa tầng)
Hệ thống không gộp chung thành một con số mơ hồ mà báo cáo tách bạch 3 chỉ số tin
cậy đi kèm bằng chứng:
- detection_confidence (từ Stage 1 YOLOv8n): Mức độ chắc chắn về chủng loại
hư hỏng.
- segmentation_confidence (trung bình xác suất pixel trong vùng mask từ Stage 2):
Mức độ chắc chắn về biên dạng và kích thước đo được.
- spatial_confidence (dựa trên chất lượng tín hiệu GPS HDOP và số khung hình
xác nhận liên tiếp): Mức độ chắc chắn về vị trí tọa độ thực địa.
Chỉ số quyết định tổng hợp (decision_confidence) được tính theo nguyên tắc điểm yếu
nhất (min-weighted fusion): nếu bất kỳ thành phần nào rơi dưới ngưỡng an toàn, hệ
thống tự động hạ cấp sang trạng thái UNKNOWN để yêu cầu kiểm tra thủ công.
2.7. Các thí nghiệm bắt buộc
- EXP-01 – Stage 1 Detection Baseline (YOLOv8n): Đánh giá YOLOv8n trên
RDD-2022 (10.000–12.000 ảnh) trước và sau Pha 2 Fine-tuning trên VN-RoadField. Metrics: Precision, Recall, mAP@0.5, mAP@0.5:0.95, FPS trên CPU/
GPU.
- EXP-02 – Stage 2 Segmentation Comparison: So sánh U-Net (ResNet34/
MobileNetV3) với DeepLabV3+ và so sánh hàm mất mát (BCE vs. Dice vs.
BCE+Dice) trên UAV-SEG-2025. Metrics: mIoU, Dice Score (F1-pixel),
Precision/Recall mức pixel, Latency/ROI.
- EXP-03 – Đánh giá sai số định lượng hình học (IPM + Pixel-to-Real): Kiểm
chứng trên các mẫu vết nứt/ổ gà có đo kích thước thực tế bằng thước ngoài
hiện trường (hoặc vật chuẩn kích thước biết trước). Metrics: MAE (Sai số tuyệt
đối trung bình), MAPE (% sai số tương đối) cho chiều dài, bề rộng và diện tích.
- EXP-04 – So sánh kiến trúc Single-Stage vs. Cascade 2-Stage: Chứng minh hiệu
quả băng thông, tốc độ xử lý tổng thể và độ chính xác biên dạng giữa việc chạy
Segmentation trực tiếp trên toàn ảnh góc xiên so với Cascade (YOLOv8n Crop
→ IPM → Segmentation). Đây là thí nghiệm trọng tâm của đồ án.
- EXP-05 – Robustness & Hard-Negative Noise Test: Đánh giá tỷ lệ nhận diện
nhầm (False Positive Rate) trên tập VN-Hard-Negatives (bóng râm, vũng nước,
nắp hố ga, vạch kẻ bong tróc) và đường cong suy giảm hiệu năng theo mức độ
mờ nhòe/thiếu sáng/nén ảnh.
- EXP-06 – Spatial Deduplication Evaluation: Kiểm thử trên đoạn video mẫu quay
thực tế (30–60 fps), so sánh tổng số hư hỏng đếm được trước và sau lọc trùng
so với số hư hỏng thực tế ngoài đường (Duplicate Reduction Rate, Counting
Error).
- EXP-07 – End-to-End Risk Assessment & Latency Profiling: Đánh giá toàn trình
từ video đầu vào đến nhãn rủi ro (LOW/CONDITIONAL/HIGH/UNKNOWN)
và đo phân bổ độ trễ từng công đoạn (Edge, Upload, IPM, Cloud Seg, DB/
GIS). Metrics: Macro-F1, Confusion Matrix, Unknown Detection Rate, End-toEnd Latency.
2.8. Ngưỡng nghiệm thu kỹ thuật dự kiến (Mục tiêu nội bộ MVP)
- Stage 1 (YOLOv8n trên tập Test hỗn hợp): mAP@0.5 >= 0.72; Recall riêng lớp ổ
gà D40 >= 0.80; tốc độ suy luận >= 30 FPS (GPU/biên tối ưu ONNX).
- Stage 2 (Segmentation trên UAV-SEG-2025): Dice Score >= 0.75; mIoU >= 0.68.
- Sai số đo kích thước thực tế (sau IPM chuẩn hóa): MAPE <= 15% đối với chiều
dài vết nứt và diện tích ổ gà.
- Khả năng chống nhiễu (VN-Hard-Negatives): False Positive Rate (FPR) <= 8%.
- Phân loại rủi ro End-to-End: Macro-F1 >= 0.80.
Công nghệ chốt triển khai cho hệ thống: Python + FastAPI, PostgreSQL + PostGIS,
Object Storage (MinIO hoặc lưu trữ tệp cục bộ cho MVP), Redis + Background
Worker (tùy chọn xử lý video bất đồng bộ) và Docker.
None
3.1. Kiến trúc backend
Luồng kiến trúc phân tầng tách biệt rõ Tầng Biên và Tầng Đám Mây:
 [Thiết bị biên: Smartphone / Dashcam / Web Upload]
 │ (REST API / Multipart: ROI Crop hoặc Video + GPS log)
 ▼
 [FastAPI Backend Gateway]
 │
 ┌───────┼───────────────┬───────────────┐
 ▼ ▼ ▼ ▼
Ingestion Detection Segmentation GIS & RAMS
Service & Dedup & Quantify Decision Service
 Service Service
 │ │ │ │
 ▼ ▼ ▼ ▼
 FFmpeg YOLOv8n IPM + U-Net/ PostGIS Spatial
 Quality ByteTrack DeepLabV3+ Join (Cột Km) +
 Gate Skeleton/Dist Rule Engine
 │ │ │ │
 └───────┴───────┬───────┴───────────────┘
 ▼
 [PostgreSQL + PostGIS] + [Object Storage: ROI/IPM/Mask]
 │
 ▼
 [GeoJSON API / RAMS PMS Export / Dashboard Frontend]
3.2. Các service bắt buộc
- IngestionService: Kiểm tra định dạng/dung lượng video và tệp GPS, tách khung
hình bằng FFmpeg, đồng bộ timestamp-GPS và chạy Quality Gate lọc mờ/lóa.
- DetectionService: Nạp trọng số YOLOv8n (PyTorch/ONNX), suy luận phát hiện
4 nhãn D00/D10/D20/D40 và thực hiện Crop ROI kèm 15% padding.
- DeduplicationService: Quản lý theo dõi đa khung hình (ByteTrack) và truy vấn
không gian PostGIS để gộp các phát hiện trùng tọa độ về chung một
distress_id.
- IPMService: Đọc ma trận hiệu chuẩn camera từ inspection_sessions, thực hiện
biến đổi phối cảnh ngược sang góc nhìn phẳng Top-down.
- SegmentationService: Nạp mô hình U-Net / DeepLabV3+, suy luận sinh Binary
Mask và hậu xử lý hình thái học.
- QuantificationService: Tính toán length_m, width_mm, area_m2 từ Binary Mask
kết hợp hệ số pixel_to_mm_scale.
- GISMappingService: Ánh xạ tọa độ GPS lên bảng road_segments để suy ra tuyến
đường, lý trình Cột Km và đơn vị quản lý.
- DecisionService: Chạy Rule Engine đánh giá rủi ro (LOW/CONDITIONAL/
HIGH/UNKNOWN), tổng hợp Confidence Fusion và tạo đối tượng bằng
chứng (Evidence Object).
3.3. API specification
- API 1 – POST /api/v1/sessions: Khởi tạo phiên tuần đường mới kèm thông số
camera và ma trận IPM.
- API 2 – POST /api/v1/analyze/video (hoặc POST /api/v1/edge/detections): Nhận
video quay sẵn + tệp GPS (chế độ MVP demo) hoặc nhận trực tiếp gói tin ảnh
ROI từ tầng biên để đưa vào hàng đợi xử lý.
- API 3 – GET /api/v1/jobs/{job_id}: Theo dõi trạng thái tiến trình xử lý
(QUEUED / EXTRACTING / STAGE1_DETECTING /
STAGE2_SEGMENTING / DONE / FAILED) kèm phần trăm hoàn thành.
- API 4 – GET /api/v1/distresses: Truy vấn danh sách hồ sơ hư hỏng có lọc theo
tuyến đường, loại bệnh lý (D00–D40), mức rủi ro (LOW/CONDITIONAL/
HIGH/UNKNOWN) và khoảng thời gian.
- API 5 – GET /api/v1/distresses/{distress_id}: Lấy chi tiết hồ sơ hư hỏng kèm
bằng chứng trực quan (URL ảnh ROI, ảnh IPM, ảnh Mask, kích thước thực tế,
quy tắc Rule Engine đã kích hoạt và tọa độ Cột Km).
- API 6 – GET /api/v1/map/geojson: Xuất dữ liệu tọa độ và trạng thái rủi ro theo
chuẩn GeoJSON để hiển thị trực tiếp lên bản đồ số GIS (Leaflet/Mapbox) và
xuất tích hợp RAMS/PMS.
- API 7 – POST /api/v1/distresses/{distress_id}/verify: Cho phép cán bộ tuần
đường xác minh thủ công các trường hợp gắn cờ UNKNOWN (Xác nhận
đúng / Báo động giả / Cập nhật trạng thái đã sửa chữa).
3.4. Error handling
Hệ thống bắt buộc bắt lỗi tường minh bằng mã lỗi chuẩn hóa, không trả stack trace kỹ
thuật ra giao diện người dùng:
- FILE_TOO_LARGE / UNSUPPORTED_FORMAT: Tệp video/ảnh vượt dung
lượng hoặc sai định dạng.
- MISSING_OR_INVALID_GPS: Không có dữ liệu tọa độ GPS hoặc tọa độ nằm
ngoài vùng tuyến quản lý.
- IPM_CALIBRATION_MISSING: Phiên thu thập chưa cấu hình ma trận hiệu
chuẩn phối cảnh.
- LOW_IMAGE_QUALITY: Toàn bộ đoạn dữ liệu bị mờ nhòe nặng hoặc mất
sáng.
- MODEL_INFERENCE_FAILURE / DATABASE_FAILURE / TIMEOUT: Lỗi
quá tải GPU, lỗi truy vấn PostGIS hoặc quá thời gian xử lý.
3.5. Logging
Mỗi job và mỗi hư hỏng được xử lý bắt buộc ghi nhận log cấu trúc (JSON structured
logging): job_id, session_id, timestamp, total_frames, valid_frames,
stage1_latency_ms, ipm_latency_ms, stage2_latency_ms, db_gis_latency_ms,
total_latency_ms, detections_count, unique_distresses_count,
unknown_flagged_count, model_versions, error_code.
4. XÂY DỰNG GIAO DIỆN
Giao diện Web Dashboard (MVP) phục vụ trình diễn trực tiếp pipeline 2 giai đoạn và
mô phỏng Lớp Tình trạng (PMS) trên bản đồ GIS, gồm tối thiểu 4 màn hình cốt lõi và
1 trang quản trị:
4.1. Screen 1 – Upload & Cấu hình phiên tuần đường
- Cho phép kéo thả (Drag & Drop) tệp video hành trình (MP4/MOV) hoặc bộ ảnh
hiện trường kèm tệp dữ liệu tọa độ GPS (CSV/GPX/JSON).
- Form khai báo nhanh cấu hình: Tên tuyến đường, loại mặt đường (Nhựa / Bê
tông), cấu hình preset góc đặt camera (IPM calibration profile) và chế độ che
mờ quyền riêng tư (Bật/Tắt).
- Nút kích hoạt: PHÂN TÍCH TUYẾN ĐƯỜNG (ANALYZE).
4.2. Screen 2 – Processing (Theo dõi tiến trình Cascade trực tiếp)
Hiển thị tiến độ từng bước minh bạch theo đúng kiến trúc hệ thống (không dùng thông
báo chung chung "AI đang suy nghĩ"):
- [✓] Trích xuất khung hình & Đồng bộ tọa độ GPS
- [✓] Kiểm tra chất lượng ảnh (Quality Gate)
- [✓] Stage 1 – YOLOv8n phát hiện nhanh & Cắt vùng ROI
- [○] Lọc trùng không gian & Hiệu chỉnh phối cảnh phẳng (IPM)
- [○] Stage 2 – Tách viền điểm ảnh (Mask) & Đo kích thước thực
- [○] Ánh xạ Cột Km & Đánh giá rủi ro PMS
4.3. Screen 3 – Bản đồ số GIS & Dashboard Tổng quan RAMS/PMS
- Nửa màn hình chính là bản đồ số GIS (Leaflet/OpenStreetMap) hiển thị tuyến
đường và các điểm đánh dấu hư hỏng phân màu trực quan theo 4 mức rủi ro:
Xanh lá (LOW): Hư hỏng nhẹ, theo dõi định kỳ.
Vàng (CONDITIONAL): Cảnh báo trung bình, lập kế hoạch vá sửa.
Đỏ (HIGH): Nguy hiểm, kích hoạt sửa chữa khẩn cấp.
Xám (UNKNOWN): Nghi ngờ nhiễu, chờ xác minh thủ công.
- Thanh bộ lọc nhanh theo tuyến đường, loại bệnh lý (D00, D10, D20, D40), mức
độ rủi ro và bảng thống kê chỉ số tổng hợp (Tổng số hư hỏng sau lọc trùng, mật
độ hư hỏng/km, tỷ lệ ổ gà nguy hiểm, nút xuất báo cáo CSV/GeoJSON chuẩn
RAMS).
4.4. Screen 4 – Chi tiết hồ sơ hư hỏng & Evidence (Bằng chứng minh họa)
Khi nhấp vào một điểm hư hỏng trên bản đồ hoặc bảng danh sách, hiển thị 4 khối
thông tin rõ ràng:
- Khối 1 – Trực quan hóa Cascade (So sánh 3 lớp ảnh cạnh nhau): Ảnh gốc có
Bounding Box (Stage 1) → Ảnh ROI đã duỗi phẳng Top-down (IPM) → Ảnh
phủ mặt nạ điểm ảnh Binary Mask (Stage 2).
- Khối 2 – Thông số định lượng: Mã bệnh lý (D00/D10/D20/D40), chiều dài (m),
bề rộng (mm), diện tích (m²), vị trí tọa độ GPS và lý trình Cột Km, đơn vị quản
lý tuyến.
- Khối 3 – Đánh giá rủi ro & Bằng chứng Rule Engine: Mức rủi ro cuối cùng, 3 chỉ
số độ tin cậy (Detection / Segmentation / Spatial), quy tắc cụ thể đã kích hoạt
và khuyến nghị hành động.
None
- Khối 4 – Xác minh phản hồi (Human-in-the-loop): Nút cho phép cán bộ tuần
đường xác nhận đúng, gắn cờ báo động giả (False Positive) hoặc cập nhật trạng
thái đã bảo trì.
4.5. Chức năng quản trị (/admin)
Phục vụ giảng viên và quản trị viên kiểm tra hệ thống: xem/chỉnh sửa cấu hình
ngưỡng Rule Engine (rules_config), quản lý danh mục tuyến đường GIS, theo dõi nhật
ký độ trễ (latency logs), tải xuống bảng kết quả thực nghiệm (CSV) và quản lý các
phiên bản mô hình AI đang chạy.
5. TRIỂN KHAI, MLOPS VÀ ROADMAP
5.1. Cấu trúc repository
pavement-distress-ai/
├── backend/
│ ├── api/ # FastAPI routers (sessions, analyze, distresses, map, admin)
│ ├── schemas/ # Pydantic request/response models
│ ├── services/
│ │ ├── ingestion_service.py
│ │ ├── detection_service.py
│ │ ├── deduplication_service.py
│ │ ├── ipm_service.py
│ │ ├── segmentation_service.py
│ │ ├── quantification_service.py
│ │ ├── gis_service.py
│ │ └── decision_service.py
│ ├── database/ # SQLAlchemy + GeoAlchemy2 (PostGIS) models & migrations
│ └── main.py
├── models/
│ ├── stage1_yolov8n/ # Weights (.pt / .onnx) + model_card.json
│ ├── stage2_segmentation/ # U-Net / DeepLabV3+ weights + model_card.json
│ └── ipm_calibration/ # Camera calibration matrices
├── data/
│ ├── raw/ # RDD-2022, UAV-SEG-2025, VN-Road-Field
│ ├── processed/ # YOLO TXT, resized masks, ROI samples
│ └── test_queries/ # Frozen test set & VN-Hard-Negatives
├── experiments/
│ ├── exp01_yolov8n/
│ ├── exp02_segmentation/
│ ├── exp03_ipm_measurement/
│ ├── exp04_cascade_vs_single/
│ ├── exp05_robustness_noise/
│ ├── exp06_deduplication/
│ └── exp07_end_to_end/
├── frontend/ # Dashboard + Leaflet GIS map
├── docker/ # Dockerfile & docker-compose.yml
├── configs/ # rules_config.yaml, thresholds.yaml
├── scripts/ # Data filter, VOC-to-YOLO converter, IPM calibrator
├── tests/ # Unit tests cho Rule Engine, IPM, API
└── README.md
5.2. Model versioning & Experiment tracking
- Mỗi phiên bản mô hình phải lưu đầy đủ metadata trong model_card.json:
model_name, stage (stage1/stage2), backbone, dataset_version, training_phase
(pretrain/finetune), input_size, loss_function, threshold_config, git_commit,
created_at.
- Mỗi thí nghiệm (EXP-01 đến EXP-07) lưu kết quả định lượng chuẩn hóa dưới
dạng tệp CSV/JSON kèm biểu đồ (PR curve, Confusion Matrix, Robustness
curve) để đối chiếu tái lập dễ dàng mà chưa bắt buộc triển khai MLflow phức
tạp ở mức MVP.
5.3. Kiến trúc triển khai Docker
Đóng gói tối thiểu 3–4 container thông qua docker-compose.yml:
- backend: FastAPI + OpenCV + ONNXRuntime/PyTorch suy luận Stage 1 &
Stage 2.
- postgres-postgis: Cơ sở dữ liệu PostgreSQL tích hợp sẵn PostGIS lưu bảng dữ
liệu và hình học GIS.
- frontend: Giao diện Web Dashboard + Bản đồ số.
- minio (hoặc volume lưu trữ nội bộ) và redis (tùy chọn cho tác vụ phân tích video
dài chạy nền).
5.4. Roadmap triển khai 12 tuần & Các milestone bắt buộc
- Tuần 1 (Chốt kiến trúc & Schema): Đóng băng đề cương, sơ đồ pipeline Cascade,
Database Schema (PostGIS) và tài liệu đặc tả API.
- Tuần 2 (Thu thập & Làm sạch dữ liệu): Tải RDD-2022 (lọc 10.000–12.000 ảnh
châu Á + cân bằng D40), UAV-SEG-2025, chuẩn hóa VOC sang YOLO và
chia tập Train/Val/Test chống rò rỉ dữ liệu.
- Tuần 3 (Thu thập mẫu thực địa & Tiền xử lý – Milestone M1: Data Ready): Quay
thu thập 300–500 ảnh thực địa Việt Nam (C1 + C2 Hard-Negatives), hoàn thiện
script Quality Gate và hiệu chuẩn ma trận IPM mẫu.
- Tuần 4 (Stage 1 Baseline – Milestone M2: Detection Ready): Huấn luyện Pha 1
YOLOv8n trên RDD-2022, chạy EXP-01 bản cơ sở và tối ưu ngưỡng τ_det.
- Tuần 5 (Domain Fine-tuning & Xuất biên): Huấn luyện Pha 2 YOLOv8n trên tập
VN-Road-Field, kiểm thử độ bền nhiễu sơ bộ và xuất trọng số ONNX.
- Tuần 6 (Stage 2 Segmentation – Milestone M3: Segmentation Ready): Huấn
luyện U-Net và DeepLabV3+ trên UAV-SEG-2025, so sánh hàm mất mát
(EXP-02).
- Tuần 7 (IPM & Định lượng hình học): Cài đặt hoàn chỉnh bộ quy đổi pixel →
chiều dài (m), bề rộng (mm), diện tích (m²); đo kiểm sai số thực tế (EXP-03).
- Tuần 8 (Tích hợp Cascade & Chống nhiễu – Milestone M4: Cascade AI Ready):
Ghép nối hoàn chỉnh YOLOv8n → IPM → Stage 2, chạy EXP-04 (Cascade vs.
Single-Stage) và EXP-05 (Hard-Negative Robustness).
- Tuần 9 (PostGIS, Lọc trùng & Rule Engine – Milestone M5: Intelligence Ready):
Triển khai database PostGIS, thuật toán ByteTrack + gom cụm bán kính
(EXP-06) và bộ Rule Engine đánh giá 4 mức rủi ro kèm unit tests.
- Tuần 10 (Backend FastAPI & Frontend GIS – Milestone M6: Full App Ready):
Hoàn thiện API, giao diện 4 màn hình, bản đồ số Leaflet hiển thị điểm màu
theo rủi ro và xem Evidence 3 lớp ảnh.
- Tuần 11 (Đánh giá End-to-End & Hoàn thiện – Milestone M7: Final Evaluation):
Chạy EXP-07 trên video thực tế, phân tích lỗi (Error Analysis), tối ưu hóa độ
trễ và bổ sung che mờ quyền riêng tư (nếu kịp tiến độ).
- Tuần 12 (Docker Deployment & Báo cáo – Milestone M8: Delivery): Đóng gói
Docker, quay video demo thực tế, tổng hợp toàn bộ bảng biểu/hình vẽ và hoàn
thiện báo cáo kỹ thuật.
5.5. Bộ hình ảnh, bảng biểu bắt buộc & Contribution khoa học
Hệ thống bảng biểu và hình ảnh tối thiểu trong báo cáo kỹ thuật:
- Hình vẽ: Sơ đồ kiến trúc hệ thống tổng thể; Sơ đồ Cascade 2 giai đoạn (Edge–
Cloud); Minh họa biến đổi phối cảnh IPM và quy đổi kích thước từ Skeleton/
Distance Transform; Sơ đồ thực thể liên kết Database (ERD PostGIS); Biểu đồ
đường cong Robustness trước nhiễu môi trường; Ảnh chụp giao diện Bản đồ
GIS và màn hình Evidence.
- Bảng biểu: Thống kê quy mô và phân bố nhãn Dataset; Thiết kế Database
Schema; Bảng kết quả EXP-01 đến EXP-07; Bảng phân tích lỗi (Error
Analysis) các ca nhận diện nhầm điển hình tại Việt Nam.
Ba đóng góp (Contributions) kỹ thuật chính của đề tài:
1. Thiết kế và đánh giá thực nghiệm kiến trúc Cascade 2 giai đoạn (YOLOv8n tầng
biên kết hợp IPM và Semantic Segmentation tầng đám mây) giúp giải quyết
đồng thời bài toán tốc độ quét nhanh và đo lường hình học chính xác.
2. Xây dựng quy trình đánh giá độ bền và chống nhiễu đặc thù cho mặt đường Việt
Nam (bóng râm, vũng nước, nắp hố ga, vạch kẻ đường) kết hợp chiến lược
huấn luyện 2 pha bản địa hóa dữ liệu.
3. Đề xuất khung tích hợp khép kín từ thị giác máy tính đến quản trị tài sản đường
bộ (CV Evidence → PostGIS Deduplication → Rule Engine → PMS Risk
Assessment), đảm bảo tính minh bạch và khả năng mở rộng thực tế.
5.6. Tiêu chí hoàn thành cuối cùng & Kết luận kỹ thuật
Dự án đạt chuẩn nghiệm thu khi trình diễn trực tiếp trọn vẹn quy trình 8 bước trên
video thực địa:
(1) Tải lên video hành trình kèm tệp GPS → (2) Hệ thống trích xuất khung hình và lọc
nhiễu chất lượng → (3) YOLOv8n phát hiện, phân loại 4 nhãn và cắt ROI → (4) Lọc
trùng không gian PostGIS để đếm đúng số hư hỏng thực tế → (5) Hiệu chỉnh phối
cảnh IPM → (6) U-Net/DeepLabV3+ tách mặt nạ điểm ảnh và tính chiều dài/bề rộng/
diện tích → (7) Ánh xạ lý trình Cột Km và chạy Rule Engine ra 4 mức rủi ro → (8)
Hiển thị trực quan lên Bản đồ số GIS kèm màn hình Bằng chứng 3 lớp ảnh.
Kiến trúc đóng băng chính thức của dự án:
- Stage 1 (Edge Detection): YOLOv8n (Train 2 pha: 10.000–12.000 ảnh
RDD-2022 + VN-Road-Field)
- Perspective Normalization: IPM (Homography Top-down)
- Stage 2 (Cloud Segmentation): U-Net / DeepLabV3+ (UAV-SEG-2025)
- Spatial Deduplication: ByteTrack + PostGIS Radius Clustering
- Database & GIS: PostgreSQL + PostGIS
- Decision Layer: Deterministic Rule Engine + Confidence Fusion
- Backend & UI: FastAPI + Web GIS Dashboard (Leaflet)
- Deployment: Docker Compose
Nguyên tắc quản lý tiến độ cốt lõi: Ưu tiên hoàn thiện thông suốt luồng MVP cốt lõi
(YOLOv8n → IPM → Segmentation → Quantification → PostGIS/Rule Engine →
Web GIS) trước khi mở rộng các tính năng nâng cao như ứng dụng di động native 60
fps hay tích hợp phần cứng GPS RTK chuyên dụng.