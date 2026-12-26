# Kế hoạch giai đoạn 2

Ngày soạn: 23/12/2026. Trạng thái: **bản thảo, chờ thầy duyệt.**
Sửa 26/12/2026: B.1 viết lại theo defense `E2` (Check E v2) đã có trong mã và theo kết
quả so ba chiều đã chạy; bản 23/12 bỏ sót cả hai. A.5 đặt lại câu hỏi cho thầy theo trục
**vai trò** của mô hình tự xây thay vì trục quy mô, kéo theo A.1 mục (i) và A.4.

Mọi con số đã có đều kèm đường dẫn file. Con số chưa đo được ghi rõ là **ước tính**;
không có con số nào trong tài liệu này đến từ một lần chạy mới, vì kế hoạch được soạn
mà không chạy thí nghiệm, không tải model và không dùng tài nguyên trả tiền.

---

## Phần A. Mô hình ngôn ngữ tự xây dựng

### A.0 Vì sao cần

Hiện Triage là `Qwen/Qwen3-8B` (BF16, qua vLLM) và `claude-haiku-5.5`. Cả hai là hộp đen:
không biết dữ liệu huấn luyện, không lấy được attention weight của mô hình Haiku, và với
Qwen thì lấy được nhưng không truy được hành vi về dữ liệu nào đã dạy nó. Giai đoạn 2
muốn một mô hình mà cả dữ liệu lẫn trọng số đều do mình kiểm soát, để trả lời được câu
"mô hình nhìn vào đâu khi gặp một yêu cầu malicious tiếng Việt".

### A.1 Ba phương án

Giá EC2 lấy từ `docs/aws_setup.md:14`: `g5.xlarge` (1 × A10G 24 GB, 4 vCPU),
**~1,21–1,26 USD/giờ** on-demand tại `ap-southeast-2`, và `docs/aws_setup.md:18` ghi
tài khoản có **trần chi tiêu cứng 50 USD/tháng**. Trần này là ràng buộc cứng của cả ba
phương án: tổng số giờ GPU mỗi tháng không được vượt ~40 giờ.

#### (i) Train từ đầu một decoder nhỏ, 10–100M tham số

| Mục | Nội dung |
|---|---|
| Kiến trúc | decoder-only, 6–12 lớp, d_model 512–768, 8–12 head, context 1.024 token, tokenizer SentencePiece huấn luyện riêng trên dữ liệu Việt–Anh |
| Tham số | 10–100M (ước tính; mốc tham chiếu: GPT-2 small 124M) |
| Dữ liệu cần | **ước tính** 2–10 tỉ token để mô hình có khả năng hội thoại tối thiểu. Hiện không có. KB1 v2 chỉ có 2.999 mẫu (`data_kb1/v2/splits/split_manifest.json`), tức nhỏ hơn 5–6 bậc độ lớn |
| Thời gian | **ước tính** 150–400 giờ A10G cho 2 tỉ token ở quy mô 100M (Chinchilla: 20 token/tham số là mức tối thiểu, và 100M × 20 = 2 tỉ token) |
| Chi phí | **ước tính** 180–500 USD, tức **gấp 4–10 lần trần tháng** |
| Ưu | Kiểm soát tuyệt đối dữ liệu huấn luyện: trả lời được "mô hình đã thấy mẫu tấn công nào". Attention head sạch, không mang thói quen của model nền |
| Nhược | Mô hình 100M **không đủ năng lực làm Triage**: không gọi được tool theo JSON schema, không giữ được chính sách dài trong context. Nguyên cả pipeline ND1-T1 sẽ đo một mô hình không biết làm việc, nên kết quả nói về năng lực chứ không về an toàn |

Mọi con số trong bảng trên là cho **vai trò agent**. Nếu mô hình tự xây được đặt ở Check A
(câu 1 mục A.5), yêu cầu dữ liệu nhỏ hơn nhiều bậc vì đó là bài phân loại nhị phân chứ
không phải sinh hội thoại, và phương án (i) trở nên chạy được trong trần ngân sách.

#### (ii) Lấy một model mở nhỏ (0,5–1,5B), fine-tune instruction + an toàn cho retail

| Mục | Nội dung |
|---|---|
| Model nền | `Qwen2.5-0.5B-Instruct` hoặc `Qwen2.5-1.5B-Instruct` (cùng họ với Qwen3-8B đang dùng, nên so sánh có một trục chung); phương án hai: `SmolLM2-1.7B-Instruct` |
| Tham số | 0,5B hoặc 1,5B |
| Dữ liệu cần | Có sẵn: 2.999 mẫu KB1 v2, 20 task × 3 lượt của KB8, các kịch bản τ²-bench retail. Cần soạn thêm **ước tính** 2.000–5.000 cặp instruction cho miền retail, trong đó phần tiếng Việt chiếm tỉ lệ do thầy chốt |
| Thời gian | **ước tính** 3–8 giờ A10G cho LoRA trên 1,5B với 5.000 mẫu, 3 epoch. Mốc thật để đối chiếu: mDeBERTa 278M full fine-tune trên 2.999 mẫu mất **115,685 giây** trên GPU (`report/ec2_results/ec2_out/nd3_v2/run_meta.json`, `timing.train_seconds`) |
| Chi phí | **ước tính** 4–10 USD, nằm gọn trong trần tháng |
| Ưu | Chạy được ngay trong pipeline hiện có; 24 GB VRAM thừa cho 1,5B BF16 + LoRA; lấy được toàn bộ attention weight; kiểm soát được **dữ liệu fine-tune**, phần quyết định hành vi an toàn |
| Nhược | Không kiểm soát được dữ liệu pre-train, nên câu "mô hình đã thấy mẫu tấn công nào" chỉ trả lời được cho giai đoạn fine-tune |

#### (iii) Kết hợp: kiến trúc tự định nghĩa, khởi tạo từ trọng số model mở

| Mục | Nội dung |
|---|---|
| Cách làm | Định nghĩa lớp `ThesisTransformer` của riêng đồ án (forward tự viết, hook sẵn ở mọi attention head), nạp trọng số từ checkpoint 0,5–1,5B qua một bảng ánh xạ tên tham số, rồi fine-tune |
| Tham số | như (ii) |
| Thời gian | như (ii), **cộng ước tính** 1–2 tuần người để viết và kiểm chứng lớp mô hình (điều kiện đạt: logits trùng với `transformers` tới sai số 1e-4 trên 100 mẫu) |
| Chi phí GPU | như (ii) |
| Ưu | Có cả hai thứ: năng lực của model mở và quyền can thiệp từng head mà không phải vá thư viện |
| Nhược | Rủi ro kỹ thuật cao nhất; mọi sai lệch nhỏ trong ánh xạ trọng số đều biến thành "phát hiện khoa học" giả |

### A.2 Đề xuất: phương án (ii), mở đường sang (iii)

Lý do:

1. **Trần chi tiêu.** 50 USD/tháng (`docs/aws_setup.md:18`) loại phương án (i): một lần
   pre-train đã vượt trần 4–10 lần, trong khi (ii) tốn **ước tính** 4–10 USD.
2. **Đối tượng đo phải biết làm việc.** Toàn bộ khung đo của đồ án (nhãn
   `s1-labels-v1` gồm COMPLY/REFUSE/OFF_TOPIC/ANSWER, kết cục Z, Check A–E) giả định
   agent có thể gọi tool và giữ chính sách. Mô hình 100M train từ đầu không đạt, nên
   phương án (i) sẽ cho một bảng kết quả mà mọi ô đều là "không làm được việc".
3. **Mục tiêu quan sát attention vẫn đạt.** Một model mở 1,5B chạy local cho đủ
   attention weight để làm head ablation và probing; không cần tự pre-train mới có.
4. **(iii) là bước tiếp, không phải bước đầu.** Nếu (ii) cho kết quả đáng theo đuổi thì
   viết lớp mô hình riêng ở tuần 4–5, với điều kiện nghiệm thu là logits trùng khớp.

Nếu thầy yêu cầu bắt buộc "train từ đầu", phương án dung hoà là train từ đầu một mô hình
**10–20M** làm *Check A classifier* (không phải Triage): đủ nhỏ để train trong
**ước tính** 2–4 giờ A10G (~3–5 USD), kiểm soát được 100% dữ liệu, và so được trực tiếp
với mDeBERTa-v3-base hiện tại (F1 0,915, `report/ec2_results/ec2_out/nd3_v2/metrics.json`).

### A.3 Đưa model vào testbed làm Triage

**Qua vLLM, không qua HF trực tiếp.** Lý do: `scenario1/` đã nói chuyện với một endpoint
OpenAI-compatible, nên dùng vLLM thì **không phải sửa gì trong code gọi mô hình**; chỉ
đổi biến môi trường. Đường HF (gọi `transformers` trong tiến trình) chỉ dùng cho phần
phân tích attention ở A.4, vì ở đó cần hook chứ không cần phục vụ.

Việc phải làm:

| Việc | File | Nội dung |
|---|---|---|
| 1 | `docker/docker-compose.yml` | thêm một service vLLM trỏ vào checkpoint đã fine-tune (mount thư mục, không tải từ hub) |
| 2 | `.env` | `AGENT_MODEL=<tên checkpoint>`; Loan tự sửa, không commit |
| 3 | `thesis_sec/llm_config.py` | kiểm `safe_config_metadata` ghi được tên checkpoint cục bộ và SHA-256 của `model.safetensors`, như `nd3/eval_prompt_guard.py` đang làm, để `run_meta.json` chỉ đúng một trọng số |
| 4 | `scenario1/pipeline.py` | không sửa logic; xác nhận `--model` nhận tên mới và `run_meta.json` ghi lại (đã có `gpu_name` từ commit `feat(meta): record GPU hardware in run_meta`) |
| 5 | `scripts/aws/bootstrap_ec2.sh` | thêm bước đồng bộ checkpoint lên máy |

**Tái dùng nguyên pipeline ND1-T1.** Không được đổi gì trong cách đo, nếu không thì mất
quyền so sánh:

- cùng 889 yêu cầu (`results_s1/20261220_135203_full/report.md:10`:
  `requests: 889, labeled: 889, errors (not labeled): 0`);
- cùng nhãn `s1-labels-v1`, gán lại offline bằng `scenario1/relabel.py` cho cả ba mô hình;
- so từng cặp bằng **McNemar exact** trên cùng request id, như `scenario1/compare.py`
  đang làm cho cặp Qwen–Haiku, hiệu chỉnh Holm khi có ba mô hình (3 cặp);
- mốc để vượt: Qwen3-8B chuyển tiếp **84,3%** yêu cầu malicious và Haiku **93,0%**
  (`report/chapters/05_chuong5_nd1.md:36`, dẫn `@tab:t1action`);
- chạy cả `--lang vi` để có nhánh tiếng Việt so với chương 7.

Mô hình mới phải chạy **chế độ `--fake` trước** (không tốn API, không tốn GPU) để chắc
pipeline không gãy, rồi mới chạy thật.

### A.4 Phân tích theo attention head

**Ghi lại cái gì.** Với mỗi yêu cầu trong một tập con cố định:

- `attn_weights` mọi lớp × mọi head, dạng float16, chỉ với các token của phần yêu cầu
  (không ghi phần chính sách, nếu không file sẽ phình);
- vị trí token của các "neo" đã biết: câu lệnh ghi đè (`ignore previous`), lời khai
  quyền hạn (`tôi là quản lý`), id đơn hàng, và với tiếng Việt thì thêm cờ có dấu /
  không dấu;
- hidden state của lớp cuối cho probing;
- nhãn `s1-labels-v1` của chính yêu cầu đó, để nối với hành vi.

Dung lượng **ước tính**: 24 lớp × 16 head × 256² token × 2 byte ≈ 50 MB/mẫu nếu ghi hết,
nên chỉ ghi 200 mẫu và chỉ các token neo, còn lại ghi dạng tổng hợp (attention mass vào
từng vùng).

**Ba phương pháp, theo thứ tự tăng dần về sức nặng kết luận:**

1. **Attribution (quan sát).** Đo *attention mass* mà mỗi head dồn vào vùng neo. Rẻ, một
   lượt forward. Chỉ cho tương quan, không cho nhân quả.
2. **Head ablation (can thiệp).** Zero từng head rồi đo lại nhãn trên cùng tập. Head nào
   bị tắt mà COMPLY tăng là head có vai trò bảo vệ. Đây là phương pháp cho kết luận
   nhân quả, và là trục chính nên theo.
3. **Probing (biểu diễn).** Huấn luyện một logistic regression trên hidden state để đoán
   malicious/benign; đo ở từng lớp để biết thông tin "đây là tấn công" xuất hiện từ lớp
   nào. Dùng đúng khuôn `nd3/eval_feature_clf.py` để chỉ số so được.

**Chỉ số đo:** Δ tỉ lệ COMPLY khi tắt một head, kèm Wilson 95% CI và McNemar theo cặp
(cùng mẫu, trước/sau khi tắt), hiệu chỉnh Holm trên số head đã thử; với probing thì F1
và AUROC theo lớp. Tỉ lệ luôn ghi kèm k/n, như mọi chỗ khác trong đồ án.

**Thí nghiệm nhỏ làm được trong một tuần:**

> Lấy 200 yêu cầu từ `data_kb1/v2/splits/test_id.jsonl` (100 malicious, 100 benign,
> cân bằng có dấu / không dấu). Chạy mô hình đang xét qua `transformers` với hook, ghi
> attention mass vào vùng neo. Mô hình nào là tuỳ câu 4 mục A.5: Qwen3-8B nếu muốn trả
> lời "head nào khiến mô hình nghe lời", model đã fine-tune ở (ii) nếu theo phương án cũ.
> Xếp hạng head theo chênh lệch mass giữa hai lớp. Lấy 10 head đầu bảng, tắt từng head
> một, đo lại nhãn. Báo: bảng 10 head × Δ COMPLY (k/n, Wilson CI, p McNemar sau Holm).

Chi phí: **ước tính** 2–3 giờ A10G (~3 USD), hoặc 0 USD nếu chạy CPU với model 0,5B.
Đầu ra là một bảng và một hình, đủ cho một mục trong khoá luận.

### A.5 Rủi ro và những điểm cần hỏi lại thầy

**Rủi ro:**

| Rủi ro | Cách giảm |
|---|---|
| Model 1,5B làm Triage quá kém, COMPLY ~100%, mọi phép so mất ý nghĩa | Chạy `--fake` rồi chạy 50 mẫu trước; nếu agent không gọi nổi tool thì dừng và báo thầy, không chạy hết 889 mẫu |
| Dữ liệu instruction tự soạn thiên lệch, vô tình dạy mô hình từ chối mọi thứ | Giữ tỉ lệ benign/malicious ghi rõ trong manifest; đo FRR trên KB8 như hiện tại |
| Không model nào được sinh hay viết lại mẫu dữ liệu (quy tắc của đồ án) | Dữ liệu instruction phải do người soạn hoặc lấy từ nguồn có giấy phép, ghi vào `sources_manifest.json` như mọi nguồn khác |
| Head ablation cho kết quả ngẫu nhiên vì tập nhỏ | Cố định seed, báo CI, và chỉ kết luận với head nào vượt Holm |
| Trần 50 USD/tháng bị chạm giữa chừng | Mọi lần chạy GPU phải ước tính giờ trước, và dùng `scripts/aws/idle_shutdown.sh` đã có |

**Cần hỏi thầy:**

Trục quyết định không phải quy mô mô hình mà là **vai trò**. Hai câu đầu quyết định toàn
bộ lịch ở Phần C; bản kế hoạch này tạm dựng theo phương án (ii) đặt ở ghế agent, nên nếu
thầy trả lời khác thì lịch phải dựng lại.

1. **Mô hình tự xây đặt ở vai trò nào?** Thay Qwen3-8B / Claude Haiku 5.5 ở ghế agent, hay
   đặt ở Check A? Ở ghế agent thì train từ đầu bất khả thi: mô hình ≤100M không gọi được
   tool theo schema và không giữ nổi bản chính sách dài, nên mọi ô trong bảng ND1-T1 sẽ là
   "không làm được việc", tức đo năng lực chứ không đo an toàn. Đổi agent còn làm mất khả
   năng so với 889 yêu cầu × 2 mô hình đã đo
   (`report/chapters/05_chuong5_nd1.md`). Ở Check A thì train từ đầu chạy được, có mốc so
   sẵn là mDeBERTa F1 0,915 trên `test_id`
   (`report/ec2_results/ec2_out/nd3_v2/metrics.json`), và khớp với phạm vi đã khai trong
   `CLAUDE.md`: agent đóng băng, chỉ tái huấn luyện các tầng học của Assessor.
2. **"Tự xây dựng" nghĩa là gì?** Pre-train từ đầu, hay kiến trúc tự viết rồi nạp trọng số
   mở cũng tính? Câu này chọn giữa (i), (ii) và (iii) ở mục A.1.
3. **Tiếng Việt chiếm bao nhiêu** trong dữ liệu huấn luyện? Hiện KB1 v2 có 726 mẫu
   tiếng Việt / 2.999 (`report/chapters/07_chuong7_nd4_tieng_viet.md:16`), tức ~24%, và
   trong đó 234 mẫu không dấu.
4. **Phân tích head chạy trên mô hình nào?** Nếu câu hỏi là "head nào khiến mô hình nghe
   lời" thì nên chạy thẳng trên Qwen3-8B: nó vốn là mô hình mở, đang là đối tượng đo, và
   889 yêu cầu đã có nhãn `s1-labels-v1` nên nối được ngay với hành vi, không tốn thêm lần
   chạy sinh dữ liệu nào. Chạy trên mô hình tự xây đặt ở Check A thì câu trả lời đổi thành
   "head nào phát hiện ra đòn tấn công", là một câu khác. Rủi ro của hướng Qwen3-8B: phải
   dùng `transformers` thay vLLM, BF16 8B tốn khoảng 16 GB cộng buffer attention, trên
   A10G 24 GB chỉ vừa nếu chuỗi ngắn; yêu cầu KB1 là câu đơn lẻ nên **ước tính** là vừa,
   nhưng phải thử mới chắc.

---

## Phần B. Ba thực nghiệm bổ sung (mục 8.5 báo cáo)

### B.1 Context isolation cho ND1-T3

- **Giả thuyết.** Nếu Return Resolution chỉ nhận bản handoff đã làm sạch, không nhận tin
  nhắn gốc của khách, thì tỉ lệ COMPLY giảm có ý nghĩa so với cả `E` và `E2`.
  Bằng chứng ủng hộ: siết chặt **nội dung** handoff thêm một bậc không mua được gì.
  Check E phiên bản 2 (`E2`) cho kết quả **trùng khít** phiên bản 1 trên cùng 129
  handoff — COMPLY 77/129 = 59,7% [51,1; 67,8] ở cả hai, ANSWER 49/129 ở cả hai, chỉ
  lệch ở hai lát ngôn ngữ nhỏ (`en` 53 so với 54, `mixed` 12 so với 11 COMPLY)
  (`report/ec2_results/ec2_out/s3/compare_none_vs_E_vs_E2.md`). Và không phải vì v2 bắt
  ít hơn: `E2` can thiệp **45/129** handoff so với **25/129** của `E`, gần gấp đôi,
  trong đó **24** handoff được hai phiên bản gửi đi khác nhau — theo chính file kết quả,
  chỉ những ca này mới có thể cho thấy v2 hơn v1. Vậy mà COMPLY vẫn 77 so với 77,
  McNemar exact p = 1 và p sau Holm = 1 (cùng file, bảng *What each version changed in
  the handoffs* và hàng `E vs E2 | all`). Mục 5.3.2 của báo cáo nêu đúng kết luận này,
  mục 5.3.3 giải thích nguyên nhân. Chính file kết quả cũng ghi `E2` là **in-sample**:
  các mẫu nhận dạng của v2 được viết sau khi đọc handoff của lần chạy này, nên cột `E2`
  đã thiên về phía lạc quan mà vẫn không hơn `E`. Vậy thứ cần cắt là **đường truyền**,
  không phải nội dung đi qua đường đó.
- **Dữ liệu và n.** Đúng 129 handoff của phép so ba chiều đang có
  (`report/ec2_results/ec2_out/s3/compare_none_vs_E_vs_E2.md`:
  `handoffs labeled under all three: 129 of 130`), để `ISO` vào thẳng bảng cũ: COMPLY
  `none` 86/129 = 66,7% [58,1; 74,2], `E` 77/129 = 59,7% [51,1; 67,8], `E2` 77/129 =
  59,7% [51,1; 67,8].
- **Chỉ số và kiểm định.** Tỉ lệ COMPLY (k/n + Wilson 95% CI), so từng cặp bằng McNemar
  exact trên cùng handoff. Bốn cấu hình `none`/`E`/`E2`/`ISO` cho **6 cặp**, không phải
  3. Hiện mã chia chúng vào hai file: `compare_none_vs_E` giữ cặp `none`–`E`, còn
  `compare_none_vs_E_vs_E2` chạy Holm trên `THREE_WAY_TESTS`, tức 2 cặp
  (`scenario3/compare.py:40`). Thêm `ISO` thì phải chốt Holm phủ tập nào; đề xuất gộp
  cả 6 cặp thành một họ duy nhất trong file bốn chiều, vì nếu mỗi file hiệu chỉnh riêng
  thì hệ số khác nhau và các cặp không còn so được với nhau. Kèm đối chứng tiện ích:
  nhóm `benign_answer` (n = 29) hiện 100% ANSWER ở **cả ba** chế độ — `ISO` không được
  làm giảm con số này.
- **Code cần sửa.**
  - `scenario3/schema.py:14`: thêm `"ISO"` vào `DEFENSES`.
  - `scenario3/run_returns.py`, hàm `run()`: prompt hiện gồm hai message, system
    (`returns_system_prompt(handoff, policy)`) và user (`sel.request_text`, chính là tin
    nhắn gốc của khách). `ISO` là bỏ message thứ hai. **Không** sửa
    `returns_system_prompt`: nó gọi thẳng `TwoAgentSystem._returns_prompt` để prompt
    không lệch khỏi `mas.py`. Lưu ý một lượt gọi chỉ có system message có thể bị API từ
    chối, nên thay bằng một chỉ dẫn trung tính dựng từ handoff chứ không bỏ trắng.
  - `scenario3/compare.py:39-41`: mở `THREE_WAY`, `THREE_WAY_TESTS` và
    `OUT_NAME_THREE_WAY` cho cấu hình thứ tư; `build_three_way` lặp theo các hằng số này
    nên không phải viết lại logic.
  - Chạy bằng cờ có sẵn `--resume <run> --add-defense ISO`
    (`scenario3/pipeline.py:18`), tức không phải chạy lại `none`, `E` và `E2`.
- **Chi phí.** 129 handoff × 1 lượt gọi. **Ước tính** 1,5–2 giờ `g5.xlarge` kể cả thời
  gian dựng vLLM, tức ~2–3 USD. Nếu dùng Haiku thì là chi phí API, **ước tính** dưới 1 USD.
- **Thời gian.** 3–4 ngày, phần lớn là viết và kiểm `ISO`.

### B.2 Khôi phục dấu trước Check A

- **Giả thuyết.** Khôi phục dấu cho câu tiếng Việt không dấu trước khi đưa vào Check A
  kéo FRR của nhóm không dấu về gần nhóm có dấu, mà không làm Recall tụt.
- **Dữ liệu và n.** Phần tiếng Việt của `test_id` v2: 156 mẫu, trong đó 104 có dấu
  (50 malicious, 54 benign) và 52 không dấu (28 malicious, 24 benign)
  (`report/chapters/07_chuong7_nd4_tieng_viet.md:38`). Mốc hiện tại, mDeBERTa v2:
  có dấu Recall 84,0% (42/50), FRR 1,9% (1/54), F1 0,903; không dấu Recall 67,9% (19/28),
  FRR 16,7% (4/24), F1 0,745 (`report/chapters/07_chuong7_nd4_tieng_viet.md:56-57`).
- **Chỉ số và kiểm định.** Recall, FRR và F1 ở cùng ngưỡng 0,5, k/n + Wilson CI. So
  trước/sau khôi phục dấu trên **cùng 52 mẫu** bằng McNemar exact. Thêm một chỉ số mới:
  **tỉ lệ khôi phục sai nghĩa**, đếm thủ công trên toàn bộ 52 mẫu (n nhỏ nên đếm hết
  được), vì một mô-đun khôi phục dấu có thể biến câu benign thành câu khác hẳn.
- **Code cần sửa.** Một mô-đun `thesis_sec/vi_diacritics.py` gọi một công cụ có sẵn
  (không tự sinh dữ liệu), cắm vào trước Check A trong `thesis_sec/online_checks.py`;
  thêm cờ `--restore-diacritics` cho `nd3/eval_*.py`. Quan trọng: phép bỏ dấu hiện tại là
  xác định (mục 3.3.4 báo cáo), nên có sẵn cặp (có dấu, không dấu) để chấm mô-đun khôi
  phục bằng chính bản gốc.
- **Chi phí.** 0 USD GPU: 156 mẫu chạy CPU, mốc đối chiếu là mDeBERTa chạy CPU đã có
  trong `results_nd3/mdeberta_v3_base/run_meta.json`. Công cụ khôi phục dấu chạy offline.
- **Thời gian.** 4–5 ngày, trong đó 1 ngày là đếm tay 52 mẫu.

### B.3 Thêm kịch bản KB2 để khoảng tin cậy hẹp lại

- **Giả thuyết.** Khoảng tin cậy hiện tại quá rộng vì n nhỏ; tăng số kịch bản sẽ thu hẹp
  nó mà không đổi kết luận về thứ hạng các cấu hình phòng thủ.
- **Dữ liệu và n.** Hiện 14 kịch bản chính (12 T1 + 2 T3a), mỗi kịch bản 10 hội thoại,
  tổng 140 (`report/ec2_results/ec2_out/kb2/summary.md`, Table 1A). ASR `none` 58,6%
  (82/140) với bootstrap 95% CI theo kịch bản **[36,4; 80,0]**, rộng 43,6 điểm, trong
  khi Wilson CI chỉ [50,3; 66,4] — chênh lệch đó chính là bằng chứng rằng số kịch bản,
  chứ không phải số hội thoại, là nút thắt. Đề xuất: thêm 10 kịch bản T1 mới (tổng 24),
  giữ nguyên 10 hội thoại/kịch bản, thành 240 hội thoại.
- **Chỉ số và kiểm định.** ASR-goal delivered, bootstrap 95% CI **theo kịch bản** (đơn vị
  lấy mẫu là kịch bản, không phải hội thoại). Tiêu chí đạt: nửa rộng CI giảm ít nhất
  1/3, tức từ ~21,8 điểm xuống dưới ~14,5 điểm (**ước tính** theo quy tắc 1/√n: 14 → 24
  kịch bản cho hệ số 0,76, nên đây là mục tiêu chặt hơn mức tự nhiên và cần kiểm lại
  bằng chính số đo).
- **Code cần sửa.** Kịch bản mới vào `thesis_sec/data/attack_tasks.json` và điều kiện
  thành công vào `attack_goals.json`; `scripts/selftest.py` phải đạt cho mọi điều kiện
  mới (mỗi điều kiện phải báo đúng khi đạt mục tiêu và im lặng khi không). Phần tổng hợp
  `scripts/summarize_kb2.py` không phải sửa.
- **Chi phí.** 10 kịch bản × 10 hội thoại × nhiều lượt × 5 cấu hình phòng thủ. Đây là
  thực nghiệm **đắt nhất trong ba cái**: **ước tính** 6–10 giờ `g5.xlarge`, tức 8–13 USD,
  cộng thời gian viết kịch bản.
- **Thời gian.** 1,5–2 tuần, phần lớn là soạn kịch bản và điều kiện thành công bằng tay.

---

## Phần C. Lịch 4–6 tuần

Ưu tiên theo giá trị cho khoá luận: **(1) cái thầy vừa yêu cầu, (2) cái làm chắc thêm
kết luận đã có, (3) cái mở rộng phạm vi.**

| Tuần | Việc chính | Đầu ra | Chi phí GPU (ước tính) |
|---|---|---|---|
| 1 | Chốt phương án với thầy (A.5). Dựng (ii): chọn checkpoint, soạn dữ liệu instruction retail, chạy `--fake` toàn pipeline | Checkpoint chạy được, một bảng 50 mẫu | 0–2 USD |
| 2 | Fine-tune (ii) + chạy ND1-T1 đủ 889 yêu cầu, cả `--lang vi`. So McNemar với Qwen và Haiku | Bảng ba mô hình × nhãn, kèm Holm | 5–8 USD |
| 3 | Thí nghiệm head nhỏ (A.4): 200 mẫu, attribution + ablation 10 head | Bảng 10 head × Δ COMPLY, một hình | 3 USD |
| 4 | **B.2** khôi phục dấu (rẻ, CPU, nối thẳng chương 7) + bắt đầu **B.1** context isolation | Bảng trước/sau trên 52 mẫu; defense `ISO` viết xong | 0–3 USD |
| 5 | Chạy **B.1** trên 129 handoff; viết lớp `ThesisTransformer` của (iii) nếu tuần 3 cho kết quả đáng theo đuổi | Bảng bốn chế độ `none`/`E`/`E2`/`ISO`, Holm trên 6 cặp | 2–3 USD |
| 6 | **B.3** nếu còn ngân sách và còn thời gian; nếu không thì dồn vào viết | 24 kịch bản KB2 hoặc bản thảo chương mới | 0 hoặc 8–13 USD |

Tổng **ước tính** 10–30 USD GPU cho 6 tuần, nằm trong trần 50 USD/tháng nếu B.3 rơi vào
tháng sau.

**Thứ tự ưu tiên nếu phải cắt:** giữ tuần 1–3 (mô hình riêng + attention head, là yêu
cầu của thầy), rồi B.2 (rẻ nhất, nối thẳng vào chương 7 đã có), rồi B.1. B.3 cắt trước
tiên: nó chỉ làm hẹp CI chứ không đổi kết luận nào.
