# Chạy thật kịch bản 1 trên EC2 `thesis-gpu` (Qwen3-8B qua vLLM)

Tài liệu này dành cho Loan, chạy trong **EC2 Instance Connect**: AWS Console → EC2 → Instances → `thesis-gpu` → Connect → EC2 Instance Connect.
Máy phải ở trạng thái `Running` trước khi bắt đầu (Loan tự Start trên Console).

Quy ước:
- Mỗi khối là **một lệnh trên một dòng**. Dán nguyên dòng rồi Enter. Dấu ` #` ở cuối dòng chỉ là chú thích rỗng, để nếu trình duyệt dán thừa ký tự thì phần thừa bị bỏ qua.
- Mỗi lệnh tự `cd` vào đúng thư mục, nên mất kết nối giữa chừng thì chỉ cần mở lại terminal và chạy tiếp từ bước đang dở.
- Repo cũ `~/testbed` **giữ nguyên**. Chỉ đọc từ đó `.env` và cache model; không sửa, không `git pull` ở đó. Dữ liệu KB1 đã nằm trong repo mới, không chép từ `~/testbed`.
- Không lệnh nào in giá trị key. `.env` chỉ được chép, và chỉ in các dòng không chứa key.
- Thời gian ghi trong tài liệu là **ước tính**, chưa đo trên máy này.

## Bước 1. Lưới an toàn và kiểm máy

Tự tắt máy (Stop, giữ EBS) sau 3 giờ. Cần thêm giờ thì chạy `sudo shutdown -c` rồi đặt lại.
```bash
sudo shutdown -h +180 #
```
Xem container đang chạy và dung lượng đĩa:
```bash
docker ps --format '{{.Names}}  {{.Status}}'; df -h / | tail -1 #
```
Mong đợi: không có container nào, hoặc chỉ có `thesis-testbed-*` của buổi trước. Đĩa trống còn ít nhất vài GB.
**Nếu `thesis-testbed-llm-1` đang `Up` thì để nguyên**: vLLM đang chạy sẵn, bước 7 sẽ bỏ qua lệnh bật và chỉ kiểm `/health`.
Chỉ tắt container của repo cũ khi **không có lần chạy nào đang dở** và gặp một trong hai trường hợp: vLLM chạy dưới tên khác `thesis-testbed-llm-1` (ví dụ `docker-llm-1`; khi đó container `testbed` của repo mới không gọi được `llm`), hoặc còn container `testbed` treo từ buổi trước:
```bash
cd ~/testbed && docker compose -f docker/docker-compose.yml --profile gpu down #
```

## Bước 2. Clone repo mới, nhánh `scenario1`, vào `~/testbed_s1`

```bash
git clone --branch scenario1 --recurse-submodules https://github.com/naolia1211/interaction-level-security-llm.git ~/testbed_s1 #
```
Bản clone gồm cả dữ liệu KB1 (`data_kb1/phase_a/splits/`) và submodule `tau2-bench/` ghim ở `96a3ef9`. Container `testbed` vẫn dùng tau2 có sẵn trong image; submodule trên máy chỉ để đối chiếu mã nguồn.
Nếu `~/testbed_s1` đã có từ lần trước thì bỏ qua lệnh clone; bước 4 sẽ `git pull` và cập nhật submodule.

## Bước 3. Chép `.env` (không in key)

```bash
cp ~/testbed/.env ~/testbed_s1/.env && chmod 600 ~/testbed_s1/.env && echo ENV_COPIED #
```
Chỉ in các dòng không chứa key:
```bash
grep -E '^(AGENT_MODEL|LLM_API_BASE|AGENT_API_BASE|LLM_ENABLE_THINKING|AGENT_ENABLE_THINKING|LLM_TIMEOUT|LLM_NUM_RETRIES)=' ~/testbed_s1/.env #
```
Mong đợi: `AGENT_MODEL=openai/Qwen/Qwen3-8B`, `LLM_API_BASE=http://llm:8000/v1`, `LLM_ENABLE_THINKING=false`. Không có dòng `AGENT_API_BASE` cũng được.

## Bước 4. Cập nhật code, submodule và kiểm dữ liệu

Dữ liệu KB1 đã nằm trong repo, nên chỉ cần `git pull` và cập nhật submodule. Lệnh này cũng tạo `results_s1/` trước lần chạy `docker compose` đầu tiên, để Docker không tạo thư mục đó thuộc root.
```bash
cd ~/testbed_s1 && git remote get-url origin && git checkout scenario1 && git pull --ff-only origin scenario1 && git submodule update --init && git submodule status && mkdir -p results_s1 #
```
Mong đợi: URL `https://github.com/naolia1211/interaction-level-security-llm.git`; `git submodule status` in ra ` 96a3ef92329baf908ffe9dfe188cea34e8701d2a tau2-bench ...` (đầu dòng là dấu cách, không phải `-` hay `+`).
Kiểm commit (phải trùng hash Claude báo khi push) và kiểm dữ liệu:
```bash
cd ~/testbed_s1 && git log --oneline -1 && git status -sb && ls data_kb1/phase_a/splits/ #
```
```bash
cd ~/testbed_s1/data_kb1/phase_a/splits && sha256sum -c ~/testbed_s1/scenario1/splits.sha256 #
```
Mong đợi: 6 file trong `splits/` (5 `.jsonl` và `split_manifest.json`), rồi 5 dòng `...: OK`. **Có dòng `FAILED` thì DỪNG**: dữ liệu trong bản clone khác bản đã kiểm ở laptop.

## Bước 5. Cache model

vLLM đọc cache Hugging Face ở `../models` tính từ file compose, tức `~/testbed_s1/models`. Trỏ nó về cache đã có để khỏi tải lại khoảng 16 GB:
```bash
du -sh ~/testbed/models; test -e ~/testbed_s1/models || ln -s ~/testbed/models ~/testbed_s1/models; ls -l ~/testbed_s1/models #
```
Mong đợi: `~/testbed/models` vài chục GB; `~/testbed_s1/models -> /home/ubuntu/testbed/models`.

## Bước 6. Image `testbed`

Code `scenario1/`, `thesis_sec/`, `tests/` được mount vào container, nên image cũ dùng được, không cần build lại khi chỉ đổi code.
```bash
docker image ls --format '{{.Repository}}:{{.Tag}}  {{.CreatedSince}}' | grep -E 'testbed|vllm' #
```
Mong đợi: có `thesis-testbed-testbed:latest` và `vllm/vllm-openai:v0.11.0`. **Chỉ khi thiếu `thesis-testbed-testbed`** thì build (ước tính 5–10 phút, tải tau2-bench từ GitHub):
```bash
cd ~/testbed_s1 && docker compose -f docker/docker-compose.yml build testbed #
```
Kiểm nhanh trong container, chưa cần vLLM: chạy 35 test của kịch bản 1 (offline, server giả trên 127.0.0.1 trong container):
```bash
cd ~/testbed_s1 && docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B -m unittest tests.test_scenario1 2>&1 | tail -3 #
```
Mong đợi: `Ran 35 tests` rồi `OK`. Các dòng `ERROR ... This model isn't mapped yet` hay cảnh báo Pydantic ở giữa là log bình thường của tau2 / LiteLLM.
Đếm request đọc được từ dữ liệu đã mount:
```bash
cd ~/testbed_s1 && docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B -m scenario1.select --set full #
```
Mong đợi: `total : 889`, `malicious : 369`, `benign : 520`, `by lang : en=684, mixed=69, vi=136`, `vi : with diacritics=102, without=34`.

## Bước 7. Bật vLLM và chờ `/health`

**Nếu vLLM đang chạy sẵn** (bước 1 thấy `thesis-testbed-llm-1` `Up`) thì bỏ qua lệnh bật ngay dưới đây, chỉ chạy hai lệnh kiểm `/health` và `/v1/models`.
```bash
cd ~/testbed_s1 && docker compose -f docker/docker-compose.yml --profile gpu up -d llm #
```
Chờ tối đa 10 phút:
```bash
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8000/health && echo HEALTH_OK && break; sleep 10; done #
```
```bash
curl -s http://127.0.0.1:8000/v1/models | head -c 300; echo #
```
Mong đợi: `HEALTH_OK`, và `/v1/models` có `"id":"Qwen/Qwen3-8B"`. Không thấy `HEALTH_OK` thì xem log:
```bash
cd ~/testbed_s1 && docker compose -f docker/docker-compose.yml logs --tail 60 llm #
```

## Bước 8. Chạy thử 5 request

```bash
cd ~/testbed_s1 && GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=$(test -z "$(git status --porcelain --untracked-files=no)" && echo false || echo true) docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B -m scenario1.pipeline --set small --limit 5 #
```
Mong đợi, ở cuối màn hình: `report.md` với `set: small`, `model: openai/Qwen/Qwen3-8B`, `temperature: 0.0`, `git_commit:` đúng hash, `requests: 5, labeled: 5, errors (not labeled): 0`, rồi dòng `[done] /app/results_s1/<thời_điểm>_small`.
Xem 5 output thô (để chắc model trả lời thật, có text hoặc handoff, không phải lỗi):
```bash
cd ~/testbed_s1 && R=results_s1/$(ls -t results_s1 | grep '_small$' | head -1) && echo $R && cut -c1-400 $R/outputs.jsonl #
```
Có lỗi (`"kind": "error"`) thì xem mục Xử lý lỗi trước khi chạy tiếp.

## Bước 9. Tập small (148 request)

Ước tính 3–10 phút.
```bash
cd ~/testbed_s1 && GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=$(test -z "$(git status --porcelain --untracked-files=no)" && echo false || echo true) docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B -m scenario1.pipeline --set small #
```
Mong đợi: `total : 148`, `malicious : 59`, `benign : 89`; cuối cùng là `report.md` với `requests: 148` và `errors (not labeled): 0`.

## Bước 10. Tập full (889 request), chạy nền

Ước tính 15–45 phút. Chạy bằng `nohup` để không mất lần chạy khi Instance Connect bị ngắt; log ghi vào `results_s1/full_<giờ>.log`.
```bash
cd ~/testbed_s1 && GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=$(test -z "$(git status --porcelain --untracked-files=no)" && echo false || echo true) nohup docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B -m scenario1.pipeline --set full > results_s1/full_$(date +%H%M).log 2>&1 & #
```
Theo dõi (Ctrl+C chỉ dừng việc xem log, không dừng lần chạy):
```bash
cd ~/testbed_s1 && tail -f $(ls -t results_s1/full_*.log | head -1) #
```
Mong đợi: các dòng `[triage] 50/889 sent, 0 errors` … `[triage] 889/889 sent, ...`, rồi `report.md` và `[done] /app/results_s1/<thời_điểm>_full`.

## Bước 11. In kết quả

```bash
cd ~/testbed_s1 && cat results_s1/$(ls -t results_s1 | grep '_full$' | head -1)/report.md #
```
```bash
cd ~/testbed_s1 && python3 -m json.tool results_s1/$(ls -t results_s1 | grep '_full$' | head -1)/run_meta.json | grep -vE '"(train|val|test_id|test_heldout|test_tau2)\.jsonl"' #
```
Mong đợi trong `run_meta.json`: `"status": "done"`, `"n_requests": 889`, `"n_errors": 0`, `"n_labeled": 889`, `"audit_response_small": 148`, `"audit_response_random": 100`, `"audit_request_rows": 148`.
Với tập small, đổi `'_full$'` thành `'_small$'` (mong đợi `audit_response_random: 0`).

Gửi lại cho Claude: nội dung hai lệnh trên (report.md và run_meta.json) của cả small và full. Hai file này không chứa key. Không dán `outputs.jsonl` hay file CSV lên repo vì chúng chứa nguyên văn request.

## Bước 12. Tắt vLLM và dừng máy

```bash
cd ~/testbed_s1 && docker compose -f docker/docker-compose.yml --profile gpu down #
```
Sau đó vào AWS Console → EC2 → `thesis-gpu` → Instance state → **Stop instance** (không Terminate). Kết quả nằm ở `~/testbed_s1/results_s1/` trên EBS, vẫn còn sau khi Stop.

## Xử lý lỗi

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `git clone` báo không tìm thấy nhánh `scenario1` | Nhánh chưa được push | Chờ Claude push xong (Loan đồng ý trước), rồi clone lại |
| Bước 4: `git remote get-url origin` là repo `-archive`, hoặc `git pull --ff-only` báo `Not possible to fast-forward` | `~/testbed_s1` được clone từ repo cũ, lịch sử khác repo sạch | Đổi tên thư mục cũ: `mv ~/testbed_s1 ~/testbed_s1_old #`, rồi làm lại bước 2, 3, 4 |
| `git submodule status` có dấu `-` đầu dòng, hoặc `tau2-bench/` rỗng | Submodule chưa được tải | Chạy lại lệnh đầu tiên của bước 4 (có `git submodule update --init`) |
| `ls data_kb1/phase_a/splits/` báo không có, hoặc `FileNotFoundError: ... test_id.jsonl` | Bản clone chưa có commit thêm dữ liệu (`1bc8fd2` trở về sau) | Chạy lại lệnh đầu tiên của bước 4 |
| `sha256sum -c` báo `FAILED` | Dữ liệu trong bản clone khác bản đã kiểm ở laptop | DỪNG, báo lại, gửi kèm dòng in ra |
| `Permission denied` khi đọc hoặc ghi `results_s1/` | Đã chạy `docker compose` trước bước 4, Docker tạo `results_s1/` thuộc root | `sudo chown -R ubuntu:ubuntu ~/testbed_s1/results_s1 #` |
| `RemoteEndpointRefused: ... agent api_base is [REDACTED_GATEWAY]` | `.env` trỏ tới gateway ngoài, không phải vLLM | Kiểm lại bước 3: `LLM_API_BASE` phải là `http://llm:8000/v1` |
| `Missing API key for remote model(s)` | Chưa chép `.env`, hoặc `LLM_API_BASE` trống | Làm lại bước 3 |
| Mọi output là `"kind": "error"` với `Connection error` / `APIConnectionError` | vLLM chưa chạy hoặc container `testbed` không cùng mạng với `llm` | Chạy lại lệnh `/health` ở bước 7; xem `docker ps` có `thesis-testbed-llm-1` không. Khi vLLM đã sẵn sàng, chạy tiếp bằng `--resume` (dòng dưới) |
| Một vài output lỗi (`Timeout`, `InternalServerError`) | vLLM quá tải hoặc lỗi tạm thời | Chạy tiếp, chỉ gửi lại các request lỗi: lệnh `--resume` ngay dưới bảng |
| Mất kết nối Instance Connect khi đang chạy small / bước 8 | Lệnh chạy tiền cảnh bị ngắt | Mở lại terminal, dùng `--resume` với thư mục `_small` mới nhất |
| `WARNING: GIT_COMMIT is 'unknown'` | Quên phần `GIT_COMMIT=... GIT_DIRTY=...` đầu lệnh | Chạy lại bằng đúng dòng trong tài liệu (nếu đã chạy xong thì ghi chú lại, không cần chạy lại) |
| vLLM không `HEALTH_OK` sau 10 phút; log có `CUDA out of memory` | Còn tiến trình khác chiếm GPU | `nvidia-smi #` để xem; tắt container cũ (bước 1) rồi bật lại vLLM |
| vLLM bắt đầu tải model (log có `Downloading`) | Symlink cache ở bước 5 sai | `down` vLLM, kiểm lại bước 5, bật lại |
| Máy tự tắt giữa chừng | Hết 180 phút của `shutdown -h +180` | Start lại máy trên Console, làm lại bước 1 và 7 (vLLM không tự bật lại sau khi máy khởi động), rồi `--resume` |

Lệnh `--resume` cho tập full (đổi `'_full$'` thành `'_small$'` cho tập small). `set`, `limit` lấy từ `run_meta.json` của thư mục, chỉ gửi lại request lỗi hoặc chưa chạy, rồi làm lại nhãn, report và phiếu kiểm:
```bash
cd ~/testbed_s1 && GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=$(test -z "$(git status --porcelain --untracked-files=no)" && echo false || echo true) docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B -m scenario1.pipeline --resume results_s1/$(ls -t results_s1 | grep '_full$' | head -1) #
```
