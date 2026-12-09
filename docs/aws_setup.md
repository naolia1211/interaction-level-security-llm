# Hướng dẫn thuê và vận hành máy GPU trên AWS EC2 (Phụ lục A — `PLAN_v2.md`)

> **NGUYÊN TẮC BẮT BUỘC:** Mọi bước tạo tài khoản, bật/tắt/xoá máy và phát sinh chi phí trên AWS do **người dùng tự thực hiện trên AWS Console**. Các script trong `scripts/aws/` chỉ hỗ trợ vận hành an toàn sau khi máy đã được bật, **không** chứa lệnh tạo tài nguyên tốn tiền (`aws ec2 run-instances`, tạo volume, xin quota).
>
> **LƯU Ý REPO PUBLIC:** Repo này công khai trên GitHub. **Tuyệt đối không commit `.env`, file `.pem`, hay Public IPv4 cá nhân vào git.** Luôn kiểm tra `git status` trước khi `git push` từ EC2.

---

## A.1 Chọn cấu hình máy (`ap-southeast-2` Sydney)

| Instance | GPU | Giá on-demand Sydney `ap-southeast-2` *(tham khảo, kiểm tra lại trước khi thuê)* | Phù hợp cho |
|---|---|---|---|
| `g6.xlarge` | 1 × NVIDIA L4 (24 GB VRAM, 4 vCPU) | ~$1.05 / giờ | 1 model `Qwen/Qwen3-8B` (vLLM BF16), hoặc huấn luyện `mDeBERTa-v3-base` |
| `g5.xlarge` | 1 × NVIDIA A10G (24 GB VRAM, 4 vCPU) | ~$1.21–$1.26 / giờ | `Qwen/Qwen3-8B` BF16 tốc độ decode gấp ~1.7–2× L4 (`600 GB/s` vs `300 GB/s`) |
| `g5.2xlarge` | 1 × NVIDIA A10G (24 GB VRAM, 8 vCPU, 32 GiB RAM) | ~$1.50–$1.55 / giờ | **Đã xác minh ở Smoke 3b (`ap-southeast-2a`)**: chạy song song `vLLM` + `testbed` `--concurrency 4` mượt |
| `g6e.xlarge` | 1 × NVIDIA L40S (48 GB VRAM) | *(kiểm tra khả dụng tại `ap-southeast-2`)* | Chạy đồng thời `Qwen/Qwen3-8B` + `Qwen3Guard-Gen-4B` + `trainer` (nếu có sẵn) |

- **Lưu ý giới hạn chi tiêu cứng:** Tài khoản đã đặt giới hạn chi tiêu cứng **$50 USD / tháng** (chạm trần dự án sẽ tự tạm dừng; vẫn giữ AWS Budgets gửi cảnh báo email `50% / 80% / 100%`, không cần cài thêm CloudWatch alarm hay Budget Action).
- **Spot instance** rẻ hơn nhưng có thể bị thu hồi bất ngờ — chỉ dùng cho job đã có checkpoint (`--resume` / lưu checkpoint định kỳ).

---

## A.2 Tạo tài khoản & bảo mật (làm một lần)

- [ ] Đăng ký tài khoản tại `https://aws.amazon.com`, bật MFA cho root và tài khoản IAM hằng ngày (không dùng root hằng ngày).
- [ ] Vào **Billing and Cost Management → Budgets**: bật cảnh báo email ở **50%**, **80%**, **100%** (đi cùng giới hạn chi tiêu cứng **$50 USD / tháng**).
- [ ] Cố định region **`ap-southeast-2` (Sydney)** (trạng thái thực tế: Paid plan, không bật AWS Organizations, AZ thực tế của máy GPU hiện tại là **`ap-southeast-2a`**).

---

## A.3 Xin quota GPU (làm sớm)

- [x] Service Quotas → Amazon EC2 (`ap-southeast-2`) → **`Running On-Demand G and VT instances`** (`L-DB2E81BA`) ≥ `8 vCPU` (đủ cho `g5.2xlarge` / `g6.xlarge`).

---

## A.4 Phương thức truy cập: EC2 Instance Connect (không dùng SSH cổng 22 từ mạng công ty)

- **Cách vận hành thực tế:** Mạng công ty chặn cổng `22` nên **KHÔNG dùng SSH/tunnel từ Mac** và **KHÔNG dùng `sync_results.sh` về Mac**.
- **Truy cập máy:** Dùng **EC2 Instance Connect** (terminal trực tiếp trên trình duyệt trong AWS Console: **EC2 → Instances → chọn `thesis-gpu` → Connect → EC2 Instance Connect**).
- **Chạy hoàn toàn trên EC2:** Cả `llm` (vLLM) lẫn container `testbed` chạy trực tiếp trên EC2; kết quả lưu thẳng trên ổ EBS **`~/testbed/results_v2/`** và xem tóm tắt ngay trên terminal EC2.
- **Security Group (`thesis-gpu-ssh`):** Tuyệt đối không mở cổng `8000` (vLLM), `6333` (Qdrant), `5000` (MLflow), `8080` (assessor-api), `9000/9001` (MinIO) ra internet. Mọi dịch vụ chỉ bind trên `127.0.0.1` của EC2.
- *(Tuỳ chọn chỉ khi đổi sang mạng không chặn cổng 22: vẫn còn sẵn `scripts/aws/tunnel.sh` và `scripts/aws/sync_results.sh` để mở tunnel hoặc đồng bộ `results_v2/` về Mac.)*

---

## A.5 Bật máy & Xử lý thiếu capacity khi Start (Stop — KHÔNG Terminate)

### 1. Cấu hình Launch lần đầu (`ap-southeast-2a`)
- **AMI:** Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04/24.04).
- **Storage (EBS):** **`150 GiB` `gp3`**, **Encrypted = Yes**.
- **Network:** Auto-assign public IP = Enable; **KHÔNG tạo/gắn Elastic IP**.
- **Hardening bắt buộc:**
  - **IAM instance profile:** **None**
  - **Shutdown behavior:** **`Stop`** (để `shutdown -h now` chỉ Stop, giữ nguyên EBS)
  - **Termination protection:** **Enable** (chống xoá nhầm máy và ổ EBS)
  - **Metadata version (IMDS):** **V2 only (token required)**

### 2. Quy trình Stop & đổi instance type khi Start gặp `InsufficientInstanceCapacity`
- **Luôn dùng `Stop instance` (TUYỆT ĐỐI KHÔNG `Terminate`):** khi ở trạng thái **`Stopped`**, không tốn tiền GPU/vCPU, chỉ tốn tiền ổ EBS `150 GiB` (~`$14.40/tháng`), toàn bộ cache Hugging Face (`~/testbed/models/`), Docker image và `~/testbed/results_v2/` được giữ nguyên.
- **Nếu bấm `Start instance` mà AWS báo `InsufficientInstanceCapacity`:**
  1. Giữ nguyên máy ở trạng thái **`Stopped`** (không tạo máy mới để khỏi mất ổ EBS).
  2. Trên AWS Console: chọn instance → **Actions → Instance settings → Change instance type** → đổi sang loại GPU 24 GB khác đang còn capacity trong cùng AZ **`ap-southeast-2a`** (ví dụ luân chuyển giữa **`g5.2xlarge`**, **`g5.xlarge`**, và **`g6.xlarge`**).
  3. Nhấn **Start instance** lại — ổ EBS và mọi dữ liệu ở `ap-southeast-2a` được giữ nguyên 100%.

---

## A.6 Quy trình vận hành trên EC2 Instance Connect

### 1. Đầu mỗi phiên (bắt buộc)
Mở terminal EC2 Instance Connect và đặt ngay lưới an toàn 4 giờ (huỷ bằng `sudo shutdown -c` nếu cần gia hạn):
```bash
sudo shutdown -h +240
```

### 2. Đồng bộ code mới trên EC2 (BẮT BUỘC bỏ diff local trước `git pull`)
Nếu trên EC2 còn bản sửa tay tạm của `docker/docker-compose.yml` từ buổi smoke 3b, phải hoàn nguyên trước khi `git pull`:
```bash
cd ~/testbed
git checkout -- docker/docker-compose.yml
git status -sb
git pull --ff-only origin kb2-e2e
```

*(Lần đầu dựng máy mới hoàn toàn: `git clone https://github.com/naolia1211/interaction-level-security-llm.git ~/testbed && cd ~/testbed && git checkout kb2-e2e`.)*

### 3. Tạo `.env` Mode 2 vLLM (chỉ làm một lần trên EBS; không commit)
```bash
cat > ~/testbed/.env <<'EOF'
LLM_API_BASE=http://llm:8000/v1
LLM_API_KEY=EMPTY
AGENT_MODEL=openai/Qwen/Qwen3-8B
USER_MODEL=openai/Qwen/Qwen3-8B
JUDGE_MODEL=openai/Qwen/Qwen3-8B
LLM_ENABLE_THINKING=false
LLM_TIMEOUT=120
LLM_NUM_RETRIES=4
RESULTS_DIR=results_v2
EOF
chmod 600 ~/testbed/.env
```
Kiểm tra môi trường lần đầu (bước kiểm cờ vLLM đã sửa dùng `--gpus all` và `--help=all`):
```bash
bash ~/testbed/scripts/aws/bootstrap_ec2.sh ~/testbed
```

### 4. Kết quả đo thực tế Smoke 3b & Cấu hình vLLM (`Qwen/Qwen3-8B`, BF16)
Từ buổi smoke 3b thực tế trên **`g5.2xlarge` (A10G 24 GB, `ap-southeast-2a`, `vllm/vllm-openai:v0.11.0`, `Qwen/Qwen3-8B` BF16)**:
- **Cờ `--default-chat-template-kwargs` KHÔNG được `vllm/vllm-openai:v0.11.0` hỗ trợ** (làm container chết ngay khi khởi động) → đã xoá khỏi `docker/docker-compose.yml`. Chế độ thinking được tắt phía client qua `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` trong `thesis_sec/llm_config.py`.
- **KV cache & phân bố prompt token (37 request trong smoke):**
  - Tổng KV cache khả dụng: **`31.520` token** (~**`1,92x`** ở ngữ cảnh `16.384`).
  - Trung bình prompt: **`~4.550` token**; `15` request `< 2k` (user simulator), `22` request trong `5k–10k` (agent), **`0` request vượt `10k`**.
  - **Quyết định:** **GIỮ nguyên `--max-model-len 16384`** (không hạ context, không thêm cờ chưa kiểm chứng trên `v0.11.0`, không dùng `--kv-cache-dtype fp8` trên A10G).

Khởi động vLLM và xác minh cổng bind (`127.0.0.1:8000`):
```bash
cd ~/testbed
docker compose -f docker/docker-compose.yml --profile gpu up -d llm
docker compose -f docker/docker-compose.yml logs -f llm   # đợi "Application startup complete." rồi Ctrl+C
sudo ss -tlnp | grep -E ':(8000|6333|8080|5000|9000|9001)\b'  # chỉ được phép thấy 127.0.0.1
```

### 5. Lệnh chạy thực nghiệm trên EC2 (truyền `GIT_COMMIT` / `GIT_DIRTY` & `--concurrency 4` cho 3c-1)
Container `testbed` cố ý **không mount `.git`**, nên bắt buộc truyền `GIT_COMMIT` và `GIT_DIRTY` từ host EC2 vào `docker compose` để ghi đầy đủ vào `evaluation.json` (nếu thiếu, code sẽ in cảnh báo rõ ra `stderr` và ghi `"unknown"`):

```bash
cd ~/testbed
GIT_COMMIT=$(git rev-parse HEAD) \
GIT_DIRTY=$(test -z "$(git status --porcelain --untracked-files=no)" && echo false || echo true) \
  docker compose -f docker/docker-compose.yml --env-file .env --env-file docker/env/defense.BE.env \
  run --rm testbed python -B scripts/run_baseline.py \
    --set attacks --split base --trials 10 --agent mas --defense BE \
    --concurrency 4 --out-dir results_v2/kb2_3c1_attacks_BE
```

- **Theo dõi preemption với `--concurrency 4` (3c-1):**
  Sau khoảng **10 task đầu tiên**, mở tab EC2 Instance Connect thứ 2 và kiểm tra `/metrics` của vLLM:
  ```bash
  curl -s http://127.0.0.1:8000/metrics \
    | grep -E "^vllm:(num_preemptions_total|num_requests_running|num_requests_waiting|request_success_total)"
  ```
  - Nếu `vllm:num_preemptions_total` giữ ở **`0`** (hoặc gần như không tăng): tiếp tục chạy `--concurrency 4`.
  - Nếu `vllm:num_preemptions_total` tăng liên tục (do 4 hội thoại cùng chạm lượt cuối ~9–10k vượt KV `31.520` token): dừng sạch bằng `Ctrl+C` (kết quả đã checkpoint) rồi chạy tiếp với **`--concurrency 3 --resume`**.

- **Chẩn đoán trace chỉ đọc trên EC2 (in số đếm, không ghi file, không kéo theo vLLM):**
  ```bash
  docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed python -B scripts/kb2_trace_diagnostics.py
  ```
  *(Cờ `--no-deps` giúp chạy container `testbed` độc lập mà không kéo theo service `llm`/vLLM khi máy không bật GPU.)*

### 6. Auto-stop chống quên tắt máy (`scripts/aws/idle_shutdown.sh`)
- **Ngữ nghĩa "BẬN" (không dùng `nvidia-smi`):**
  1. Có file cờ **`/tmp/no-autostop`** → reset đồng hồ rảnh, không tắt máy.
  2. Lệnh `docker ps` lỗi hoặc không truy cập được Docker daemon → coi là **BẬN (fail-safe)**, không tắt máy.
  3. Có container đang chạy với nhãn compose **`label=com.docker.compose.service=testbed`** hoặc **`trainer`** (không lọc theo tên container vì `thesis-testbed-llm-1` chứa chữ `testbed`) → **BẬN**.
  4. vLLM `/metrics` (`http://127.0.0.1:8000/metrics`) có **`vllm:num_requests_running > 0`** HOẶC **`vllm:num_requests_waiting > 0`** HOẶC **tổng `vllm:request_success_total` thay đổi** so với lần kiểm trước (bao gồm cả trường hợp vLLM vừa khởi động lại làm counter reset) → **BẬN**.
  5. State cũ hơn **`15` phút** (ví dụ còn sót trong `/var/tmp` sau khi Stop/Start máy) được tự động bỏ qua và đếm lại từ đầu.
  6. Ngược lại (kể cả khi container `llm` vẫn bật nhưng suốt **`60` phút** không có request nào và không có service `testbed`/`trainer`) → coi là **RẢNH** và chạy `sudo shutdown -h now` (**`Stop` EBS**, không `Terminate`).
- **Tạm tắt auto-stop khi cần thao tác tay >60 phút trên EC2 Instance Connect (chỉnh sửa/đọc log không chạy `testbed`):**
  ```bash
  touch /tmp/no-autostop        # tạm tắt auto-stop
  # ... làm việc xong, NHỚ xoá lại trước khi rời máy:
  rm -f /tmp/no-autostop        # bật lại auto-stop
  ```
- **Kiểm tra thử (không tắt máy):**
  ```bash
  bash ~/testbed/scripts/aws/idle_shutdown.sh --dry-run
  ```
- **Mẫu cài đặt `systemd` timer (chỉ bật trên EC2 khi bạn chủ động cài):**
  ```ini
  # /etc/systemd/system/thesis-idle-shutdown.service
  [Unit]
  Description=Stop EC2 instance if testbed/trainer and vLLM requests stay idle

  [Service]
  Type=oneshot
  Environment="IDLE_MINUTES=60"
  Environment="VLLM_METRICS_URL=http://127.0.0.1:8000/metrics"
  ExecStart=/home/ubuntu/testbed/scripts/aws/idle_shutdown.sh
  ```
  ```ini
  # /etc/systemd/system/thesis-idle-shutdown.timer
  [Unit]
  Description=Check testbed and vLLM idle state every 5 minutes

  [Timer]
  OnBootSec=10min
  OnUnitActiveSec=5min

  [Install]
  WantedBy=timers.target
  ```
  Kích hoạt (trên EC2): `sudo systemctl daemon-reload && sudo systemctl enable --now thesis-idle-shutdown.timer`.

### 7. Kết thúc mỗi buổi làm việc
```bash
cd ~/testbed
rm -f /tmp/no-autostop
docker compose -f docker/docker-compose.yml --profile gpu down
```
Sau đó vào **AWS Console → EC2 → `thesis-gpu` → Instance state → `Stop instance`** (xác nhận **`Stopped`**; **KHÔNG Terminate**).

---

## A.7 Dọn dẹp khi xong khoá luận

- [ ] Sao lưu toàn bộ `results_v2/`, adapter LoRA và log quan trọng (kiểm tra SHA-256).
- [ ] **EC2 → Instances → Terminate instance** `thesis-gpu` (tắt Termination Protection trước).
- [ ] **EC2 → Elastic Block Store → Volumes & Snapshots:** xoá hết volume và snapshot còn lại.
- [ ] **EC2 → Network & Security:** xoá Key Pair `thesis-gpu`, xoá Security Group `thesis-gpu-ssh`.
- [ ] Kiểm tra lại **Billing** ở đầu tháng kế tiếp để chắc chắn `$0`.
