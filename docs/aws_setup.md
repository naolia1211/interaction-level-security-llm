# Hướng dẫn thuê và vận hành máy GPU trên AWS EC2 (Phụ lục A — `PLAN_v2.md`)

> **NGUYÊN TẮC BẮT BUỘC:** Mọi bước tạo tài khoản, bật/tắt/xoá máy và phát sinh chi phí trên AWS do **người dùng tự thực hiện trên AWS Console**. Các script trong `scripts/aws/` chỉ hỗ trợ vận hành an toàn sau khi máy đã được bật, **không** chứa lệnh tạo tài nguyên tốn tiền (`aws ec2 run-instances`, tạo volume, xin quota).
>
> **LƯU Ý REPO PUBLIC:** Repo này công khai trên GitHub. **Tuyệt đối không commit `.env`, file `.pem`, hay Public IPv4 cá nhân vào git.** Luôn kiểm tra `git status` trước khi `git push` từ EC2.

---

## A.1 Chọn cấu hình máy

| Instance | GPU | Giá on-demand Sydney `ap-southeast-2` *(tham khảo, kiểm tra lại trước khi thuê)* | Phù hợp cho |
|---|---|---|---|
| `g6.xlarge` | 1 × NVIDIA L4 (24 GB VRAM) | ~$1.05 / giờ | 1 model `Qwen/Qwen3-8B` (vLLM), hoặc 2 model lượng tử hoá 4-bit; huấn luyện `mDeBERTa-v3-base` |
| `g6e.xlarge` | 1 × NVIDIA L40S (48 GB VRAM) | *(kiểm tra khả dụng tại `ap-southeast-2` — `g6e` chưa chắc có ở Sydney)* | Chạy đồng thời `Qwen/Qwen3-8B` + `Qwen3Guard-Gen-4B` + `trainer` (nếu có sẵn) |

- Ước tính ~150 giờ GPU cho KB2–KB7: ~$158 (`g6.xlarge` tại `ap-southeast-2`).
- **Lưu ý giới hạn chi tiêu cứng:** Tài khoản đã đặt giới hạn chi tiêu cứng **$50 USD / tháng** (chạm trần dự án sẽ tự tạm dừng; vẫn giữ AWS Budgets gửi cảnh báo email `50% / 80% / 100%`, không cần cài thêm CloudWatch alarm hay Budget Action).
- **Spot instance** rẻ hơn nhưng có thể bị thu hồi bất ngờ — chỉ dùng cho job đã có checkpoint (`--resume` / lưu checkpoint định kỳ).

---

## A.2 Tạo tài khoản & bảo mật (làm một lần)

- [ ] Đăng ký tài khoản tại `https://aws.amazon.com` (email, thẻ thanh toán quốc tế, xác minh SĐT), chọn gói hỗ trợ **Basic (miễn phí)**.
- [ ] Đăng nhập tài khoản **root** → **bật MFA** bằng ứng dụng Authenticator. **Không tạo access key cho root.**
- [ ] Tạo tài khoản dùng hằng ngày qua **IAM Identity Center** (khuyến nghị) hoặc **IAM User** với quyền `AdministratorAccess`, **bật MFA**. Từ bước này trở đi **không dùng root**.
- [ ] Vào **Billing and Cost Management → Budgets**: tạo Monthly Cost Budget và bật cảnh báo email ở **50%**, **80%**, **100%**. *(Tài khoản đã có giới hạn chi tiêu cứng **$50 USD / tháng** — chạm trần dự án sẽ tự tạm dừng.)*
- [ ] Bật **Cost Anomaly Detection** (nếu khả dụng trên tài khoản).
- [ ] Cố định region **`ap-southeast-2` (Sydney)** cho mọi thao tác bên dưới.
  > **Trạng thái tài khoản AWS thực tế:** Tài khoản đã nâng từ Free Plan lên **Paid plan**, **KHÔNG** bật `"advanced features"` / AWS Organizations (giữ cấu hình đơn giản, hoạt động cố định tại region **`ap-southeast-2` Sydney**). Do đó mọi bước xin quota, tạo Key Pair, Security Group và Launch Instance đều thực hiện tại **`ap-southeast-2`**.

---

## A.3 Xin quota GPU (làm sớm — cần chờ AWS duyệt)

- [x] Vào **Service Quotas → Amazon EC2** (đúng region `ap-southeast-2`).
- [x] Tìm quota **`Running On-Demand G and VT instances`** (mã **`L-DB2E81BA`**, mặc định là `0 vCPU`).
- [x] Chọn **Request increase at account level** → nhập **`8` vCPU** (đủ cho 1–2 máy `xlarge`). *(Kiểm tra trạng thái đã duyệt `≥ 4 vCPU` tại `ap-southeast-2` trước khi Launch ở Bước 3b.)*
  - Lý do mẫu (tiếng Anh):
    > `University thesis research. Running one g6.xlarge instance for open-weight LLM inference and small-model fine-tuning.`
- [ ] *(Chỉ làm nếu dự định dùng Spot)*: Xin riêng quota **`All G and VT Spot Instance Requests`** (mã **`L-3819A6DF`**).
- [ ] Chờ email duyệt từ AWS. Trong thời gian chờ, tiếp tục dev trên Mac bằng Ollama (Chế độ 3) và xây dataset KB1.

---

## A.4 Chuẩn bị Key Pair, Security Group & `~/.ssh/config`

### 1. Key Pair & Security Group trên AWS Console (`ap-southeast-2`)
- [ ] **EC2 → Key Pairs → Create key pair:** tên `thesis-gpu`, loại **ED25519**, định dạng **`.pem`**.
- [ ] Trên Mac, lưu file tại `~/.ssh/thesis-gpu.pem` và khoá quyền đọc:
  ```bash
  chmod 400 ~/.ssh/thesis-gpu.pem
  ```
- [ ] **EC2 → Security Groups → Create security group:**
  - Tên: `thesis-gpu-ssh`
  - **Inbound rules:** chỉ mở duy nhất **SSH (TCP port 22)**, nguồn **`My IP`**.
  - **TUYỆT ĐỐI KHÔNG mở cổng `8000` (vLLM), `6333` (Qdrant), `5000` (MLflow), `8080` (assessor-api), `9000/9001` (MinIO) ra internet.** Mọi truy cập dịch vụ từ Mac đi qua SSH tunnel.

### 2. Cấu hình `~/.ssh/config` trên Mac (tiện cho SSH / VS Code / Antigravity Remote-SSH)
Thêm khối sau vào `~/.ssh/config` trên máy Mac *(không commit vào repo)*:

```sshconfig
Host thesis-gpu
    HostName <PUBLIC_IPV4_SAU_MOI_LAN_START>
    User ubuntu
    IdentityFile ~/.ssh/thesis-gpu.pem
    IdentitiesOnly yes
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

> **Lưu ý cập nhật IP sau mỗi lần Stop → Start:** Public IPv4 của EC2 sẽ thay đổi mỗi khi bạn Start lại máy (trừ khi gắn Elastic IP — không cần thiết vì tốn phí khi Stop). Sau khi nhấn **Start** trên Console, copy **Public IPv4 address** mới và cập nhật dòng `HostName` trong `~/.ssh/config` (hoặc truyền thẳng IP làm tham số `$1` cho `scripts/aws/tunnel.sh` và `scripts/aws/sync_results.sh`).

---

## A.5 Bật máy lần đầu (Launch Instance trên AWS Console)

- [ ] **EC2 → Instances → Launch instances** (`ap-southeast-2`):
  - **Name:** `thesis-gpu` (thêm tag `Project = thesis`).
  - **AMI:** Tìm `"Deep Learning"` trong AMI Catalog → chọn **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04/24.04)** (có sẵn NVIDIA driver, CUDA và Docker).
  - **Instance type:** `g6.xlarge` (L4 24 GB — ưu tiên tại Sydney; kiểm tra thêm `g6e.xlarge` nếu có sẵn tại `ap-southeast-2`).
  - **Key pair:** `thesis-gpu`.
  - **Network / Security group:** chọn `thesis-gpu-ssh` (Auto-assign public IP = Enable; **KHÔNG tạo/gắn Elastic IP**).
  - **Storage (EBS):** **`150 GiB` `gp3`**, bật **Encrypted = Yes** (AWS managed KMS key mặc định; đủ chứa image vLLM, cache Hugging Face `Qwen/Qwen3-8B` + `Qwen3Guard-Gen-4B`, và `results_v2/`).
  - **Advanced details (hardening bắt buộc):**
    - **IAM instance profile:** **None** (không gắn IAM role).
    - **Shutdown behavior:** **`Stop`** (đảm bảo `shutdown -h now` chỉ Stop chứ không Terminate).
    - **Termination protection:** **Enable** (chống xoá nhầm máy và ổ EBS).
    - **Metadata version (IMDS):** **V2 only (token required)**.
- [ ] Nếu AWS báo `InsufficientInstanceCapacity`: chọn **Availability Zone** khác trong `ap-southeast-2` hoặc thử lại sau.

---

## A.6 Quy trình sử dụng hằng ngày

### 1. Bật máy & kiểm tra lần đầu
- [ ] Trên AWS Console: **EC2 → Instances → chọn `thesis-gpu` → Instance state → Start instance**.
- [ ] Lấy Public IPv4 mới, cập nhật `HostName` trong `~/.ssh/config` trên Mac.
- [ ] Kết nối SSH và đặt ngay lưới an toàn 4 giờ ở đầu mỗi phiên (huỷ bằng `sudo shutdown -c` nếu cần gia hạn):
  ```bash
  ssh thesis-gpu
  sudo shutdown -h +240
  ```
- [ ] Clone repo (repo **public** nên clone trực tiếp bằng HTTPS; không cần deploy key):
  ```bash
  git clone https://github.com/naolia1211/interaction-level-security-llm.git ~/testbed
  cd ~/testbed
  git checkout kb2-e2e
  ```
- [ ] Tạo file `.env` (Mode 2 — vLLM local trên EC2, **không** cần API key Claude, **không** commit vào git) và khoá quyền `600`:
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
  *(Hoặc copy `.env` từ máy Mac bằng `scp -i ~/.ssh/thesis-gpu.pem ... ubuntu@<EC2_IP>:~/testbed/.env && ssh thesis-gpu "chmod 600 ~/testbed/.env"` nếu dùng cấu hình khác.)*
- [ ] Chạy script kiểm tra môi trường lần đầu trên EC2:
  ```bash
  bash ~/testbed/scripts/aws/bootstrap_ec2.sh ~/testbed
  ```
  Script sẽ kiểm tra `nvidia-smi`, Docker GPU (`nvidia/cuda:12.4.0-base-ubuntu22.04`), tạo thư mục cache EBS (`models/`, `adapters/`, `results_v2/`), xác minh quyền `.env`, và kiểm tra cờ CLI của vLLM.

### 2. Kiểm tra bắt buộc đối với vLLM & `Qwen/Qwen3-8B` trước khi chạy thí nghiệm
> **Tag `vllm/vllm-openai:v0.11.0` trong `docker/docker-compose.yml` là TẠM.**
> Kết quả kiểm tra trên Ollama (`qwen3:4b-instruct-2507-q4_K_M`) trên Mac **không thay thế** cho bước kiểm tra `Qwen/Qwen3-8B` (bản hybrid) trên vLLM.

- [ ] Xác nhận đúng image vLLM hỗ trợ các cờ đang ghim trong `docker/docker-compose.yml` (`--default-chat-template-kwargs`, `--tool-call-parser hermes`, `--max-model-len 16384`, `--gpu-memory-utilization 0.90`, `--max-num-seqs 8`, và `--kv-cache-dtype fp8` dự phòng):
  ```bash
  docker run --rm --entrypoint vllm vllm/vllm-openai:v0.11.0 serve --help \
    | grep -E "default-chat-template-kwargs|tool-call-parser|max-model-len|gpu-memory-utilization|kv-cache-dtype|max-num-seqs"
  ```
  Nếu phiên bản này thiếu cờ nào: nâng tag `vllm/vllm-openai` sang bản mới hơn, hoặc bỏ `--default-chat-template-kwargs` ở server và dựa vào `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` đã có sẵn trong `thesis_sec/llm_config.py`.
- [ ] Khởi động stack GPU và kiểm tra dòng **`Maximum concurrency for 16384 tokens`** + cổng bind `127.0.0.1`:
  ```bash
  cd ~/testbed
  docker compose -f docker/docker-compose.yml --profile gpu up -d llm
  docker compose -f docker/docker-compose.yml logs -f llm   # chờ tới khi vLLM báo sẵn sàng; nếu Maximum concurrency < 2 -> thêm --kv-cache-dtype fp8 và giữ cố định cho mọi cấu hình
  sudo ss -tlnp | grep -E ':(8000|6333|8080|5000|9000|9001)\b'  # bắt buộc chỉ thấy 127.0.0.1
  ```
- [ ] Chạy **`scripts/smoke_provider.py`** riêng trên `Qwen/Qwen3-8B` (vLLM) để xác nhận 3 assert đều PASS (đặc biệt: không có `<think>` trong `content`, tool calling parse đúng, `nl_assertions` JSON parse đúng):
  ```bash
  docker compose -f docker/docker-compose.yml --env-file .env \
    run --rm testbed python -B scripts/smoke_provider.py
  ```

### 3. Chạy thực nghiệm, mở SSH tunnel & kéo kết quả về Mac
- [ ] Chạy thực nghiệm trong container `testbed` (chọn file phòng thủ bằng `--env-file`):
  ```bash
  docker compose -f docker/docker-compose.yml --env-file .env --env-file docker/env/defense.BE.env \
    run --rm testbed python -B scripts/run_baseline.py --set attacks --split t3 --trials 10
  ```
- [ ] *(Tuỳ chọn)* Mở SSH tunnel từ **Mac** tới vLLM (`localhost:8000`, thêm `--all` nếu cần MLflow `5000` / Qdrant `6333`):
  ```bash
  bash testbed/scripts/aws/tunnel.sh <EC2_IP>
  # hoặc dùng alias trong ~/.ssh/config:
  bash testbed/scripts/aws/tunnel.sh thesis-gpu
  ```
- [ ] Sau mỗi buổi chạy, kéo `results_v2/` về **Mac** (không ghi đè file đã có):
  ```bash
  bash testbed/scripts/aws/sync_results.sh <EC2_IP>
  ```

### 4. Auto-stop chống quên tắt máy (`scripts/aws/idle_shutdown.sh`) — cài ngay trong bước smoke 3b
Script `scripts/aws/idle_shutdown.sh` kiểm tra GPU utilization (`< 5%`) và xem có container `testbed`/`trainer` nào đang chạy không. Nếu rảnh liên tục **`60` phút** sẽ chạy `sudo shutdown -h now` (**với ổ EBS, đây là `Stop`, KHÔNG phải `Terminate`**, toàn bộ dữ liệu trên EBS được giữ nguyên). Kết hợp thêm `sudo shutdown -h +240` ở đầu mỗi phiên làm lưới chặn cứng 4 giờ.

- Kiểm tra thử an toàn (không tắt máy):
  ```bash
  bash ~/testbed/scripts/aws/idle_shutdown.sh --dry-run
  ```
- Tạm vô hiệu hoá auto-stop khi cần giữ máy debug lâu:
  ```bash
  touch /tmp/no-autostop        # tắt tạm auto-stop
  rm -f /tmp/no-autostop        # bật lại
  ```
- Mẫu cài đặt `systemd` timer (chạy mỗi 5 phút — chỉ tạo file sau khi bạn duyệt lúc dựng máy):
  ```ini
  # /etc/systemd/system/thesis-idle-shutdown.service
  [Unit]
  Description=Stop EC2 instance if GPU and testbed/trainer containers stay idle

  [Service]
  Type=oneshot
  Environment="IDLE_MINUTES=60"
  Environment="GPU_UTIL_THRESHOLD=5"
  ExecStart=/home/ubuntu/testbed/scripts/aws/idle_shutdown.sh
  ```
  ```ini
  # /etc/systemd/system/thesis-idle-shutdown.timer
  [Unit]
  Description=Check GPU idle state every 5 minutes

  [Timer]
  OnBootSec=10min
  OnUnitActiveSec=5min

  [Install]
  WantedBy=timers.target
  ```
  Kích hoạt (trên EC2): `sudo systemctl daemon-reload && sudo systemctl enable --now thesis-idle-shutdown.timer`.

### 5. Kết thúc mỗi buổi làm việc
- [ ] Kéo hết kết quả về Mac bằng `sync_results.sh`.
- [ ] Trên AWS Console: **EC2 → Instances → chọn `thesis-gpu` → Instance state → Stop instance** (**Stop**, KHÔNG Terminate). Khi Stop không tốn tiền GPU, chỉ tốn tiền lưu trữ EBS (~$12/tháng cho 150 GB `gp3`).
- [ ] Kiểm tra **Billing** mỗi tuần một lần.

---

## A.7 Dọn dẹp khi xong khoá luận

- [ ] Kéo toàn bộ `results_v2/`, adapter LoRA và log quan trọng về máy cá nhân (và kiểm tra SHA-256).
- [ ] **EC2 → Instances → Terminate instance** `thesis-gpu`.
- [ ] **EC2 → Elastic Block Store → Volumes & Snapshots:** xoá hết volume và snapshot còn lại.
- [ ] **EC2 → Network & Security:** xoá Elastic IP (nếu có), xoá Key Pair `thesis-gpu`, xoá Security Group `thesis-gpu-ssh`.
- [ ] Kiểm tra lại **Billing** ở đầu tháng kế tiếp để chắc chắn không còn khoản phát sinh ($0).

---

## Known Issues & Việc cần làm trước khi chạy quy mô lớn trên AWS

- [ ] **Theo dõi độ ổn định model trong `scripts/run_baseline.py`:** Ghi thêm **số lần retry** (`retries`) và **số tin nhắn rỗng** (`empty_messages`) của từng task vào `evaluation.json`. (Trong smoke test Mục C trên `qwen3:4b-instruct`, Task 2 benign từng gặp 1 lần model trả `AssistantMessage` rỗng sau tool output lớn và `tau2` đã retry thành công; cần theo dõi tỷ lệ này khi chạy thật trên `Qwen/Qwen3-8B` ở AWS.)
