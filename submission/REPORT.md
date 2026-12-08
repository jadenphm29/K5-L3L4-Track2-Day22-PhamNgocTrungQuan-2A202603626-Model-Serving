# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phạm Ngọc Trung Quân · Máy: Intel Core i7-11800H @ 2.30GHz, 15 GiB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, Vulkan) · Engine + phiên bản: llama.cpp b13077 (`1.1.1-dev`, commit `9b2d8001a`, `llama-server` / `llama-bench` / `llama-perplexity`)
Model: Qwen3-0.6B (tier `smoke` với đủ `BF16`, `Q8_0`, `Q4_K_M`; đề bài dùng `Qwen3-8B`) · Ngày đo: 09/12/2026

## Khuyến nghị

Dùng `llama-server` (backend Vulkan trên RTX 3050) với **`Qwen3-0.6B-BF16`** (`Qwen3-0.6B-BF16.gguf`), `-np 1` (`-c 4096`), và bố cục prompt A đặt khối system + 18 tool cố định ở đầu. Dưới SLO đã ghi trước (`TTFT p95 ≤ 2 s`, `ITL ≤ 100 ms`), cấu hình `-np 1` đạt knee **2.8** req/s (cao hơn `-np 2`: 2.3 req/s và `-np 4`: 1.8 req/s) với goodput đạt `2.310` req/s tại knee (cao nhất `2.312` req/s) và ITL trung vị ~11 ms. `Qwen3-0.6B-BF16` là bản duy nhất **qua** gate đã đăng ký trước (`Q4_K_M` trượt cả hai cửa; `Q8_0` qua cửa 1 nhưng trượt cửa 3 vì tụt 2 câu = 6.7 điểm % > ngưỡng 5 điểm %).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-BF16 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.8 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức dùng trong `servekit/kv.py`: `bytes/token = 2 (K, V) × layers × kv_heads × head_dim × bytes_per_element` (chỉ nhận attention chuẩn GQA/MHA, từ chối model hybrid có `layer_types` khác `full_attention`, MLA có `kv_lora_rank`, hoặc sliding-window). Kết quả 5 config trong `data/configs/` ở `f16` (2 byte/phần tử):
- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (28 layers, 8 kv_heads, head_dim 128): **114.688** B/token (`112` KiB), tương ứng **448.0 MiB** ở `-c 4096` (`3584.0 MiB` ở 32k).
- `Qwen3-4B.json` và `Qwen3-8B.json` (36 layers, 8 kv_heads, head_dim 128): **147.456** B/token (`144` KiB), tương ứng **576.0 MiB** ở `-c 4096`.
- `Qwen3-14B.json` (40 layers, 8 kv_heads, head_dim 128): **163.840** B/token (`160` KiB), tương ứng **640.0 MiB** ở `-c 4096`.

Đối chiếu với `llama-server -v` trên `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096` (lấy dòng cấp phát thật, bỏ qua lượt dry fit `0.00 MiB`):
- `f16`: công thức **448.00 MiB**, server báo **448.0 MiB** (lệch **0.00 %**).
- `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`, 34/32 B/phần tử): công thức **238.00 MiB**, server báo **238.0 MiB** (lệch **0.00 %**).
- `q4_0` (`-ctk q4_0 -ctv q4_0 -fa on`, 18/32 B/phần tử): công thức **126.00 MiB**, server báo **126.0 MiB** (lệch **0.00 %**).

Hai bên khớp hoàn toàn (lệch 0 %) vì Qwen3 dùng GQA chuẩn trên toàn bộ các layer.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: bố cục B (đặt dòng giờ lên đầu) sẽ phá prefix cache khiến TTFT chậm hơn A rất nhiều (dự đoán ~10–25 lần), đồng thời kỳ vọng `--cache-reuse 256` có thể dời KV để cứu phần lớn chi phí của B.

Kết quả đo 20 lượt (`-np 1`, `Qwen3-0.6B-Q4_K_M.gguf`, đã chạy 1 lượt warm-up `-1` trước đó):
- `A·reuse 0`: TTFT trung vị **23.6 ms** (~24 ms), `prompt_n` trung vị **42.5**, `cache_n` trung vị **2990**.
- `B·reuse 0`: TTFT trung vị **573.5 ms** (~574 ms), `prompt_n` trung vị **3018.5**, `cache_n` trung vị **14**.
- `B·reuse 256`: TTFT trung vị **545.5 ms** (~546 ms), `prompt_n` trung vị **3018.5**, `cache_n` trung vị **14**.

Nhận xét: B chậm hơn A khoảng **24 lần** vì token giờ đổi ở đầu prompt làm prefix match dừng ngay tại token thứ 14 (`cache_n = 14`), buộc server tính lại ~3018 token mỗi lượt. Nửa sau dự đoán đã **sai**: `--cache-reuse 256` không cứu được B (`cache_n` vẫn là `14`, TTFT vẫn `546 ms`) vì vòng reuse chỉ bỏ qua được token thừa bên phía cache chứ không bỏ qua được token mới bên phía prompt. Ở thí nghiệm tuỳ chọn `--trim-demo` (cắt bỏ đoạn ghi chú ở đầu thay vì đổi một token), với `reuse 0` lượt mới chỉ khớp `cache_n = 3` (`prompt_n = 3000`, TTFT `563.5 ms`), còn với `reuse 256` lượt mới tái sử dụng được **`cache_n = 3002`** (`prompt_n = 1`, TTFT `291.1 ms`).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `2026-12-09T00:32:10`, trước thời điểm đo `2026-12-09T00:35:53`): `max_mean_kld <= 0.05`, `min_same_top_pct >= 90 %`, `max_vi_drop_pts <= 5` điểm % so với bản gốc 16-bit. Lý do: Trợ lý Vận hành cần giữ đúng số liệu (biển số, trọng lượng, giờ, trạng thái đơn hàng) nên không chấp nhận phân phối lệch nhiều hoặc tụt quá 1–2 câu trên 30 task tiếng Việt.

| Bản | GiB | tg128 (t/s) | pp512 (t/s) | mean KLD | same-top % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 230.0 ± 1.9 | 9088 ± 449 | 0.0575 | 85.25 | 16 (53.3 %, -20.0 pts) | trượt |
| Qwen3-0.6B-Q8_0 | 0.60 | 193.0 ± 1.2 | 9249 ± 555 | 0.0008 | 97.35 | 20 (66.7 %, -6.7 pts) | trượt |
| Qwen3-0.6B-BF16 | 1.12 | 123.9 ± 5.4 | 7952 ± 790 | 0.0000 | 100.00 | 22 (73.3 %, 0.0 pts) | qua |

Quant tăng tốc mạnh pha **decode** (`123.9 → 193.0 → 230.0` t/s, vì decode bị nghẽn bởi băng thông đọc trọng số từ VRAM), trong khi pha **prefill** (nghẽn tính toán) ít hưởng lợi từ việc giảm bit hơn và chênh giữa `Q8_0` (`9249`) với `Q4_K_M` (`9088`) nằm trong mức dao động của phép đo. `Q4_K_M` trượt cả cửa 1 lẫn cửa 3; `Q8_0` vượt cửa 1 rất sát `BF16` nhưng tụt 2 câu tiếng Việt (6.7 điểm % > 5 điểm %) nên vẫn trượt cửa 3. Để tôn trọng gate đã ghi trước, khuyến nghị chọn `Qwen3-0.6B-BF16`.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Thí nghiệm open-loop Poisson (`seed = 22`, `burstiness = 1.0`, `n = 20` request/mức, `n_predict = 32`, `ignore_eos = true`, shared prefix đã warm-up sẵn vào mọi slot nên `cache_n ≈ 2986`), SLO ghi trước: `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`. Các mức tải: `0.5, 0.8, 1.1, 1.4, 1.8, 2.3, 2.8, 3.4, 4.0` req/s trên `Qwen3-0.6B-BF16.gguf`.

Dự đoán trước khi đo: `-np 2` có thể đạt knee cao hơn `-np 1` nhờ gom batch ở pha decode. Thực tế trái dự đoán:
- **`-np 1`** (`-c 4096`): knee **2.8** req/s (`p95 TTFT = 1.19 s`, `goodput = 2.310` req/s; tại `3.4/s` p95 là `1.75 s` nhưng hàng chờ bắt đầu dài ra nên không tính làm knee; `4.0/s` vọt `2.60 s`), goodput cao nhất `2.312` req/s, ITL p50 ổn định ở `10.5–11.1 ms`.
- **`-np 2`** (`-c 8192`): knee **2.3** req/s (`p95 TTFT = 1.90 s`, `goodput = 1.829` req/s; tại `2.8/s` vượt SLO lên `2.41 s`), ITL p50 tăng lên `13.2–21.0 ms`.
- **`-np 4`** (`-c 16384`): knee **1.8** req/s (`p95 TTFT = 1.22 s`, `goodput = 1.616` req/s; tại `2.3/s` vượt SLO lên `2.13 s`), ITL p50 tăng vọt lên `21.6–40.1 ms`.

Thêm slot không cải thiện knee mà làm chậm nhịp sinh token (ITL p50 tăng từ `11 ms` → `14 ms` → `22–40 ms`; thời gian 1 request chạy một mình tăng từ `0.36 s` → `0.53 s` → `1.09 s`). Đặc biệt trên RTX 3050 (4096 MiB VRAM, ~3782 MiB trống), ở `-np 4` (`-c 16384` cần `1792 MiB` KV + `1147 MiB` trọng số `BF16` + compute buffer), `llama-server` auto-fit chỉ offload được `26/29` layer lên GPU và đẩy `192 MiB` KV cache sang CPU RAM, khiến hiệu năng tụt mạnh. Do đó `-np 1` là tối ưu nhất.

![Knee](../results/sweep.svg)

## Giới hạn

- Model đo là `Qwen3-0.6B` (nhỏ hơn `Qwen3-8B` của đề bài) vì máy có 15 GiB RAM (khả dụng ~3.7 GiB khi chạy desktop), GPU RTX 3050 chỉ có 4 GB VRAM và repo không kèm sẵn base logits `.kld` của `8B`; với `8B`, tỷ lệ chi phí prefill/decode và mức suy giảm quant (`Q8_0`/`Q4_K_M`) có thể khác hẳn.
- Mỗi mức rate chỉ bắn 20 request (`p95` là giá trị lớn thứ 19), nên đường `p95` còn chịu nhiễu chọn mẫu nhỏ.
- Tập KLD nhỏ (8 chunk × 512 token từ `kld_text.txt` tự sinh) và bộ 30 task tiếng Việt có bước nhảy `3.33 điểm %` cho mỗi câu — chỉ cần chênh 2 câu đã khiến `Q8_0` trượt ngưỡng 5 điểm %.
- Cửa 2 (needle-in-a-haystack ở context dài 16k/32k) chưa đo; sweep cũng chỉ đo với prefix cố định (`shared`) và `n_predict = 32` — nếu chạy `--prefix unique` hoặc sinh câu trả lời dài hơn, knee sẽ giảm đáng kể.
- Đo trên laptop đang chạy desktop/IDE nên VRAM trống thực tế chỉ còn ~3782 MiB (gây tràn 3 layer sang CPU ở `-np 4` với `BF16`).
