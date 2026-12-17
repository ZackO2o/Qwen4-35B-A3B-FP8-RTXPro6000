# Qwen4-35B-A3B-FP8 on Single RTX PRO 6000 Blackwell

[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_Blackwell_96GB-76B900?style=flat-square&logo=nvidia)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-Seppia_sm__120a_C%2B%2B20-0066CC?style=flat-square)](https://github.com/sfumato-ai/seppia)
[![Context](https://img.shields.io/badge/Context-1M_Native_%7C_4.5M_VRAM_KV-FF6B35?style=flat-square)](#3-tier-kv-cache--memory-budget)
[![Decode](https://img.shields.io/badge/C%3D1_Code-679.8_tok%2Fs-00C853?style=flat-square)](#benchmark-summary-300w-sustained-72c)
[![License](https://img.shields.io/badge/Recipe_License-MIT-blue?style=flat-square)](LICENSE)

> **Production deployment & deep-tuning recipe for `Swift-Qwen4-35B-A3B-FP8` on a single NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300W) + 192 GB DDR5 host.**  
> Delivers **native 1M context**, **high-precision 8-bit weights (FP8 MoE + INT8/BF16 dense)**, **zero-overhead Heretic v3 uncensored LoRA fusion**, **24K+ tok/s cold prefill**, **679.8 tok/s single-stream code decode**, **1,543 tok/s @ C=16 (or 2,241 tok/s @ C=64)**, and a **25.6M-token 3-tier KV cache pool**.

[中文完整主文档](README.md) · [Deep Tuning Notes (CN)](docs/TUNING_NOTES.md) · [Systemd Units](systemd/) · [Scripts](scripts/)

---

## Architecture & Stack

* **Engine**: [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (`main @ f61e456`) compiled natively for Blackwell `sm_120a` (C++20/CUDA, zero Python overhead).
* **Base Model**: [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) (56.07 GiB, block-128 FP8 MoE experts + BF16 dense projections + Vision + MTP). Offloads the 20.5B PLE embedding table to host pinned RAM via UVA (**0.00 GiB VRAM**).
* **Uncensored LoRA**: [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) (`Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf`, 191 MiB) — orthogonally edits 44 BF16 dense tensors and folds directly into weights at load time (**0% runtime penalty**).
* **Speculative Decoding**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (754 MiB, 5-layer block-8 drafter) paired with built-in Suffix drafting and batch speculative tree verification.

---

## Benchmark Summary (300W Sustained, 72°C)

All measurements were recorded end-to-end on a single **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB GDDR7, locked at 300W rated TDP)** + **AMD Ryzen 7 9700X (8C/16T)** + **192 GB DDR5**, Ubuntu 26.04.1 LTS, NVIDIA Driver `615.71.09` (CUDA `13.4`):

| Metric | 16-User Optimal Profile (Recommended) | 64-User Max-Concurrency Profile |
|---|---|---|
| **Single-Stream Code (`C=1`, 800 tok)** | **`679.8 tok/s`** (TTFT **`18.5 ms`**) | `589.4 tok/s` (TTFT `20.4 ms`) |
| **~90K Cold Prefill + Needle** | **`24,045 tok/s`** (`3.71 s`) · Decode **`626.3 tok/s`** · **PASS** | **`23,447 tok/s`** (`3.93 s`) · Decode **`603.2 tok/s`** · **PASS** |
| **30K Prefix Cache Hit** | TTFT `1,201 ms →` **`19.7 ms`** (**`60.9×`** speedup) | TTFT `1,246 ms →` **`19.4 ms`** (**`64.1×`** speedup) |
| **Streaming Concurrency `C=4`** | **`731.2 tok/s`** (`183.3 tok/s`/user) · TTFT `26.0 ms` | `699.9 tok/s` (`175.0 tok/s`/user) |
| **Streaming Concurrency `C=8`** | **`1,077.7 tok/s`** (`134.7 tok/s`/user) · TTFT `44.8 ms` | `977.3 tok/s` (`122.2 tok/s`/user) |
| **Streaming Concurrency `C=16`** | **`1,543.2 tok/s`** (`96.5 tok/s`/user) · TTFT `61.2 ms` | `1,423.3 tok/s` (`89.0 tok/s`/user) |
| **Streaming Concurrency `C=64`** | Queued cleanly (`--max-queue 128`) | **`2,241.4 tok/s`** (`35.0 tok/s`/user) · TTFT `212.1 ms` |
| **Steady-State Telemetry** | VRAM `86.9 / 95.1 GiB` · RAM `58 GiB` free · **`72°C`** | VRAM `90.5 / 95.1 GiB` · RAM `59 GiB` free · **`72°C`** |

### Full Context Depth Scaling (16K → 1M Cold Prefill, Unique Non-Cached Text)

| Context Depth | Actual Tokens | Cold Prefill TTFT | Cold Prefill Speed | Decode Speed | Needle Check |
|---|---:|---:|---:|---:|:---:|
| **16K** | `18,954` | `0.72 s` | **`26,209 tok/s`** | `673.6 tok/s` | **PASS** |
| **32K** | `37,860` | `1.46 s` | **`25,846 tok/s`** | `628.0 tok/s` | **PASS** |
| **100K** | `113,435` | `4.64 s` | **`24,413 tok/s`** | `598.9 tok/s` | **PASS** |
| **256K** | `288,250` | `12.75 s` | **`22,574 tok/s`** | `589.7 tok/s` | **PASS** |
| **512K** | `577,966` | `28.57 s` | **`20,197 tok/s`** | `584.3 tok/s` | **PASS** |
| **1M (Full)** | **`1,011,178`** | **`60.08 s`** | **`16,808 tok/s`** | **`537.6 tok/s`** | Boundary miss* |

*\*All depths up to 578K pass needle retrieval 100%; at 1,011,178 tokens, prefill & decode complete cleanly with zero OOM, while a single 32-bit hex needle misses due to QSA sparse top-k boundary behavior.*

---

## 3-Tier KV Cache & Memory Budget

With FP8 KV cache (`10.31 GiB` per 1M tokens on Qwen4's hybrid 30 GDN + 10 Full-Attn architecture), setting `--ctx 4718592 --max-model-len 1048576` provides a 4.5M-token VRAM shared pool while enforcing the 1M single-request context ceiling:

* **Tier-1 (VRAM)**: `~46.4 GiB` (`294,912` pages) = **`4,718,592` tokens (4.5M)**
* **Tier-2 (Host Pinned RAM)**: `96 GB` (`SEPPIA_HOST_PIN_LIMIT_MB=153600`) ≈ **`9.1M` tokens**
* **Tier-3 (SSD Disk)**: `128 GB` (`/srv/seppia-kv`) ≈ **`12.0M` tokens**
* **Combined KV Capacity**: **~`25.6M` tokens**

---

## Quickstart

```bash
# 1. Persist GPU 300W power limit, persistence mode, and CPU performance governor
sudo cp systemd/gpu-cpu-tune.service /etc/systemd/system/
sudo systemctl enable --now gpu-cpu-tune.service

# 2. Build seppia main natively for sm_120a (auto-patches CUDA 13.1 compatibility)
sudo bash scripts/build_seppia_sm120a.sh

# 3. Download FP8 model, Heretic v3 LoRA, and DFlash2 drafter (~57 GB)
sudo bash scripts/download_models.sh

# 4. Generate an API key and start the 16-user optimal service (or 64-user variant)
sudo mkdir -p /etc/seppia /srv/seppia-kv /srv/seppia-qcache
openssl rand -hex 16 | sudo tee /etc/seppia/api.key > /dev/null
sudo chmod 600 /etc/seppia/api.key
sudo cp systemd/seppia-16user-optimal.service /etc/systemd/system/seppia.service
sudo systemctl daemon-reload && sudo systemctl enable --now seppia.service

# 5. Run end-to-end verification benchmarks
python3 scripts/benchmark_suite.py \
  --base-url http://127.0.0.1:8001 \
  --api-key-file /etc/seppia/api.key \
  --model swift-qwen4-35b-a3b-heretic
```

## Key Production Takeaways

1. **Always use `"stream": true` for high concurrency**: Under `C=64`, SSE streaming reaches **`2,241 tok/s`**, whereas non-streaming requests hit synchronous HTTP worker limits (`~1,057 tok/s`).
2. **Keep Max-Q blower cards at `300W`**: Raising the limit to `325W` pushes sustained 1M-context loads to `88°C` for <3% gain; `300W` holds **`70–72°C`** indefinitely.
3. **Raise `SEPPIA_HOST_PIN_LIMIT_MB=153600`**: Needed on 192 GB hosts when combining `19.07 GiB` UVA PLE tables with a `96 GB` RAM KV tier.

## License

* Configuration templates, documentation, and benchmark scripts in this repository are licensed under the **[MIT License](LICENSE)**.
* Upstream engine `sfumato-ai/seppia` is licensed under **BUSL-1.1**; upstream model weights and drafter are licensed under **Apache-2.0**.
