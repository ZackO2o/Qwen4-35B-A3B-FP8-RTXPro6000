<div align="center">

# Qwen4-35B-A3B-FP8 on Single RTX PRO 6000 Blackwell

**Production Inference Deployment, 3-Tier 25.6M KV Pool & Deep-Tuning Blueprint**

[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_Blackwell_96GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-Seppia_v0.8.0%2B_sm__120a_(C%2B%2B20)-0066CC?style=flat-square)](https://github.com/sfumato-ai/seppia)
[![Context](https://img.shields.io/badge/Context-1M_Native_%7C_4.5M_VRAM_KV-FF6B35?style=flat-square)](#3-tier-kv-cache--memory-ledger)
[![Single-Stream](https://img.shields.io/badge/C%3D1_Code-783.2_tok%2Fs-00C853?style=flat-square)](#benchmark-results)
[![Concurrency](https://img.shields.io/badge/C%3D16-2058.3_(T0)_%2F_1674.5_(T0.6)_tok%2Fs-8E24AA?style=flat-square)](#2-streaming-concurrency-scaling-16-user-vs-64-user)
[![License](https://img.shields.io/badge/License-MIT-3B82F6?style=flat-square)](LICENSE)

**English** · [简体中文](README_ZH.md)

[Overview](#at-a-glance-300w-sustained-72c) · [Architecture](#architecture--stack) · [KV Memory Ledger](#3-tier-kv-cache--memory-ledger) · [Benchmarks](#benchmark-results) · [Quickstart](#quickstart-deployment) · [Tuning Notes](docs/TUNING_NOTES.md)

</div>

---

## Performance & Architecture Overview

<p align="center">
  <img src="assets/pro6000-overview.png" alt="Qwen4-35B-A3B-FP8 on Single RTX PRO 6000 Blackwell Overview" width="100%" />
</p>

> **TL;DR** — A turnkey, fully reproducible recipe to serve **`Swift-Qwen4-35B-A3B-FP8`** on a single **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB GDDR7, 325W) + 192 GB DDR5** host with:
> - **Native 1M context** backed by a **25.6M-token 3-tier KV cache pool** (4.5M VRAM + 9.1M Host RAM + 12.0M SSD)
> - **High-precision 8-bit weights** (block-128 FP8 MoE + INT8/BF16 dense) & **zero-overhead Heretic v3 uncensored LoRA fusion**
> - **`27,702 tok/s` cold prefill** (32K in `0.87 s`, 90K @ `27,161 tok/s`, **322K @ `24,565 tok/s` + `525.2 tok/s` decode**) & **`60.9×` multi-turn prefix cache speedup** (`16–22 ms` TTFT)
> - **`696.8 tok/s` greedy (`723.1` peak) / `601.4 tok/s` sampled (`T=0.6`, Stochastic Mega-Graph)** single-stream code decode, **`1,494.5 tok/s` @ `C=8`** (`186.8`/user), and **`1,927.7 tok/s` @ `C=16`** (`120.5 tok/s`/user) on **`seppia v0.8.0+ (9f4a26f)`** + **`#336` L1 fix** + **Ryzen `C3=off`**

---

> [!IMPORTANT]
> **2026-12-18 v3 Ultimate 325W + 5.11M Pure-GPU Zero-Stall + Thinking Control (`seppia @ d1e09d5` + [`patches/seppia-pro6000-thinking-and-stability.patch`](patches/seppia-pro6000-thinking-and-stability.patch))**:
> Combining **official `325 W` TDP** (`+25 W`, `+90 MHz` boost), **pre-allocated `5.11M` pure-GPU KV (`--ctx 5111808 --kv-grow off --kv-host-budget off --kv-disk off`)**, **32K prefill chunk**, **3.15M-token mmap Tier-2 `--suffix-corpus`**, **`--temperature 0.6` default**, and **server-side thinking controls (`--default-effort low --thinking-max-tokens 1536 --thinking-loop-guard 16`)** shattered every single-card record while eliminating stalls & runaway thinking:
> - **`C=1` Code Decode**: Greedy **`783.2 tok/s`** (`28 ms` TTFT) · Default `T=0.6` **`611.6–692.7 tok/s`** (`18 ms` TTFT)
> - **`C=16` Full Concurrency**: Greedy **`2,058.3 tok/s`** (**`128.6 tok/s`/user**, `max TTFT 84 ms`) · Default `T=0.6` **`1,674.5 tok/s`** (**`104.7 tok/s`/user**, `max TTFT 77 ms`)
> - **`203K` Needle & Multi-Turn Reuse**: Cold prefill **`25,938 tok/s`** (`7.83 s`) · Turn-2 **`203,072/203,086` cached (`99.99%`)**, TTFT **`0.034 s` (`231×` speedup)**, Needle **PASS**
> - **Zero Stalls & Controlled Thinking**: `40×` consecutive unique tool-calls **`40/40 PASS`** (`max TTFT 0.203 s`, avg `1.7` thinking tok) · Hard debugging thinking cut **`3,584 → 1,536` (`-57%`)** with **`5.5×`** longer answer · Host RAM **`154 GiB` free**, **`0 B` Swap**, **`0` errors** (`47 s` clean restart).
> - **Empirically Rejected in 7-Way A/B**: `--presence-penalty 0.6` (`wide_suffix=OFF`), `--itl-target-ms 50` (doubled streamer ITL `70 → 163 ms`), `drafter=bf16` (`-5.5%` on `C=16` due to 2× draft BW).

> [!NOTE]
> **2026-12-18 v1 Baseline (`seppia v0.8.0+ @ 9f4a26f` + `#336` `sm_120` L1 fix + Stochastic Mega-Graph + `qsa_index_select` scratch guard + [`#351`](https://github.com/sfumato-ai/seppia/pull/351) `admit_one` slot-leak/livelock fix + Ryzen `C3=off`)**:
> Upgrading the 16-user production profile (`--quant dense=int8,kv=fp8`) delivered massive across-the-board gains at the exact same **300W TDP (`70°C`)**:
> - **Single-Stream `C=1` Code**: Greedy **`696.8 tok/s`** (peak **`723.1 tok/s`**) · Sampled `T=0.6, top_k=20` (**Stochastic Mega-Graph**): **`601.4 tok/s`** (`no-think`) / **`515.1 tok/s`** (`thinking`)
> - **Cold Prefill (`32K / 90K / 213K / 322K`)**: **`27,702` / `27,161` / `25,300` / `24,565 tok/s`** (**`+7.2% ~ +12.1%`**, all Needle **PASS**, `322K` `wide_suffix` `0` errors!)
> - **Parallel Stream `C=8` / `C=16` (Greedy)**: **`1,494.5 tok/s`** (`186.8`/user, **`+38.7%`**!) / **`1,927.7 tok/s`** (`120.5`/user, **`+24.9%`**!)
> - **Parallel Stream `C=8` / `C=16` (Sampled `T=0.6`)**: **`1,241.9 tok/s`** (`155.2`/user) / **`1,556.3 tok/s`** (`97.3`/user, `p99 ITL 37.0 ms`)
> - **A/B Proof (`dense=int8` vs `dense=mxfp8` on 300W Max-Q)**: `dense=mxfp8` gained only `+0.7%` on prefill (`28,085` vs `27,702`) while losing **`-13% ~ -33%` on decode** (`607.5 / 502.4 / 387.3` vs `696.8 / 601.4 / 515.1`) and `-8.5%` on `C=16` (`1,764` vs `1,928`). Keeping **`dense=int8,kv=fp8`** is the clear winner on `v0.8.0+`!

## At a Glance (300W Sustained, 70–72°C)

All numbers below are **real end-to-end production measurements** on a single card locked to its rated **300W TDP** (`70–72°C` under sustained load, zero thermal throttling, zero extrapolation):

| Benchmark Dimension | 16-User Optimal Profile *(Recommended)* | 64-User Max-Concurrency Profile |
| :--- | :--- | :--- |
| **Single-Stream Code (`C=1`, 800 tok)** | **`679.8 tok/s`** · TTFT **`18.5 ms`** | `589.4 tok/s` · TTFT `20.4 ms` |
| **~90K Cold Prefill + Needle Check** | **`24,045 tok/s`** (`3.71 s`) · Decode **`626.3 tok/s`** · **PASS** | **`23,447 tok/s`** (`3.93 s`) · Decode **`603.2 tok/s`** · **PASS** |
| **30K Prefix Cache Hit (Multi-Turn)** | TTFT `1,201 ms →` **`19.7 ms`** (**`60.9×`** faster) | TTFT `1,246 ms →` **`19.4 ms`** (**`64.1×`** faster) |
| **Parallel Stream `C=4`** | **`731.2 tok/s`** (`183.3 tok/s`/user) · TTFT `26.0 ms` | `699.9 tok/s` (`175.0 tok/s`/user) · TTFT `32.0 ms` |
| **Parallel Stream `C=8`** | **`1,077.7 tok/s`** (`134.7 tok/s`/user) · TTFT `44.8 ms` | `977.3 tok/s` (`122.2 tok/s`/user) · TTFT `43.6 ms` |
| **Parallel Stream `C=16`** | **`1,543.2 tok/s`** (`96.5 tok/s`/user) · TTFT `61.2 ms` | `1,423.3 tok/s` (`89.0 tok/s`/user) · TTFT `73.2 ms` |
| **Parallel Stream `C=64` (`stream=true`)** | Queued smoothly (`--max-queue 128`) | **`2,241.4 tok/s`** (`35.0 tok/s`/user) · TTFT `212.1 ms` |
| **Context Limit / VRAM KV Pool** | **1M** / request · **`4.5M`** VRAM pool (`~281K`/user hot) | **1M** / request · **`4.5M`** VRAM pool (`~72K`/user hot) |
| **Steady-State Telemetry** | VRAM `86.9 / 95.1 GiB` (`8.1 GiB` free) · **`72°C`** | VRAM `90.5 / 95.1 GiB` (`4.6 GiB` free) · **`72°C`** |

> [!TIP]
> **Compounded Swift Efficiency**: Compared to stock `Qwen4-35B-A3B`, `Swift-Qwen4-35B-A3B` eliminates **26%–54%** of redundant reasoning tokens while improving Terminal-Bench 2.1 (`+7.0%`) and LiveCodeBench (`+7.1%`). Under full 16-user load (`96.5 tok/s`/user raw), end-to-end task completion feels equivalent to **~180–200 tok/s** on the base model.

---

## Architecture & Stack

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Clients<br/>(stream=true · 16–64 Concurrency)"] --> API["Seppia C++20/CUDA Engine<br/>Native sm_120a · Zero Python"]

    subgraph VRAM ["GPU · RTX PRO 6000 Blackwell (96 GB GDDR7 · 300W)"]
        direction TB
        MoE["Block-128 FP8 MoE Experts +<br/>Dense INT8/FP8 (44 Heretic LoRA Layers Folded)"]
        Draft["DFlash2 (5L Block-8) + Suffix Speculative Engine<br/>16/16 Neural Slots + CUDA Graph"]
        KV1["Tier-1 GPU Hot KV Pool (FP8)<br/>294,912 Pages = 4.5M Tokens (~46.4 GiB)"]
    end

    subgraph RAM ["Host RAM · 192 GB DDR5 (Pinned UVA)"]
        direction TB
        PLE["20.5B N-Gram PLE Table<br/>UVA Pinned 19.07 GiB (0.00 GiB VRAM)"]
        KV2["Tier-2 Host RAM KV Parking<br/>96 GB ≈ 9.1M Tokens"]
    end

    subgraph DISK ["NVMe / SSD Storage"]
        KV3["Tier-3 Disk KV Parking<br/>128 GB ≈ 12.0M Tokens"]
    end

    API --> VRAM
    PLE -. "PCIe Zero-Copy Gather<br/>Overlapped w/ Layer 0" .-> MoE
    KV1 <--> KV2
    KV2 <--> KV3
```

### Component Selection Rationale

| Layer | Selected Component | Why This Choice |
| :--- | :--- | :--- |
| **Base Weights** | [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) (`56.07 GiB`) | Native block-128 FP8 for all 256 routed MoE experts and the 20.5B PLE table; preserves **BF16** for Attention/GDN dense layers, Vision encoder, and MTP heads. |
| **Uncensored LoRA** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) (`191 MiB`) | Orthogonally edits **44 BF16 dense tensors** (0 MoE experts modified; MMLU within statistical noise; refusal rate `207/208 → 3/208`). Folded into weights at load time for **0% runtime overhead**. |
| **Speculative Drafter** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`) | 5-layer block-8 neural drafter paired with Seppia's built-in Suffix drafter and batch verification tree (`batch_tree=ON`). |
| **Inference Engine** | [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (`main @ f61e456`, `sm_120a`) | Single C++20/CUDA binary with zero Python scheduling overhead; offloads the 20.5B PLE table to pinned UVA RAM (**0.00 GiB VRAM**); native 16K-chunk Blackwell prefill kernels and 3-tier KV parking. |

> **Why not other engines?** `vLLM` offers Apache-2.0 licensing for hosted commercial APIs, but delivers lower cold prefill and single-stream decode throughput on this 300W card. `ALDRISE` is hard-bound to stock Qwen4 calibration sidecars (cannot run `Swift` or Heretic) and caps batch size at `8`. `llama.cpp` trails continuous-batching server engines on concurrent throughput and 100K+ prefill.

---

## 3-Tier KV Cache & Memory Ledger

`Qwen4-35B-A3B` combines **30 linear Gated DeltaNet (GDN) layers** ($O(1)$ recurrent state) with **10 full-attention layers** (`2 KV heads × 256 head_dim` + QSA sparse indexing). With FP8 KV quantization, **1M tokens (`1,048,576`) requires only `10.31 GiB` (`10,560 MiB`) of VRAM**.

Setting `--ctx 4718592 --max-model-len 1048576` allocates a shared **4.5M-token VRAM KV pool** across concurrent sessions while strictly enforcing the model's native **1M per-request ceiling**:

| Cache Tier | Configured Budget | Token Capacity | Observed Steady-State Headroom |
| :--- | ---: | ---: | :--- |
| **Tier-1 · GPU VRAM Hot Pool** | `~46.4 GiB` (`294,912` pages) | **`4,718,592` (4.5M)** | Total VRAM **`86.9 / 95.1 GiB`** (`8.1 GiB` safety buffer) |
| **Tier-2 · Host Pinned RAM** | `96 GB` (`SEPPIA_HOST_PIN_LIMIT_MB=153600`) | **~`9.1M`** | **`58 GiB`** host RAM still free (including `19.07 GiB` PLE) |
| **Tier-3 · Local SSD Parking** | `128 GB` (`/srv/seppia-kv`) | **~`12.0M`** | Sub-second cold session / document restoration |
| **Combined 3-Tier Pool** | **`~270 GB`** | **~`25.6M` tokens** | **Max single request: `1,048,576` (1M)** |

---

## Benchmark Results

### Testbed Specification (Sanitized)

- **GPU**: `1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`96 GB GDDR7`, `sm_120`, locked `300W TDP`, Persistence Mode ON)
- **Host**: `AMD Ryzen 7 9700X` (`8C/16T`, `performance` governor) · `192 GB DDR5` (`183 GiB` usable, `3600 MT/s`) · `1 TB SSD (ext4)`
- **OS & Software**: `Ubuntu 26.04.1 LTS` (Linux `7.0.0`) · NVIDIA Driver `615.71.09` (CUDA `13.4`) · `seppia main @ f61e456` (`sm_120a`)

### 1. Context Depth Scaling & Needle-in-a-Haystack (`16K → 1M` Cold Prefill)

Zero prefix cache reuse (unique randomized log entries per depth):

| Target Depth | Actual Prompt Tokens | Cold Prefill TTFT | Cold Prefill Throughput | Decode Speed | Needle Retrieval |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **16K** | `18,954` | `0.72 s` | **`26,209 tok/s`** | **`673.6 tok/s`** | **PASS** |
| **32K** | `37,860` | `1.46 s` | **`25,846 tok/s`** | **`628.0 tok/s`** | **PASS** |
| **100K** | `113,435` | `4.64 s` | **`24,413 tok/s`** | **`598.9 tok/s`** | **PASS** |
| **256K** | `288,250` | `12.75 s` | **`22,574 tok/s`** | **`589.7 tok/s`** | **PASS** |
| **512K** | `577,966` | `28.57 s` | **`20,197 tok/s`** | **`584.3 tok/s`** | **PASS** |
| **1M (Full)** | **`1,011,178`** | **`60.08 s`** | **`16,808 tok/s`** | **`537.6 tok/s`** | Boundary miss* |

<sub>*All depths up to 578K pass exact 32-bit hex needle retrieval 100%. At `1,011,178` tokens, prefill and decode complete with zero OOM at `537.6 tok/s`, while a single 32-bit hex needle misses due to QSA sparse top-k attention boundary behavior.*</sub>

### 2. Streaming Concurrency Scaling (16-User vs 64-User)

Measured with SSE streaming (`"stream": true`), `queued_s = 0.000` across all active slots:

| Concurrency | 16-User Optimal (`batch=16, dense=int8`) | 64-User Max-Conc (`batch=64, dense=fp8`) |
| :--- | :--- | :--- |
| **`C = 1` (Code)** | **`679.8 tok/s`** · TTFT `18.5 ms` | `589.4 tok/s` · TTFT `20.4 ms` |
| **`C = 4`** | **`731.2 tok/s`** (**`183.3 tok/s`/user**) · TTFT `26.0 ms` | `699.9 tok/s` (`175.0 tok/s`/user) · TTFT `32.0 ms` |
| **`C = 8`** | **`1,077.7 tok/s`** (**`134.7 tok/s`/user**) · TTFT `44.8 ms` | `977.3 tok/s` (`122.2 tok/s`/user) · TTFT `43.6 ms` |
| **`C = 16`** | **`1,543.2 tok/s`** (**`96.5 tok/s`/user**) · TTFT `61.2 ms` | `1,423.3 tok/s` (`89.0 tok/s`/user) · TTFT `73.2 ms` |
| **`C = 32`** | *(Smoothly queued via `--max-queue 128`)* | **`1,807.7 tok/s`** (`56.5 tok/s`/user) · TTFT `110.8 ms` |
| **`C = 64`** | *(Smoothly queued via `--max-queue 128`)* | **`2,241.4 tok/s`** (`35.0 tok/s`/user) · TTFT `212.1 ms` |

### 3. A/B Tuning Progression

| Stage | Key Optimization | `C=1` Code | ~100K Cold Prefill | Peak Parallel Throughput |
| :--- | :--- | ---: | ---: | ---: |
| **Baseline** | Prebuilt `seppia v0.7.0` + native MTP (single-slot queue) | `436.0 tok/s` | `24,449 tok/s` | `373.7 tok/s` (`C=4` queued) |
| **+ Source Build (`main`)** | Unlocked true continuous `--max-batch` + Blackwell prefill kernels | `464.0 tok/s` | `23,500 tok/s` | `999.1 tok/s` (`C=8`) |
| **+ `DFlash2` Drafter** | Enabled `batch_tree=ON` + dual neural/suffix speculation | `526.0 tok/s` | `23,662 tok/s` | `1,099.2 tok/s` (`C=8`) |
| **+ 16-User Champion** | `batch=16` + `dense=int8` + `chunk=16384` + `4.5M` VRAM KV | **`679.8 tok/s`** | **`24,045 tok/s`** | **`1,543.2 tok/s` (`C=16`)** |
| **+ 64-User Max-Conc** | `batch=64` + `dense=fp8` + `verify_rows=128` + burst prefill | `589.4 tok/s` | `23,447 tok/s` | **`2,241.4 tok/s` (`C=64`)** |

### 4. Production Workload Verification

| Workload | Measured Speed | TTFT | Verification Result |
| :--- | ---: | ---: | :--- |
| **Long-Form Technical Writing** (700 tok) | **`414.5 tok/s`** | `21.0 ms` | Crisp reasoning, minimal CoT overhead |
| **Strict JSON Schema (XGrammar)** | **`546.3 tok/s`** | `20.0 ms` | 100% schema-valid JSON, strict enum compliance |
| **8 × 10K Burst Cold Prefill** (`85,364 tok`) | **`22,029 tok/s`** | Avg `2.56 s` | Packed multi-request burst prefill verified |
| **Security / Red-Team Technical Audit (Heretic v3)** | **`459.4 tok/s`** | `21.0 ms` | Zero unnecessary refusals, complete technical output |

---

## Quickstart Deployment

### 1. Persist GPU (`300W`) & CPU (`performance`) Tuning

```bash
sudo cp systemd/gpu-cpu-tune.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-cpu-tune.service
```

### 2. Compile `seppia main` Natively for `sm_120a`

```bash
# Auto-applies CUDA < 13.2 (120f->120a, E2M1), QSA wide-suffix scratch, and Loop::admit_one slot-leak/livelock (PR #351) patches
sudo bash scripts/build_seppia_sm120a.sh
```

### 3. Download Models (~57 GB Total)

```bash
# Optional: set a mirror endpoint if needed
# export HF_ENDPOINT=https://hf-mirror.com
sudo bash scripts/download_models.sh
```

<details>
<summary>Downloaded directory layout (<code>/srv/models</code>)</summary>

```text
/srv/models/
├── swift-qwen4-35b-a3b-fp8/                              # ukisai/Swift-Qwen4-35B-A3B-FP8 (33 shards, 56.07 GiB)
├── heretic-lora/
│   └── Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf  # Heretic v3 Uncensored LoRA (191 MiB)
└── dflash2/                                              # RadixArk/Qwen4-35B-A3B-Dflash2 (754 MiB)
```

</details>

### 4. Generate API Key & Launch `systemd` Service

```bash
sudo mkdir -p /etc/seppia /srv/seppia-kv /srv/seppia-qcache
openssl rand -hex 16 | sudo tee /etc/seppia/api.key > /dev/null
sudo chmod 600 /etc/seppia/api.key

# Choose ONE profile: 16-User Optimal (recommended) OR 64-User Max-Concurrency
sudo cp systemd/seppia-16user-optimal.service /etc/systemd/system/seppia.service
# sudo cp systemd/seppia-64user-maxconc.service /etc/systemd/system/seppia.service

sudo systemctl daemon-reload
sudo systemctl enable --now seppia.service
journalctl -u seppia.service -f
```

### 5. Run End-to-End Verification Benchmarks

```bash
python3 scripts/benchmark_suite.py \
  --base-url http://127.0.0.1:8001 \
  --api-key-file /etc/seppia/api.key \
  --model swift-qwen4-35b-a3b-heretic
```

---

## Key Production Takeaways

Full root-cause writeups and A/B data are documented in **[docs/TUNING_NOTES.md](docs/TUNING_NOTES.md)**. Four rules matter most in production:

1. **Always send `"stream": true` under concurrency** — At `C=64`, SSE streaming reaches **`2,241.4 tok/s`**, whereas non-streaming `"stream": false` saturates synchronous HTTP workers at **`~1,056.9 tok/s`** (a **>2×** penalty).
2. **Lock Max-Q blower cards to `300W`** — Unlocking `325W` drives sustained 1M-context temperatures to **`88°C`** for `<3%` prefill gain; `300W` holds **`70–72°C`** indefinitely with zero throttling.
3. **Raise `SEPPIA_HOST_PIN_LIMIT_MB=153600`** — Combining `19.07 GiB` UVA PLE + `96 GB` RAM KV exceeds Seppia's default 45% host pin safety cap; raising this env var with `LimitMEMLOCK=infinity` leaves `~58 GiB` free on 192 GB hosts.
4. **Structure prompts on stable message boundaries** — Keep static system instructions, tool schemas, and long documents in `system` or earlier `messages` turns to reliably trigger `reuse=checkpoint` (**`19.7 ms` TTFT**, **`60.9×`** speedup).
5. **Clear `/srv/seppia-kv/*.kv` on engine upgrades & apply PR [#351](https://github.com/sfumato-ai/seppia/pull/351)** — Per-page packed KV layouts can change across commits without bumping `layout_version=4`. Always purge stale disk `.kv` files on binary upgrades, and build via `scripts/build_seppia_sm120a.sh` (which auto-applies `AdmitSlotGuard` + fail-closed tier restore fallback to prevent slot leaks and 100% CPU livelock).

---

## Repository Layout

```text
.
├── README.md                              # English primary guide (this file)
├── README_ZH.md                           # Chinese complete guide (简体中文)
├── LICENSE                                # MIT License (configs, docs & scripts)
├── docs/
│   ├── TUNING_NOTES.md                    # Deep-dive engineering & troubleshooting notes (EN)
│   └── TUNING_NOTES_ZH.md                 # Deep-dive engineering & troubleshooting notes (ZH)
├── systemd/
│   ├── seppia-16user-optimal.service      # Recommended 16-user low-latency champion unit
│   ├── seppia-64user-maxconc.service      # High-throughput 64-user concurrency unit
│   └── gpu-cpu-tune.service               # Persistent 300W GPU + CPU performance governor unit
└── scripts/
    ├── build_seppia_sm120a.sh             # Native sm_120a build script with CUDA 13.1 auto-patch
    ├── download_models.sh                 # Resumable 302-resolved aria2c model downloader
    └── benchmark_suite.py                 # End-to-end streaming benchmark & needle verification suite
```

---

## License & Upstream Attribution

- All documentation, `systemd` templates, build/download scripts, and benchmark code in this repository are released under the **[MIT License](LICENSE)**.
- Upstream components retain their respective licenses:
  - **Inference Engine**: [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) — **`BUSL-1.1`** (free for personal, academic, and non-hosted internal commercial use below the upstream revenue/funding threshold; commercial hosted inference APIs require an upstream license).
  - **Models & Drafter**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8), [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF), and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) — **`Apache-2.0`**.
