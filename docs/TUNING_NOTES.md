# Deep Tuning Notes & Production Troubleshooting Guide

> **English** · [简体中文](TUNING_NOTES_ZH.md) · [Back to README](../README.md)

This document details the verified A/B experiments, low-level engine discoveries, and build/runtime troubleshooting steps encountered while tuning **`Swift-Qwen4-35B-A3B-FP8 + Heretic v3 LoRA + DFlash2 + Seppia (sm_120a)`** on a single **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300W) + 192 GB DDR5** server.

---

## 1. The 2× Concurrency Cliff: `"stream": true` vs `"stream": false`

During initial `C=64` concurrency testing, non-streaming synchronous HTTP requests (`"stream": false`) unexpectedly plateaued at `1,056.9 tok/s` with elevated queuing delays. Switching the exact same server instance to SSE streaming (`"stream": true`) immediately doubled aggregate throughput:

| Client Mode (`C=64`) | Aggregate Throughput | Per-User Speed | Root Cause |
| :--- | ---: | ---: | :--- |
| `"stream": false` (blocking sync) | `1,056.9 tok/s` | `16.5 tok/s` | Synchronous HTTP worker pool holds ~8 blocking requests concurrently, queuing remaining clients at the HTTP layer before GPU admission. |
| `"stream": true` (async SSE) | **`2,241.4 tok/s`** | **`35.0 tok/s`** | Event-driven streaming admits all 64 concurrent requests into continuous GPU batching in milliseconds (`queued_s = 0.000`). |

**Recommendation**: Always enable `"stream": true` in gateways, UIs (Open WebUI, Cursor, Continue, Dify), and SDK clients. Even for batch scripts that need a full response string, consume SSE chunks and concatenate them client-side.

---

## 2. Why `batch=16 + dense=int8` Beats `batch=64 + dense=fp8` for 16-User Teams

Two internal scheduler dynamics in `seppia` make right-sizing `--max-batch` and `--quant` decisive:

### 2.1 `batch_tree` Speculative Slot Cap
- With `--max-batch 64`, engine startup logs report: `batch_tree=ON (neural=16, suffix=16, total=32, verify_rows=128)`. Only the **first 16 active slots** receive neural DFlash2 speculation; slots beyond 16 fall back to suffix or standard decoding.
- Pre-allocating buffers for 64 slots (`verify_rows=128`) also adds per-step kernel overhead and consumes extra VRAM (`90.5 / 95.1 GiB` total).
- When real team concurrency is **≤ 16 users**, setting `--max-batch 16` gives **100% neural DFlash2 coverage + CUDA Graph acceleration** across every active slot — jumping `C=1` code decode from `589.4 tok/s` to **`679.8 tok/s`**, beating `batch=64` by **+8% to +10%** across `C=4/8/16`, and nearly doubling VRAM safety headroom (`8.1 GiB` free).

### 2.2 `dense=int8` vs `dense=fp8`
In `ukisai/Swift-Qwen4-35B-A3B-FP8`, all 256 routed MoE experts are already native block-128 FP8. `--quant dense=...` governs the **44 dense projection layers** (Attention / GDN + Shared Expert — the exact layers where Heretic v3 LoRA is folded):
- **`dense=int8,kv=fp8`**: Lower per-step latency on `sm_120a` Tensor Cores at small-to-medium batch sizes (`C=1..16`), delivering **`679.8 tok/s`** (`C=1`) and **`1,543.2 tok/s`** (`C=16`).
- **`dense=fp8,kv=fp8`**: Scales more evenly for large GEMMs at `C=32..64`, delivering **`2,241.4 tok/s`** at `C=64`.

### 2.3 `--prefill-chunk 16384` vs `8192`
Doubling `--prefill-chunk` from `8192` to `16384` increases GEMM arithmetic intensity, pushing ~90K cold prefill throughput to **`24,045 tok/s`** while keeping `C=16` average TTFT tightly controlled at **`61.2 ms`**.

---

## 3. Thermal & Power Curve on 2-Slot Blower Max-Q: `300W` vs `325W`

Although `nvidia-smi -pl 325` allows raising power above the rated 300W TDP on the RTX PRO 6000 Max-Q Workstation Edition, sustained 1M-context testing showed clear diminishing returns:

| Power Limit | ~100K Cold Prefill | Peak Temp (Sustained 1M Load) | Verdict |
| :--- | ---: | ---: | :--- |
| `325W` (unlocked) | `24.4K tok/s` | **`88°C`** (near thermal throttle wall, max blower noise) | `<3%` gain for `+16°C` heat — poor 24/7 margin |
| **`300W` (rated lock)** | **`24.0K tok/s`** | **`70–72°C`** (zero throttling, quiet & steady) | **Recommended**: `<3%` delta, **`-16°C`** cooler |

Pair `nvidia-smi -pl 300` with `nvidia-smi -pm 1` (Persistence Mode) and CPU `performance` governor to eliminate cold-start TTFT jitter and PCIe UVA PLE lookup stalls (see [`systemd/gpu-cpu-tune.service`](../systemd/gpu-cpu-tune.service)).

---

## 4. Building `seppia main (sm_120a)` on CUDA 13.1 Toolkits

When compiling `sfumato-ai/seppia` (`main @ f61e456`) with NVCC `13.1` on Linux, two Blackwell PTX compatibility issues occur and are automatically patched by [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh):

1. **`sm_120f` target failure**: `CMakeLists.txt` defaults to `120f-real` / `compute_120f,code=sm_120f` for CUDA `>= 12.9`. Replace `120f-real` → `120a-real` and `compute_120f,code=sm_120f` → `compute_120a,code=sm_120a`.
2. **`cvt.rn.bf16x2.e2m1x2` requires CUDA 13.2+**: `src/kernels/common/nvfp4_quant.cuh` enables `SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT`, which fails under NVCC `13.1`. Setting `#define SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT 0` cleanly activates the upstream `#elif SEPPIA_HAS_BLACKWELL_CVT` fallback for CUDA 12.8–13.1. Because our weights are native FP8 (not NVFP4), the hot path does not invoke E2M1 conversions (**zero performance loss**).
3. **`qsa_index_select: insufficient scratch` during wide Suffix speculation with large `--ctx` pools**:
   - **Symptom**: Under long-context tool-call / code-repetition workloads (`--ctx 4718592`), streams abort mid-generation with `qsa_select.cu:500: check failed ... qsa_index_select: insufficient scratch` even with `8+ GiB` VRAM free.
   - **Root Cause**: With Qwen4's `indexer_compress_ratio = 4`, a `4.5M` shared KV pool yields `1,179,648` QSA blocks (`4.50 MiB` scratch per verified token). When Suffix speculation drafts `> 16` tokens (`20..64` rows, `pos_dev != nullptr`), `qsa_run_prefill_slices` in `src/models/qwen4/forward.cpp` capped `sel_ws` at `72 MiB` (16 rows) via `qsa_select_ws_bytes`, yet skipped slicing because `pos_dev != nullptr`.
   - **Fix**: Allocate uncapped `qsa_index_select_scratch_bytes(sl.tokens, blocks_for_alloc)` when `pos_dev != nullptr` (and during `is_measuring()` when `tokens <= k_max_step_rows`), while keeping sliced `qsa_select_ws_bytes` intact for `16K` prefill. Verified across 3 consecutive `285K`-context runs triggering `wide_suffix` **135 times** (`954–1,033 tok/s`, **0 errors**, VRAM unchanged at `86.95 / 95.06 GiB`). Automatically applied by [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh).
4. **`Loop::admit_one` KV slot leak & 100% CPU worker livelock on tiered disk KV restore failure (Upstream PR [`sfumato-ai/seppia#351`](https://github.com/sfumato-ai/seppia/pull/351))**:
   - **Symptom**: After upgrading the `seppia` binary while retaining an existing `/srv/seppia-kv` disk cache, the first long-context request matching an older `.kv` file causes complete decode stall (`generated=0`, GPU `0%`, `decode_graph=N/A` after restart), while the engine worker thread (`Loop::worker_main`) burns **100% CPU** indefinitely and even `systemctl stop` times out waiting for SIGKILL.
   - **Root Cause**: Upgrading across commits changed Qwen4's per-page packed KV payload from `168,960 B/page` to `171,520 B/page` (`+2,560 B/page`) while keeping `layout_version=4` and the same `Fingerprint`. On prefix hit, `Loop::admit_one()` allocated a slot (`kv_pool_.admit_slot`) + restored pages (`initial_extra_pages`) **before** calling `ops_.restore_pages()`, with no RAII guard or `try/catch`. `HostRam::restore_chunked()` threw `dst bytes mismatch payload_bytes`; the uncaught exception unwound to `worker_main()`, leaking `slot_id` and its pages while leaving the request at `waiting_.front()`. Within ~16 ms, 16 retries leaked all `16/16` slots (`active_pages = 16 × 13,783 = 220,528` in GDB), after which `plan::can_admit()` permanently returned `false` and `worker_main()` spun at 100% CPU (`829M` `prefix_queries` in 2 hours).
   - **Fix**: (1) Added RAII `AdmitSlotGuard` in `src/engine/loop.cpp` to guarantee `release_slot` on any early throw; (2) wrapped `ops_.restore_pages()` in `try/catch` to evict the broken entry (`store_->remove` + `detach_tier_entry`) and transparently fall back to cold prefill; (3) accounted for `full_tokens.size()` in `admit_need_tokens` on `tier_hit` so `--kv-grow on` grows mapped pages before `admit_slot`. Submitted upstream as [`sfumato-ai/seppia#351`](https://github.com/sfumato-ai/seppia/pull/351) and auto-applied by [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh). **Operational rule**: always run `rm -f /srv/seppia-kv/*.kv` when upgrading the `seppia` binary.

---

## 5. 3-Tier KV Math & `SEPPIA_HOST_PIN_LIMIT_MB`

### Why `--ctx 4718592` with `--max-model-len 1048576`?
- `--ctx` sizes the **shared GPU KV page pool** across all concurrent requests. At `10.31 GiB` per 1M tokens (FP8 KV on Qwen4's 30 GDN + 10 Full-Attn hybrid), `4,718,592` tokens (`4.5M`, `294,912` pages) uses `~46.4 GiB`, leaving **`8.1 GiB`** free VRAM on a 96 GB GPU.
- `--max-model-len 1048576` enforces the model's native **1M single-request context ceiling** at the API boundary.

### Fixing `tier::HostRam` Pin Limit Rejection
Combining `19.07 GiB` UVA-pinned PLE tables with `--kv-host-budget 96gb` requires `~115 GiB` of pinned host RAM, exceeding Seppia's default 45% safety limit (`~82 GiB` on a 183 GiB usable host). Explicitly raise the limit in your `systemd` unit:

```ini
Environment=SEPPIA_HOST_PIN_LIMIT_MB=153600
LimitMEMLOCK=infinity
```

Under full load on a 192 GB DDR5 host, **`~58 GiB`** of free system RAM still remains available.

---

## 6. Avoiding HTTP 429 on Mirrors During Bulk Weight Downloads

Launching multi-connection `aria2c -x 16` directly against Hugging Face mirror `/resolve/main/` endpoints hits the redirect gateway 16× per file and triggers `HTTP 429`. [`scripts/download_models.sh`](../scripts/download_models.sh) avoids this cleanly by:

1. Issuing a single `HEAD` request (`allow_redirects=False`) per file to extract the pre-signed CDN `Location` URL;
2. Handing the resolved CDN URL to `aria2c -c -x 16 -s 16 --min-split-size=4M` for full-bandwidth resumable transfers with zero 429 errors.

---

## 7. Maximizing Prefix Cache Hits (`60.9×` Speedup)

Seppia's prefix cache matches on message/block checkpoints (`reuse=checkpoint`), dropping 30K-token TTFT from **`1,201 ms` to `19.7 ms`**. To hit consistently:

1. Place static instructions, tool schemas, codebase indexes, and reference documents at the start (`system` or early `messages`), without prepending volatile timestamps or per-request IDs.
2. Append follow-up turns strictly at the end of `messages` without mutating earlier messages.
3. Share identical system/repo prefixes across team members to reuse Tier-1 VRAM KV pages across sessions.
