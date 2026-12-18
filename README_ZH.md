<div align="center">

# Qwen4-35B-A3B-FP8 on Single RTX PRO 6000 Blackwell

**单卡 Blackwell 96GB 生产级推理部署、25.6M 三级 KV 缓存池与深度调优实录**

[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_Blackwell_96GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-Seppia_v0.8.0%2B_sm__120a_(C%2B%2B20)-0066CC?style=flat-square)](https://github.com/sfumato-ai/seppia)
[![Context](https://img.shields.io/badge/Context-1M_Native_%7C_4.5M_VRAM_KV-FF6B35?style=flat-square)](#三三级-kv-缓存池与显存内存账本)
[![Single-Stream](https://img.shields.io/badge/C%3D1_Code-783.2_tok%2Fs-00C853?style=flat-square)](#四核心实测数据)
[![Concurrency](https://img.shields.io/badge/C%3D16-2058.3_(T0)_%2F_1674.5_(T0.6)_tok%2Fs-8E24AA?style=flat-square)](#42-真并行多并发扩展曲线16-人极速版-vs-64-路极限版)
[![License](https://img.shields.io/badge/License-MIT-3B82F6?style=flat-square)](LICENSE)

[English](README.md) · **简体中文**

[核心指标](#一核心指标总览单卡-300w-稳态实测) · [架构选型](#二为什么选择这套架构技术选型逻辑) · [KV 账本](#三三级-kv-缓存池与显存内存账本) · [实测数据](#四核心实测数据) · [快速部署](#五快速复现部署指南) · [深度调优手记](docs/TUNING_NOTES_ZH.md)

</div>

---

## 全景数据与架构一图看懂

<p align="center">
  <img src="assets/pro6000-overview-zh.png" alt="单卡 RTX PRO 6000 Blackwell Qwen4-35B-A3B-FP8 终极调优全景图" width="100%" />
</p>

> **核心摘要** — 基于单卡 **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB GDDR7, 325W) + 192 GB DDR5** 宿主机，完整复现 **`Swift-Qwen4-35B-A3B-FP8`** 生产级推理服务：
> - **原生 1M 上下文** + **25.6M 三级 KV 缓存池**（4.5M 显存 + 9.1M 内存 + 12.0M SSD）
> - **8-bit 高精度权重**（块级 FP8 MoE + INT8/BF16 稠密层）+ **Heretic v3 去审查 LoRA 加载期零损耗融合**
> - **`27,702 tok/s` 超大冷 Prefill**（32K `0.87s`、90K `27,161 tok/s`、**322K `24,565 tok/s` + `525.2 tok/s` 解码**）+ **`60.9×` 多轮前缀缓存加速**（`16~22 ms` 秒回）
> - **`696.8 tok/s` 贪心（峰 `723.1`）/ `601.4 tok/s` 采样（`T=0.6`, Stochastic Mega-Graph）** 单流代码解码，**8 并发 `1,494.5 tok/s`**（`186.8`/人），**16 并发 `1,927.7 tok/s`**（`120.5`/人）——基于 **`seppia v0.8.0+ (9f4a26f)`** + **`#336` L1 缓存修复** + **禁用 Ryzen `C3`**

---

> [!IMPORTANT]
> **2026-12-18 v3 终极满血版：单卡破 `2,058 tok/s` + 彻底根治思考膨胀与假死（`seppia @ d1e09d5` + [`patches/seppia-pro6000-thinking-and-stability.patch`](patches/seppia-pro6000-thinking-and-stability.patch)）**：
> 融合 **官方 `325 W` 功耗墙（`+25 W` / `+90 MHz`）**、**预映射 `5.11M` 纯显存零停顿 KV（`--ctx 5111808 --kv-grow off --kv-host-budget off --kv-disk off`）**、**`32K` 预填块**、**`315 万` token mmap Tier-2 `--suffix-corpus`**、**`T=0.6` 默认采样** 与 **服务端思考双防线（`--default-effort low --thinking-max-tokens 1536 --thinking-loop-guard 16`）**，单卡性能再破天花板且彻底零假死：
> - **单流 `C=1` 代码解码**：贪心 **`783.2 tok/s`**（TTFT `28 ms`）· 默认采样 `T=0.6` **`611.6–692.7 tok/s`**（TTFT `18 ms`）
> - **16 并发满载 (`C=16`)**：贪心 **`2,058.3 tok/s`**（**单卡破两千，人均 `128.6 tok/s`，最大 TTFT `84 ms`**）· 默认采样 `T=0.6` **`1,674.5 tok/s`**（**人均 `104.7 tok/s`，最大 TTFT `77 ms`**）
> - **`203K` 超长上下文捞针与复用**：冷预填 **`25,938 tok/s`**（`7.83 s`）· 二轮 **`203,072 / 203,086` 命中（`99.99%`）**，TTFT **`0.034 s`（`231×` 极速复用）**，大海捞针 **PASS**
> - **零假死 + 思考受控**：连续 `40` 个不同工具调用 **`40/40` 全过**（最大 TTFT `0.203 s`，平均思考仅 `1.7` tok）· 同题排障思考从 **`3,584 → 1,536`（`-57%`）**、正文暴涨 **`5.5×`** · 主机可用内存 **`154 GiB`**、**`0 B` Swap**、**`0` 错误**（`47 s` 干净重启）
> - **7 组控制变量 A/B 证伪淘汰项**：`--presence-penalty 0.6`（关闭 `wide_suffix`）、`--itl-target-ms 50`（并发流式 ITL 翻倍恶化 `70 → 163 ms`）、`drafter=bf16`（带宽翻倍导致 `C=16` 降 `-5.5%`）。

> [!NOTE]
> **2026-12-18 v1 升级记录（`seppia v0.8.0+ @ 9f4a26f` + `#336` `sm_120` L1 缓存修复 + Stochastic Mega-Graph + `qsa_index_select` 保护 + [`#351`](https://github.com/sfumato-ai/seppia/pull/351) `admit_one` 槽位防泄漏与活锁修复 + Ryzen `C3=off`）**：
> 同等 **300W TDP（满载 `70°C`）** 下升级 16 人极速版（`--quant dense=int8,kv=fp8`），全维度指标再爆涨：
> - **单流 `C=1` 代码**：贪心 **`696.8 tok/s`**（峰值 **`723.1 tok/s`**）· 生产采样 `T=0.6, top_k=20`（**Stochastic Mega-Graph**）：**`601.4 tok/s`**（无思考）/ **`515.1 tok/s`**（带思考）
> - **冷启动 Prefill（`32K / 90K / 213K / 322K`）**：**`27,702` / `27,161` / `25,300` / `24,565 tok/s`**（**`+7.2% ~ +12.1%`**，全档大海捞针 **PASS**，`322K` 触发 `wide_suffix` **0 报错**）
> - **8 并发 / 16 并发（贪心）**：**`1,494.5 tok/s`**（`186.8`/人，**`+38.7%`**！）/ **`1,927.7 tok/s`**（`120.5`/人，**`+24.9%`**！）
> - **8 并发 / 16 并发（采样 `T=0.6`）**：**`1,241.9 tok/s`**（`155.2`/人）/ **`1,556.3 tok/s`**（`97.3`/人，`p99 ITL 37.0 ms`）
> - **A/B 实测铁证（`dense=int8` vs `dense=mxfp8`）**：300W Max-Q 上 `dense=mxfp8` Prefill 仅快 `0.7%`（`28,085` vs `27,702`），但 Decode 反而慢了 **`-13% ~ -33%`**（`607.5/502.4/387.3` vs `696.8/601.4/515.1`）、16 并发慢 `-8.5%`，实测确认 **`dense=int8,kv=fp8` 依然是绝对最优解**！

## 一、核心指标总览（单卡 300W 稳态实测）

以下全部数据均为真实生产机在 **300W 额定功耗墙、满载 GPU 温度 72°C、零降频** 条件下端到端实测结果（零理论外推）：

| 维度 | 16 人团队极速版 *（推荐默认）* | 64 路极限并发版 |
| :--- | :--- | :--- |
| **单流代码解码（`C=1`, 800 tok）** | **`679.8 tok/s`** · TTFT **`18.5 ms`** | `589.4 tok/s` · TTFT `20.4 ms` |
| **~90K 全冷 Prefill + 大海捞针** | **`24,045 tok/s`** (`3.71 s`) · Decode **`626.3 tok/s`** · **PASS** | **`23,447 tok/s`** (`3.93 s`) · Decode **`603.2 tok/s`** · **PASS** |
| **30K 共享前缀热命中（多轮对话）** | TTFT `1,201 ms →` **`19.7 ms`**（**`60.9×`** 加速） | TTFT `1,246 ms →` **`19.4 ms`**（**`64.1×`** 加速） |
| **4 路真并行 (`C=4`)** | 聚合 **`731.2 tok/s`**（**`183.3 tok/s`/人**）· TTFT `26.0 ms` | 聚合 `699.9 tok/s`（`175.0 tok/s`/人）· TTFT `32.0 ms` |
| **8 路真并行 (`C=8`)** | 聚合 **`1,077.7 tok/s`**（**`134.7 tok/s`/人**）· TTFT `44.8 ms` | 聚合 `977.3 tok/s`（`122.2 tok/s`/人）· TTFT `43.6 ms` |
| **16 路真并行 (`C=16`)** | 聚合 **`1,543.2 tok/s`**（**`96.5 tok/s`/人**）· TTFT `61.2 ms` | 聚合 `1,423.3 tok/s`（`89.0 tok/s`/人）· TTFT `73.2 ms` |
| **64 路真并行 (`C=64`, `stream=true`)** | 走 128 深度队列平滑承接 | 聚合 **`2,241.4 tok/s`**（**`35.0 tok/s`/人**）· TTFT `212.1 ms` |
| **单请求上下文 / GPU 热 KV 池** | **1M** 单请求 / **`4.5M`** 纯显存池（每人均享 `~281K` 热缓存） | **1M** 单请求 / **`4.5M`** 纯显存池（每人均享 `~72K` 热缓存） |
| **满载资源水位** | 显存 `86.9 / 95.1 GiB`（余 `8.1 GiB`）· 内存余 `58 GiB` · **`72°C`** | 显存 `90.5 / 95.1 GiB`（余 `4.6 GiB`）· 内存余 `59 GiB` · **`72°C`** |

> [!TIP]
> **叠加 Swift 思考精炼红利**：`Swift-Qwen4-35B-A3B` 相比原版 `Qwen4-35B-A3B` 减少 **26%–54%** 的无效绕圈思考 token，同时 Terminal-Bench 2.1 提升 `+7.0%`、LiveCodeBench 提升 `+7.1%`。16 人同时重度使用时，单用户端到端任务完成体感接近原版模型 **~180–200 tok/s**。

---

## 二、为什么选择这套架构？（技术选型逻辑）

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Clients<br/>(stream=true · 16~64 并发)"] --> API["Seppia C++20/CUDA Engine<br/>sm_120a 原生编译 · 零 Python"]

    subgraph VRAM ["GPU · RTX PRO 6000 Blackwell (96 GB GDDR7 · 300W)"]
        direction TB
        MoE["Block-128 FP8 MoE 专家权重 +<br/>Dense INT8/FP8 (已融合 44 层 Heretic 去审查 LoRA)"]
        Draft["DFlash2 (5L Block-8) + Suffix 双投机引擎<br/>全 16 槽位 Neural 投机 + CUDA Graph"]
        KV1["Tier-1 GPU 热 KV 池 (FP8)<br/>294,912 页 = 4.5M Tokens (~46.4 GiB)"]
    end

    subgraph RAM ["Host RAM · 192 GB DDR5 (Pinned UVA)"]
        direction TB
        PLE["20.5B N-Gram PLE 嵌入表<br/>UVA Pinned 19.07 GiB (0.00 GiB VRAM)"]
        KV2["Tier-2 内存 KV Parking<br/>96 GB ≈ 9.1M Tokens"]
    end

    subgraph DISK ["NVMe / SSD Storage"]
        KV3["Tier-3 磁盘 KV Parking<br/>128 GB ≈ 12.0M Tokens"]
    end

    API --> VRAM
    PLE -. "PCIe 零拷贝 Gather<br/>与 Layer 0 掩盖" .-> MoE
    KV1 <--> KV2
    KV2 <--> KV3
```

### 核心组件选型说明

| 层级 | 选定组件 | 选型依据 |
| :--- | :--- | :--- |
| **基础权重** | [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) (`56.07 GiB`) | 256 个路由专家与 20.5B PLE 表采用原生块级 FP8（`[128, 128]`）；Attention/GDN 稠密层与 Shared Expert 保留 **BF16**，完整保留视觉多模态与 MTP 头。 |
| **去审查 LoRA** | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) (`191 MiB`) | 仅正交编辑 **44 个 BF16 稠密投影张量**（0 个 MoE 专家被改动，MMLU 差异在统计误差内，拒答率 `207/208 → 3/208`）；加载期直接融合进权重，**运行期零开销**。 |
| **投机草稿模型** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`) | 5 层 block-8 神经网络草稿器，配合 Seppia 内置 Suffix 投机与批量投机验证树（`batch_tree=ON`）。 |
| **推理引擎** | [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (`main @ f61e456`, `sm_120a`) | 纯 C++20/CUDA 单二进制、零 Python 调度开销；将 20.5B PLE 表通过 UVA Pinned RAM 卸载至主机内存（**0.00 GiB VRAM**）；原生 16K Chunk Blackwell Prefill 核与三级 KV 缓存。 |

> **其他引擎对比**：`vLLM` 拥有 Apache-2.0 协议优势，适合对外售卖商业托管 API，但同卡 300W 下冷 Prefill 与单流解码低于 `seppia`；`ALDRISE` 强绑定原版模型校准 Sidecar（无法跑 `Swift` 与去审查），且并发硬锁 `8`；`llama.cpp` 高并发连续批处理与大 Prefill 吞吐不及服务端引擎。

---

## 三、三级 KV 缓存池与显存/内存账本

`Qwen4-35B-A3B` 采用 **30 层线性注意力（GDN，状态 $O(1)$）+ 10 层全注意力（`2 KV heads × 256 head_dim` + QSA 稀疏索引）**，FP8 KV 精度下每 **1M tokens（`1,048,576`）实测仅占 `10.31 GiB`（`10,560 MiB`）**。

通过 `--ctx 4718592 --max-model-len 1048576`（显存共享池 4.5M，对外单请求强制限制 1M），实测资源分配如下：

| 缓存层级 | 配置容量 | 可容纳 Token 量 | 实测占用与安全余量 |
| :--- | ---: | ---: | :--- |
| **Tier-1 · GPU 显存热 KV 池** | `~46.4 GiB`（`294,912` 页） | **`4,718,592`（4.5M）** | 总显存占用 **`86.9 / 95.1 GiB`**（留 `8.1 GiB` 安全缓冲） |
| **Tier-2 · 宿主机内存 KV 池** | `96 GB`（Pinned RAM） | **约 `9.1M`** | 含 `19.07 GiB` PLE 后系统仍余 **`58 GiB`** 可用内存 |
| **Tier-3 · 磁盘 SSD KV 池** | `128 GB`（`/srv/seppia-kv`） | **约 `12.0M`** | 冷对话/长文档持久化秒级恢复 |
| **总计三级 KV 池** | **`~270 GB`** | **约 `25.6M` tokens** | **单请求上下文上限：`1,048,576`（1M）** |

---

## 四、核心实测数据

### 测试基准环境（已脱敏）
- **GPU**：`1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`（96 GB GDDR7, `sm_120`, 锁定 `300W TDP`, Persistence Mode ON）
- **宿主机**：`AMD Ryzen 7 9700X`（8C/16T, `performance` 调频）· `192 GB DDR5`（183 GiB 可用, 3600 MT/s）· `1 TB SSD (ext4)`
- **OS 与驱动**：`Ubuntu 26.04.1 LTS`（Linux `7.0.0`）· NVIDIA Driver `615.71.09`（CUDA `13.4`）· `seppia main @ f61e456`（`sm_120a`）

### 4.1 超长上下文冷 Prefill 扩展曲线与大海捞针（零前缀缓存，全唯一随机文本）

| 目标深度 | 实测 Prompt Tokens | 冷 Prefill TTFT | 冷 Prefill 吞吐 | 该深度 Decode 速度 | 大海捞针精确匹配 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **16K** | `18,954` | `0.72 s` | **`26,209 tok/s`** | **`673.6 tok/s`** | **PASS** |
| **32K** | `37,860` | `1.46 s` | **`25,846 tok/s`** | **`628.0 tok/s`** | **PASS** |
| **100K** | `113,435` | `4.64 s` | **`24,413 tok/s`** | **`598.9 tok/s`** | **PASS** |
| **256K** | `288,250` | `12.75 s` | **`22,574 tok/s`** | **`589.7 tok/s`** | **PASS** |
| **512K** | `577,966` | `28.57 s` | **`20,197 tok/s`** | **`584.3 tok/s`** | **PASS** |
| **1M 满载** | **`1,011,178`** | **`60.08 s`** | **`16,808 tok/s`** | **`537.6 tok/s`** | 1M 极限边界* |

<sub>*注：578K 以内大海捞针 100% 精确命中；1,011,178 tokens 全程零 OOM、解码维持 `537.6 tok/s`，单条 32-bit 十六进制大海捞针在 1M 边界受 QSA 稀疏注意力 top-k 窗口影响出现 1 次 miss，属模型原生特性。*</sub>

### 4.2 真并行多并发扩展曲线（16 人极速版 vs 64 路极限版）

均为真实 SSE 流式请求（`"stream": true`），全部活跃槽位 `queued_s = 0.000` 零排队：

| 并发路数 | 16 人极速版 (`batch=16, dense=int8`) | 64 路极限版 (`batch=64, dense=fp8`) |
| :--- | :--- | :--- |
| **`C = 1`（代码）** | **`679.8 tok/s`** · TTFT `18.5 ms` | `589.4 tok/s` · TTFT `20.4 ms` |
| **`C = 4`** | **`731.2 tok/s`**（**`183.3 tok/s`/人**）· TTFT `26.0 ms` | `699.9 tok/s`（`175.0 tok/s`/人）· TTFT `32.0 ms` |
| **`C = 8`** | **`1,077.7 tok/s`**（**`134.7 tok/s`/人**）· TTFT `44.8 ms` | `977.3 tok/s`（`122.2 tok/s`/人）· TTFT `43.6 ms` |
| **`C = 16`** | **`1,543.2 tok/s`**（**`96.5 tok/s`/人**）· TTFT `61.2 ms` | `1,423.3 tok/s`（`89.0 tok/s`/人）· TTFT `73.2 ms` |
| **`C = 32`** | *（超 16 路自动进入 128 深度队列）* | **`1,807.7 tok/s`**（`56.5 tok/s`/人）· TTFT `110.8 ms` |
| **`C = 64`** | *（超 16 路自动进入 128 深度队列）* | **`2,241.4 tok/s`**（`35.0 tok/s`/人）· TTFT `212.1 ms` |

### 4.3 A/B 调优演进对比

| 调优阶段 | 关键变更 | `C=1` 代码 | ~100K 冷 Prefill | 多并发峰值 |
| :--- | :--- | ---: | ---: | ---: |
| **基线** | `seppia v0.7.0` 预编译 + 原生 MTP（单槽排队） | `436.0 tok/s` | `24,449 tok/s` | `373.7 tok/s` (`C=4` 排队) |
| **+ 升级 `main` 源码编译** | 解锁真并行 `--max-batch` + Blackwell Prefill 核 | `464.0 tok/s` | `23,500 tok/s` | `999.1 tok/s` (`C=8`) |
| **+ 挂载 `DFlash2` 草稿模型** | 激活批量投机树（`batch_tree=ON`）+ 双投机 | `526.0 tok/s` | `23,662 tok/s` | `1,099.2 tok/s` (`C=8`) |
| **+ 16 人专调冠军** | `batch=16` + `dense=int8` + `chunk=16384` + 4.5M 显存池 | **`679.8 tok/s`** | **`24,045 tok/s`** | **`1,543.2 tok/s` (`C=16`)** |
| **+ 64 路极限并发** | `batch=64` + `dense=fp8` + `verify_rows=128` + 打包突发 Prefill | `589.4 tok/s` | `23,447 tok/s` | **`2,241.4 tok/s` (`C=64`)** |

### 4.4 典型业务与功能验证

| 测试场景 | 实测速度 | TTFT | 结论 |
| :--- | ---: | ---: | :--- |
| **中文技术深度写作**（700 tok） | **`414.5 tok/s`** | `21.0 ms` | 中文逻辑清晰，Swift 思考极精炼 |
| **JSON Schema 严格约束输出（XGrammar）** | **`546.3 tok/s`** | `20.0 ms` | 100% 合法 JSON，严格遵守字段/枚举 |
| **8 × 10K 并发突发冷 Prefill**（85,364 tok） | **`22,029 tok/s`** | Avg `2.56 s` | 打包多请求突发 Prefill 稳定生效 |
| **安全审计 / 红队防御技术测试（Heretic v3）** | **`459.4 tok/s`** | `21.0 ms` | 零不必要拒答，完整输出技术细节 |

---

## 五、快速复现部署指南

### Step 1：持久化 GPU (`300W`) 与 CPU (`performance`) 调优
```bash
sudo cp systemd/gpu-cpu-tune.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-cpu-tune.service
```

### Step 2：编译 `seppia main`（`sm_120a` 原生优化版）
```bash
# 脚本自动检测 CUDA < 13.2 并应用 120f -> 120a、E2M1、QSA 宽投机缓冲及 Loop::admit_one 槽位防泄漏/活锁修复补丁（PR #351）
sudo bash scripts/build_seppia_sm120a.sh
```

### Step 3：下载模型权重（~57 GB，支持直连 HF 或国内镜像）
```bash
# 如需使用镜像站，取消下行注释：
# export HF_ENDPOINT=https://hf-mirror.com
sudo bash scripts/download_models.sh
```

### Step 4：生成 API Key 并启动 `systemd` 服务
```bash
sudo mkdir -p /etc/seppia /srv/seppia-kv /srv/seppia-qcache
openssl rand -hex 16 | sudo tee /etc/seppia/api.key > /dev/null
sudo chmod 600 /etc/seppia/api.key

# 二选一：16 人团队极速版（推荐默认）或 64 路极限并发版
sudo cp systemd/seppia-16user-optimal.service /etc/systemd/system/seppia.service
# sudo cp systemd/seppia-64user-maxconc.service /etc/systemd/system/seppia.service

sudo systemctl daemon-reload
sudo systemctl enable --now seppia.service
journalctl -u seppia.service -f
```

### Step 5：运行端到端压测验收
```bash
python3 scripts/benchmark_suite.py \
  --base-url http://127.0.0.1:8001 \
  --api-key-file /etc/seppia/api.key \
  --model swift-qwen4-35b-a3b-heretic
```

---

## 六、关键工程避坑提醒

完整底层根因与 A/B 记录见 **[docs/TUNING_NOTES_ZH.md](docs/TUNING_NOTES_ZH.md)**：

1. **高并发客户端务必开启 `"stream": true`**：`C=64` 下 SSE 流式达 **`2,241.4 tok/s`**，而非流式 `"stream": false` 受限于 HTTP 同步工作线程仅 **`~1,056.9 tok/s`**（差距超过 **2 倍**）。
2. **双槽涡轮 Max-Q 卡务必锁定 `300W`**：拉至 `325W` 在 1M 满载下温度冲上 **`88°C`** 而收益不足 3%；锁回 **`300W`** 稳控 **`70–72°C`**，零降频。
3. **显式放宽宿主机锁页上限**：`19.07 GiB` PLE + `96 GB` 内存 KV 会超出默认 45% 锁页阈值，需设置 `SEPPIA_HOST_PIN_LIMIT_MB=153600` + `LimitMEMLOCK=infinity`（192 GB 机器仍留 `~58 GiB` 余量）。
4. **前缀缓存按消息边界组织**：将固定知识库/长文档/工具定义放在 `system` 或前序历史 `messages` 中，稳定触发 `reuse=checkpoint`（**`19.7 ms` 首字**，**`60.9×`** 加速）。
5. **升级 `seppia` 二进制务必清理 `/srv/seppia-kv/*.kv` 并带上 PR [#351](https://github.com/sfumato-ai/seppia/pull/351) 补丁**：跨版本升级可能改变每页 KV 打包字节数而未递增 `layout_version=4`；通过 `scripts/build_seppia_sm120a.sh` 编译可自动注入 `AdmitSlotGuard` 与 fail-closed 磁盘恢复降级，彻底杜绝槽位泄漏与 100% CPU 活锁。

---

## 七、致谢与许可证声明

- 本仓库的部署文档、配置模板、自动化脚本与压测代码采用 **[MIT License](LICENSE)** 开源。
- 上游组件请遵循各自许可证：
  - 推理引擎：[`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（**`BUSL-1.1`**）
  - 模型与组件：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) / [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) / [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) / [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（**`Apache-2.0`**）
