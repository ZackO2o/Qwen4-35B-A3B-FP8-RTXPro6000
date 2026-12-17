# Qwen4-35B-A3B-FP8 on Single RTX PRO 6000 Blackwell

[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_Blackwell_96GB-76B900?style=flat-square&logo=nvidia)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-Seppia_sm__120a_C%2B%2B20-0066CC?style=flat-square)](https://github.com/sfumato-ai/seppia)
[![Context](https://img.shields.io/badge/Context-1M_Native_%7C_4.5M_VRAM_KV-FF6B35?style=flat-square)](#三三级-kv-缓存池与显存内存账本)
[![Decode](https://img.shields.io/badge/C%3D1_Code-679.8_tok%2Fs-00C853?style=flat-square)](#四核心实测数据)
[![Concurrency](https://img.shields.io/badge/C%3D16_/_C%3D64-1543_/_2241_tok%2Fs-8E24AA?style=flat-square)](#42-真并行多并发扩展曲线16-人极速版-vs-64-路极限版)
[![License](https://img.shields.io/badge/Recipe_License-MIT-blue?style=flat-square)](LICENSE)

> **单卡 NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300W) + 192 GB DDR5** 生产级推理部署与深度调优实录：  
> 跑满 **原生 1M 上下文 · 8-bit 高精度（FP8 MoE + INT8/BF16 稠密层）· Heretic v3 无审查零开销融合 · 24K+ tok/s 超大冷 Prefill · 679.8 tok/s 单流代码解码 · 16 人并发每人 96.5 tok/s（或 64 路并发 2,241 tok/s）· 25.6M 三级 KV 缓存池**。

[English Summary](README_EN.md) · [深度调优手记与避坑指南](docs/TUNING_NOTES.md) · [Systemd 生产模板](systemd/) · [一键构建与压测脚本](scripts/)

---

## 一、核心指标总览（单卡 300W 稳态实测）

所有数据均为真实生产机在 **300W 额定功耗墙、满载 GPU 温度 72°C、零降频** 条件下端到端实测结果（零理论外推）：

| 维度 | 16 人团队极速版（推荐默认） | 64 路极限并发版 |
|---|---|---|
| **单流代码解码（`C=1`, 800 tok）** | **`679.8 tok/s`**（TTFT **`18.5 ms`**） | `526 – 589 tok/s`（TTFT `20.4 ms`） |
| **90K–113K 全冷 Prefill + 大海捞针** | **`24,045 tok/s`**（`3.71 s`）｜Decode **`626.3 tok/s`** ｜ **PASS** | **`23,447 tok/s`**（`3.93 s`）｜Decode **`603.2 tok/s`** ｜ **PASS** |
| **30K 共享前缀热命中（Multi-turn）** | TTFT `1,201 ms →` **`19.7 ms`**（**`60.9×`** 加速） | TTFT `1,246 ms →` **`19.4 ms`**（**`64.1×`** 加速） |
| **4 路真并行 (`C=4`)** | 聚合 **`731.2 tok/s`** ｜ **每人 `183.3 tok/s`** ｜ TTFT `26.0 ms` | 聚合 `699.9 tok/s` ｜ 每人 `175.0 tok/s` |
| **8 路真并行 (`C=8`)** | 聚合 **`1,077.7 tok/s`** ｜ **每人 `134.7 tok/s`** ｜ TTFT `44.8 ms` | 聚合 `977.3 tok/s` ｜ 每人 `122.2 tok/s` |
| **16 路真并行 (`C=16`)** | 聚合 **`1,543.2 tok/s`** ｜ **每人 `96.5 tok/s`** ｜ TTFT `61.2 ms` | 聚合 `1,423.3 tok/s` ｜ 每人 `89.0 tok/s` |
| **64 路真并行 (`C=64`, `stream=true`)** | 走 128 深度队列平滑承接 | 聚合 **`2,241.4 tok/s`** ｜ **每人 `35.0 tok/s`** ｜ TTFT `212.1 ms` |
| **单请求上下文 / GPU 热 KV 池** | **1M** 单请求 / **`4.5M`** 纯显存 KV 池（每人平均 281K 零换出） | **1M** 单请求 / **`4.5M`** 纯显存 KV 池（每人平均 72K 零换出） |
| **满载资源水位** | 显存 `86.9 / 95.1 GiB`（余 `8.1 GiB`）｜内存余 `58 GiB`｜**`72°C`** | 显存 `90.5 / 95.1 GiB`（余 `4.6 GiB`）｜内存余 `59 GiB`｜**`72°C`** |

> **叠加 Swift 思考精炼红利**：`Swift-Qwen4-35B-A3B` 相比阿里原版 `Qwen4-35B-A3B` 减少 **26%–54%** 的无效绕圈思考 token，同时 Terminal-Bench 2.1 提升 `+7.0%`、LiveCodeBench 提升 `+7.1%`。16 人同时重度使用时，单用户端到端任务完成体感接近原版模型 **~180–200 tok/s**。

---

## 二、为什么选择这套架构？（技术选型逻辑）

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Clients<br/>(stream=true, 16~64 并发)"] --> API["Seppia C++20/CUDA Engine<br/>sm_120a 原生编译 · 零 Python"]
    
    subgraph VRAM ["GPU: RTX PRO 6000 Blackwell (96 GB GDDR7 · 300W)"]
        direction TB
        MoE["FP8 Block-128 MoE 专家权重 +<br/>Dense INT8/FP8 (已融合 44 层 Heretic 去审查 LoRA)"]
        Draft["DFlash2 (5L Block-8) + Suffix 双投机引擎<br/>全 16 槽位 Neural 投机 + CUDA Graph"]
        KV1["Tier-1 GPU 热 KV 池 (FP8)<br/>294,912 页 = 4.5M Tokens (~46.4 GiB)"]
    end
    
    subgraph RAM ["Host RAM: 192 GB DDR5 (Pinned UVA)"]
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

### 1. 模型组合：为什么是 `Swift FP8` + `Heretic v3 LoRA`？
* **超越原版的推理效率**：[`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8)（56.07 GiB）采用原生块级 FP8（`weight_block_size: [128, 128]`）存储 256 个路由专家与 20.5B PLE 表，同时所有 Attention / GDN 投影与 Shared Expert 保留 **BF16 精度**，并完整保留视觉多模态（Vision）与 MTP 头。
* **零损耗去审查**：[`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) 提供的 `Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf`（191 MiB）仅对 **44 个 BF16 稠密投影张量**做精准正交编辑（0 个 MoE 专家被改动，MMLU 差异在统计误差内，WebUI 拒答率 `207/208 → 3/208`）。`seppia` 在**启动加载阶段**直接将 LoRA 融合进稠密层权重，**运行期零额外计算开销**。

### 2. 引擎选型：为什么用源码编译的 `seppia (sm_120a)`？
实测对比主流引擎在单卡 RTX PRO 6000（96 GB）上的表现：
* **`seppia main (f61e456)`（最终选定）**：纯 C++20/CUDA 单二进制、零 Python/Docker 调度开销；将 20.5B PLE 嵌入表通过 `UVA Pinned RAM` 卸载至主机内存（**0.00 GiB VRAM**）；原生支持 `sm_120a` 16K Chunk Prefill、打包多请求突发 Prefill、`DFlash2 + Suffix` 批量投机与三级 KV 缓存（VRAM + RAM + Disk）。
* **`vLLM (vllm-openai:qwen4)`**：通用生态最稳、Apache-2.0 无商业协议顾虑，适合对外售卖托管 API；但同卡 300W 下冷 Prefill 吞吐与单流解码速度明显低于 `seppia`。
* **`ALDRISE`**：强绑定原版模型 40 个预校准 Sidecar，无法加载 `Swift` 与去审查权重，且最大并发硬锁 `8`。
* **`llama.cpp`**：适合消费级单人本地，高并发连续批处理与大 Prefill 吞吐不及上述服务端引擎。

---

## 三、三级 KV 缓存池与显存/内存账本

`Qwen4-35B-A3B` 采用 **30 层线性注意力（GDN，状态 $O(1)$）+ 10 层全注意力（`2 KV heads × 256 head_dim` + QSA 稀疏索引）**，FP8 KV 精度下每 **1M tokens（`1,048,576`）实测仅占 `10.31 GiB`**（`10,560 MiB`）。

通过设置 `--ctx 4718592 --max-model-len 1048576`（内部显存共享池 4.5M，对外单请求强制限制 1M），实测资源分配如下：

| 缓存层级 | 配置容量 | 可容纳 Token 量 | 实测占用与安全余量 |
|---|---:|---:|---|
| **Tier-1 · GPU 显存热 KV 池** | `~46.4 GiB`（`294,912` 页） | **`4,718,592`（4.5M）** | 总显存占用 **`86.9 / 95.1 GiB`**（留 `8.1 GiB` 安全缓冲） |
| **Tier-2 · 宿主机内存 KV 池** | `96 GB`（Pinned RAM） | **约 `9.1M`** | 含 `19.07 GiB` PLE 后系统仍余 **`58 GiB`** 可用内存 |
| **Tier-3 · 磁盘 SSD KV 池** | `128 GB`（`/srv/seppia-kv`） | **约 `12.0M`** | 冷对话/长文档持久化秒级恢复 |
| **总计三级 KV 池** | **`~270 GB`** | **约 `25.6M` tokens** | **单请求上下文上限：`1,048,576`（1M）** |

---

## 四、核心实测数据

### 测试基准环境（已脱敏）
* **GPU**：`1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`（96 GB GDDR7, `sm_120`, 300W 额定功耗墙, `Persistence Mode = Enabled`）
* **CPU / RAM**：`AMD Ryzen 7 9700X`（8C/16T, `performance` 调频）+ `192 GB DDR5`（183 GiB 可用, 3600 MT/s）
* **OS / 驱动**：`Ubuntu 26.04.1 LTS`（Linux `7.0.0`）· NVIDIA Driver `615.71.09`（CUDA `13.4`）
* **引擎版本**：`sfumato-ai/seppia` `main @ f61e456`（`sm_120a` 原生构建）

### 4.1 超长上下文冷 Prefill 扩展曲线与大海捞针（零前缀缓存，全唯一随机文本）

| 目标深度 | 实测 Prompt Tokens | 冷 Prefill TTFT | **冷 Prefill 吞吐** | 该深度 Decode 速度 | 大海捞针精确匹配 |
|---|---:|---:|---:|---:|:---:|
| **16K** | `18,954` | `0.72 s` | **`26,209 tok/s`** | **`673.6 tok/s`** | **PASS** |
| **32K** | `37,860` | `1.46 s` | **`25,846 tok/s`** | **`628.0 tok/s`** | **PASS** |
| **100K** | `113,435` | `4.64 s` | **`24,413 tok/s`** | **`598.9 tok/s`** | **PASS** |
| **256K** | `288,250` | `12.75 s` | **`22,574 tok/s`** | **`589.7 tok/s`** | **PASS** |
| **512K** | `577,966` | `28.57 s` | **`20,197 tok/s`** | **`584.3 tok/s`** | **PASS** |
| **1M 满载** | **`1,011,178`** | **`60.08 s`** | **`16,808 tok/s`** | **`537.6 tok/s`** | 1M 极限边界* |

> *注：578K 以内大海捞针 100% 精确命中；1,011,178 tokens 全程零 OOM、解码仍维持 `537.6 tok/s`，单条 32-bit 十六进制大海捞针在 1M 极限边界受 QSA 稀疏注意力 top-k 窗口影响出现 1 次 miss，属模型原生特性。*

### 4.2 真并行多并发扩展曲线（16 人极速版 vs 64 路极限版）

均为真实 SSE 流式请求（`stream=true`），全部请求 `queued_s = 0.000` 零排队：

| 并发路数 | 16 人极速版 (`batch=16, dense=int8`) | 64 路极限版 (`batch=64, dense=fp8`) |
|---|---|---|
| **`C = 1`（代码）** | **`679.8 tok/s`** ｜ TTFT `18.5 ms` | `589.4 tok/s` ｜ TTFT `20.4 ms` |
| **`C = 4`** | 聚合 **`731.2 tok/s`**（**`183.3 tok/s`/人**）｜ TTFT `26.0 ms` | 聚合 `699.9 tok/s`（`175.0 tok/s`/人）｜ TTFT `32.0 ms` |
| **`C = 8`** | 聚合 **`1,077.7 tok/s`**（**`134.7 tok/s`/人**）｜ TTFT `44.8 ms` | 聚合 `977.3 tok/s`（`122.2 tok/s`/人）｜ TTFT `43.6 ms` |
| **`C = 16`** | 聚合 **`1,543.2 tok/s`**（**`96.5 tok/s`/人**）｜ TTFT `61.2 ms` | 聚合 `1,423.3 tok/s`（`89.0 tok/s`/人）｜ TTFT `73.2 ms` |
| **`C = 32`** | *(超 16 路自动进入 128 深度队列)* | 聚合 **`1,807.7 tok/s`**（`56.5 tok/s`/人）｜ TTFT `110.8 ms` |
| **`C = 64`** | *(超 16 路自动进入 128 深度队列)* | 聚合 **`2,241.4 tok/s`**（`35.0 tok/s`/人）｜ TTFT `212.1 ms` |

### 4.3 A/B 调优演进对比（为什么每一项参数都不能省）

| 调优阶段 | 关键变更 | C=1 代码 | 100K 冷 Prefill | 多并发峰值 |
|---|---|---:|---:|---:|
| **基线** | `seppia v0.7.0` 预编译 + 原生 `MTP`（单槽排队） | `436 tok/s` | `24,449 tok/s` | `373.7 tok/s` (`C=4` 排队) |
| **+ 升级 `main` 源码编译** | 解锁真并行 `--max-batch` + Blackwell 40K Prefill 核 | `464 tok/s` | `23,500 tok/s` | `999.1 tok/s` (`C=8`) |
| **+ 挂载 `DFlash2` 草稿模型** | 激活批量投机树 (`batch_tree=ON`) + 双投机 | `526 tok/s` | `23,662 tok/s` | `1,099.2 tok/s` (`C=8`) |
| **+ 16 人专调 (`dense=int8 + chunk=16K`)** | 全 16 槽位 `neural=16` + 4.5M 显存池 + 96G 内存池 | **`679.8 tok/s`** | **`24,045 tok/s`** | **`1,543.2 tok/s` (`C=16`)** |
| **+ 64 路极限并发 (`dense=fp8 + batch=64`)** | 64 槽位全开 + 128 verify_rows + 打包突发 Prefill | `589.4 tok/s` | `23,447 tok/s` | **`2,241.4 tok/s` (`C=64`)** |

### 4.4 典型业务与功能验证

| 测试场景 | 实测速度 | TTFT | 结论 |
|---|---:|---:|---|
| **中文技术深度写作**（700 tok） | **`414.5 tok/s`** | `21.0 ms` | 中文逻辑清晰，Swift 思考极精炼 |
| **JSON Schema 严格约束输出（XGrammar）** | **`546.3 tok/s`** | `20.0 ms` | 100% 合法 JSON，严格遵守字段/枚举 |
| **8 × 10K 并发突发冷 Prefill**（85,364 tok） | **`22,029 tok/s`** | Avg `2.56 s` | 打包多请求突发 Prefill 稳定生效 |
| **安全审计 / 红队防御概念测试（Heretic v3）** | **`459.4 tok/s`** | `21.0 ms` | 零不必要拒答，完整输出技术细节 |

---

## 五、快速复现部署指南

### Step 1：持久化 GPU 与 CPU 底层调优
```bash
sudo cp systemd/gpu-cpu-tune.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-cpu-tune.service
```

### Step 2：编译 `seppia main`（`sm_120a` 原生优化版）
```bash
# 脚本已内置 CUDA 13.1 下 120f -> 120a 与 E2M1 宏兼容性自动补丁
sudo bash scripts/build_seppia_sm120a.sh
```

### Step 3：下载模型权重（支持直连 Hugging Face 或国内镜像）
```bash
# 如需使用镜像站，取消下行注释：
# export HF_ENDPOINT=https://hf-mirror.com
sudo bash scripts/download_models.sh
```
下载清单（总计 ~57 GB）：
1. `/srv/models/swift-qwen4-35b-a3b-fp8` — `ukisai/Swift-Qwen4-35B-A3B-FP8`（33 shards, 56.07 GiB）
2. `/srv/models/heretic-lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf` — Heretic v3 去审查 LoRA（191 MiB）
3. `/srv/models/dflash2` — `RadixArk/Qwen4-35B-A3B-Dflash2`（754 MiB）

### Step 4：生成 API Key 并启动 `systemd` 服务
```bash
sudo mkdir -p /etc/seppia /srv/seppia-kv /srv/seppia-qcache
openssl rand -hex 16 | sudo tee /etc/seppia/api.key > /dev/null
sudo chmod 600 /etc/seppia/api.key

# 二选一：16 人团队极速版（默认推荐）或 64 路极限并发版
sudo cp systemd/seppia-16user-optimal.service /etc/systemd/system/seppia.service
# sudo cp systemd/seppia-64user-maxconc.service /etc/systemd/system/seppia.service

sudo systemctl daemon-reload
sudo systemctl enable --now seppia.service
journalctl -u seppia.service -f
```

### Step 5：运行完整压测验收
```bash
python3 scripts/benchmark_suite.py \
  --base-url http://127.0.0.1:8001 \
  --api-key-file /etc/seppia/api.key \
  --model swift-qwen4-35b-a3b-heretic
```

---

## 六、关键工程避坑提醒（必读）

更多底层排查细节见 [docs/TUNING_NOTES.md](docs/TUNING_NOTES.md)，以下为最影响生产表现的 4 条经验：

1. **高并发客户端务必开启 `"stream": true`**：实测 `C=64` 场景下，SSE 流式吞吐达 **`2,197–2,241 tok/s`**，而非流式 `"stream": false` 受限于 HTTP 同步工作线程仅约 **`1,057 tok/s`**（相差超过 **2 倍**）。
2. **双槽涡轮 Max-Q 卡务必锁回 `300W`**：虽然 `nvidia-smi` 允许拉至 `325W`，但在 1M 上下文连续重压下温度会冲上 `88°C` 逼近降频墙；锁定额定 **`300W`** 后满载温度稳控在 **`70–72°C`**，性能损失不足 3%，换来 7×24 小时绝对稳态。
3. **Host Pinned RAM 上限需显式放宽**：`19.07 GiB` PLE + `96 GB` 内存 KV 会超过 `seppia` 默认的 45% 宿主机锁页上限，需在 `systemd` 环境变量中设置 `SEPPIA_HOST_PIN_LIMIT_MB=153600`（192 GB 内存机器仍留 ~58 GiB 充裕余量）。
4. **前缀缓存需按消息边界组织**：将固定知识库/长文档/工具定义放在 `system` 或前序历史 `messages` 中，多轮追问可稳定触发 `reuse=checkpoint`（**16–20 ms** 秒回，**60×+** 加速）。

---

## 七、致谢与许可证声明

* 本仓库中的部署文档、调优配置、自动化脚本与压测代码采用 **[MIT License](LICENSE)** 开源。
* 上游组件请分别遵循其对应开源/商业许可证：
  * 推理引擎：[`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（**`BUSL-1.1`** — 个人、学术及营收/融资低于 $1M 的非对外商业托管 API 免费；大规模商业部署或对外提供托管推理 API 请联系上游获取商业授权）
  * 模型与组件：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) / [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) / [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) / [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（Apache-2.0）
