# 深度调优手记与工程避坑指南

本文记录在 **单卡 NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300W) + 192 GB DDR5** 上部署与压测 `Swift-Qwen4-35B-A3B-FP8 + Heretic v3 LoRA + DFlash2 + Seppia (sm_120a)` 过程中，所有**经真实 A/B 实测验证的底层发现与排坑记录**。

---

## 一、`stream=true` 与 `stream=false` 的 2 倍并发吞吐鸿沟

在 `C=64` 压测初期，使用非流式同步请求（`"stream": false`）观察到聚合吞吐异常停滞在 `1,056.9 tok/s`，远低于引擎理论上限，且大量请求显示等待时间偏高。

切换为 SSE 流式请求（`"stream": true`）后，同一套服务端配置立竿见影地暴涨超过 **2 倍**：

| 并发客户端模式（`C=64`） | 实测聚合吞吐 | 平均单路速度 | 根因分析 |
|---|---:|---:|---|
| `"stream": false`（同步阻塞） | `1,056.9 tok/s` | `16.5 tok/s` | 服务端同步 HTTP 工作线程池同时仅保持约 8 路阻塞等待，其余请求在 HTTP 层排队，未能填满 GPU 的 64 个调度槽位 |
| `"stream": true`（SSE 流式） | **`2,241.4 tok/s`** | **`35.0 tok/s`** | 事件驱动异步推流，64 个并发请求在毫秒级全部入队进入 GPU 连续批处理（`queued_s = 0.000`） |

**生产建议**：无论接入 Open WebUI、Cursor/Continue、Dify 还是自研网关，**一律强制开启 `"stream": true`**；若上游客户端本身是非流式批处理脚本，也应在 SDK 侧使用流式接收并拼接 chunk。

---

## 二、为什么 16 人团队选 `batch=16 + dense=int8`，而不是无脑 `batch=64 + dense=fp8`？

实测发现 `seppia` 的核心调度器内部存在两个极易被忽略的隐形杠杆：

### 1. `batch_tree` 投机槽位容量上限
* 当开启 `--max-batch 64` 时，引擎日志显示：`batch_tree=ON (neural=16, suffix=16, total=32, verify_rows=128)`。这意味着 64 个并发槽位中，**只有前 16 个活跃槽位能吃到 DFlash2 神经网络投机解码**，超出的槽位会退化为后缀投机或常规解码。
* 同时，为 64 个槽位预分配大尺寸激活/验证缓冲（`verify_rows=128`）会增加单步 kernel 调度开销与显存占用（总显存达 `90.5 / 95.1 GiB`）。
* 当团队实际并发在 **16 人以内** 时，将 `--max-batch` 精准设为 **`16`**，可以做到 **100% 并发槽位全覆盖 Neural DFlash2 投机 + CUDA Graph 满编加速**，不仅 `C=1` 代码速度从 `589 tok/s` 跃升至 **`679.8 tok/s`**，`C=4/8/16` 全线反超 `batch=64` 版本 **+8% ~ +10%**，且显存安全余量翻倍（`8.1 GiB` free）。

### 2. `dense=int8` vs `dense=fp8` 的实测收益
在 `ukisai/Swift-Qwen4-35B-A3B-FP8` 中，256 个 MoE 路由专家本身已经是原生 block-128 FP8，而 `--quant dense=...` 控制的是 **44 层稠密线性层（Attention / GDN 投影与 Shared Expert）** 的量化格式（注意：Heretic v3 LoRA 也是融合在这 44 个稠密张量上）。

在 RTX PRO 6000 (`sm_120a`) 上实测：
* `--quant dense=int8,kv=fp8`：INT8 Tensor Core 路径对 1–16 路中小 batch 的每步延迟更低，且动态缩放因子对融合后的 Heretic LoRA 权重保真度极佳；配合 `--max-batch 16` 在 `C=1` 达到 **`679.8 tok/s`**，`C=16` 达到 **`1,543.2 tok/s`**。
* `--quant dense=fp8,kv=fp8`：在 `C=32 ~ 64` 高并发大矩阵乘法下，FP8 吞吐扩展性更均衡，适合 64 路极限并发配置。

### 3. `--prefill-chunk 16384` vs `8192`
将 `--prefill-chunk` 从 `8192` 提升至 `16384` 后，单次 prefill GEMM 算术强度更高，**90K–113K 冷 Prefill 吞吐从 `23.4K` 进一步提升至 `24,045 tok/s`**，且对 16 路并发的 TTFT 抖动几乎无负面影响（`C=16` 平均 TTFT 仅 `61.2 ms`）。

---

## 三、双槽涡轮 Max-Q 卡的功耗与温控曲线：`300W` vs `325W`

RTX PRO 6000 Blackwell Max-Q Workstation Edition 是一张**双槽涡轮散热卡**，标称 TDP 为 `300W`，驱动层允许通过 `nvidia-smi -pl 325` 小幅解锁至 `325W`。我们对此做了连续 1M 上下文满载热稳定性 A/B 测试：

| 功耗墙设定 | 100K 冷 Prefill | 1M 满载连续压测峰值温度 | 稳态评估 |
|---|---:|---:|---|
| `325W`（上限解锁） | `24.4K tok/s` | **`88°C`**（逼近软件降频墙，风扇全速啸叫） | 收益不足 3%，热余量过小，不推荐 7×24 运行 |
| **`300W`（额定锁定）** | **`24.0K tok/s`** | **`70–72°C`**（全程零降频，安静稳定） | **强烈推荐**：性能差距 `<3%`，温度直降 **`16°C`** |

同时建议开启 `nvidia-smi -pm 1`（Persistence Mode）并将 CPU 调频策略设为 `performance`，可消除冷启动首 token 延迟抖动与 PCIe PLE 查表时的 CPU 降频卡顿（见 [`systemd/gpu-cpu-tune.service`](../systemd/gpu-cpu-tune.service)）。

---

## 四、CUDA 13.1 编译 `seppia main (sm_120a)` 踩坑与修复

在驱动报告 CUDA `13.4`、本地 NVCC 工具链为 `CUDA 13.1` 的 Ubuntu 26.04 环境中，直接编译 `sfumato-ai/seppia` `main` 会遇到两个 PTX/指令集兼容性报错：

### 坑 1：`sm_120f` 架构目标报错
* **现象**：`CMakeLists.txt` 检测到 CUDA `>= 12.9` 时默认选择 `120f-real` / `compute_120f,code=sm_120f`，导致部分 Blackwell 专属 PTX 指令无法通过 `ptxas` 编译。
* **修复**：将 `CMakeLists.txt` 中的 `120f-real` 替换为 `120a-real`，`compute_120f,code=sm_120f` 替换为 `compute_120a,code=sm_120a`。

### 坑 2：`cvt.rn.bf16x2.e2m1x2` 需要 CUDA 13.2+
* **现象**：`src/kernels/common/nvfp4_quant.cuh` 中宏 `SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT` 启用了仅在 CUDA 13.2+ 才受 `ptxas` 支持的 `cvt.rn.bf16x2.e2m1x2` 指令，在 CUDA 13.1 下编译失败。
* **修复**：在 CUDA `< 13.2` 时将该宏强制设为 `0`（`#define SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT 0`），自动回落到源码内置的 `#elif SEPPIA_HAS_BLACKWELL_CVT`（CUDA 12.8–13.1 兼容路径）。由于本方案主权重为原生 FP8（非 NVFP4），热路径完全不走 E2M1，**零性能损失**。

以上两处检测与自动修补已完整集成在 [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh) 中。

---

## 五、三级 KV 池数学账本与 `SEPPIA_HOST_PIN_LIMIT_MB` 报错

### 1. 为什么 `--ctx 4718592` 但 `--max-model-len 1048576`？
* `--ctx` 控制的是 **GPU 显存中分配给所有并发请求共享的 KV Cache 总页数**。
* 在 `Qwen4-35B-A3B` 混合架构（30 层 GDN 线性注意力 + 10 层 2-KV-head 全注意力）下，FP8 KV 实测每 1M tokens 仅占 **`10.31 GiB`**（`10,560 MiB`）。
* 96 GB 显存扣除权重与运行时缓冲（约 `~40.5 GiB`）后，剩余约 **`54.5 GiB`**。将共享池设为 `4,718,592` tokens（**4.5M**，`294,912` 页，占 `~46.4 GiB`），刚好把显存利用率稳定在 `86.9 / 95.1 GiB`，预留 **`8.1 GiB`** 防止长上下文或突发批处理 OOM。
* 同时设置 `--max-model-len 1048576`（1M），在 API 层严格限制单个请求不超过模型原生 1M 位置编码边界，避免越界乱码。

### 2. `tier::HostRam` 锁页超限报错
当开启 96 GB 内存 KV 池（`--kv-host-budget 96gb`）时，加上 UVA 锁页的 20.5B PLE 表（`19.07 GiB`），总锁页内存需求约 **`115 GiB`**，超过了 `seppia` 默认的 45% 宿主机锁页安全阈值（183 GiB × 45% ≈ 82 GiB），启动会报错拒绝挂载内存 KV 池。

**解决方案**：在 `systemd` 单元中显式放宽锁页上限至 150 GiB（同时配合 `LimitMEMLOCK=infinity`）：
```ini
Environment=SEPPIA_HOST_PIN_LIMIT_MB=153600
LimitMEMLOCK=infinity
```
实测在 192 GB DDR5（183 GiB 可用）主机上运行稳态时，系统依然剩余 **`58 GiB`** 空闲内存，完全不会触发 Linux OOM Killer。

---

## 六、镜像站批量下载 429 限流绕过技巧

使用 `aria2c -x 16` 直接多线程拉取 `hf-mirror.com` 的 `/resolve/main/...` 链接时，16 个连接会同时撞击重定向网关，极易触发 `HTTP 429 Too Many Requests` 中断。

**正确姿势**（已内置于 [`scripts/download_models.sh`](../scripts/download_models.sh)）：
1. 先用单线程发送一次 `HEAD` 请求（`allow_redirects=False`），拿到 302 `Location` 指向的预签名 CDN 真实地址；
2. 再把真实 CDN 直链交给 `aria2c -c -x 16 -s 16 --min-split-size=4M` 跑满带宽断点续传；
3. 57 GB 模型权重实测可稳定跑满机房出口带宽，零 429 报错。

---

## 七、多轮前缀缓存（Prefix Cache）最佳实践

`seppia` 的前缀缓存基于消息与块级哈希检查点（`reuse=checkpoint`）。实测 30K 上下文命中时，TTFT 从 **`1,201 ms` 暴降至 `19.7 ms`（`60.9×` 加速）**。

为保证业务端稳定吃到 60× 加速，请遵循：
1. **稳定前缀放最前**：将不变的 System Prompt、工具 Schema、代码库索引、长参考文档固定放在 `system` 或前序历史 `messages` 中，不要在首部插入动态时间戳/随机 Request ID。
2. **增量追加对话**：多轮追问仅向 `messages` 末尾追加新的 `user` / `assistant` 消息，切勿中途改写历史消息内容。
3. **跨会话复用**：16 位团队成员共享同一套大型代码库上下文或企业规范 Prompt 时，可跨请求共享 Tier-1 GPU 显存中的 KV 页，几乎零额外显存增量。
