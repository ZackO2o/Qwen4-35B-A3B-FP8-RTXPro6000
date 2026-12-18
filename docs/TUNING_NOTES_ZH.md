# 深度调优手记与工程避坑指南

> [English](TUNING_NOTES.md) · **简体中文** · [返回中文主文档](../README_ZH.md)

本文记录在 **单卡 NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300W) + 192 GB DDR5** 上部署与压测 `Swift-Qwen4-35B-A3B-FP8 + Heretic v3 LoRA + DFlash2 + Seppia (sm_120a)` 过程中，所有**经真实 A/B 实测验证的底层发现与排坑记录**。

---

## 一、`stream=true` 与 `stream=false` 的 2 倍并发吞吐鸿沟

在 `C=64` 压测初期，使用非流式同步请求（`"stream": false`）观察到聚合吞吐异常停滞在 `1,056.9 tok/s`，且存在明显排队等待。切换为 SSE 流式请求（`"stream": true`）后，同一套服务端配置吞吐直接翻倍：

| 并发客户端模式（`C=64`） | 实测聚合吞吐 | 平均单路速度 | 根因分析 |
| :--- | ---: | ---: | :--- |
| `"stream": false`（同步阻塞） | `1,056.9 tok/s` | `16.5 tok/s` | 服务端同步 HTTP 工作线程池同时仅保持约 8 路阻塞等待，其余请求在 HTTP 层排队，未能填满 GPU 的 64 个调度槽位 |
| `"stream": true`（SSE 流式） | **`2,241.4 tok/s`** | **`35.0 tok/s`** | 事件驱动异步推流，64 个并发请求在毫秒级全部入队进入 GPU 连续批处理（`queued_s = 0.000`） |

**生产建议**：无论接入 Open WebUI、Cursor/Continue、Dify 还是自研网关，**一律强制开启 `"stream": true`**；若上游批处理脚本需要完整文本，也应在客户端侧消费 SSE chunk 并拼接。

---

## 二、为什么 16 人团队选 `batch=16 + dense=int8`，而不是无脑 `batch=64 + dense=fp8`？

### 1. `batch_tree` 投机槽位容量上限
- 开启 `--max-batch 64` 时，引擎日志显示 `batch_tree=ON (neural=16, suffix=16, total=32, verify_rows=128)`，意味着 64 个并发槽位中**只有前 16 个活跃槽位能吃到 DFlash2 神经网络投机解码**，其余槽位退化为后缀投机或常规解码。
- 同时，64 槽位预分配大尺寸验证缓冲会增加单步 kernel 调度开销与显存占用（总显存 `90.5 / 95.1 GiB`）。
- 团队实际并发在 **16 人以内** 时，将 `--max-batch` 设为 **`16`**，可实现 **100% 并发槽位全覆盖 Neural DFlash2 投机 + CUDA Graph 满编加速**：`C=1` 代码从 `589.4 tok/s` 跃升至 **`679.8 tok/s`**，`C=4/8/16` 全线反超 `batch=64` 版本 **+8% ~ +10%**，且显存安全余量翻倍（`8.1 GiB` free）。

### 2. `dense=int8` vs `dense=fp8`
在 `ukisai/Swift-Qwen4-35B-A3B-FP8` 中，256 个 MoE 路由专家已是原生 block-128 FP8，`--quant dense=...` 控制 **44 层稠密线性层**（也是 Heretic v3 LoRA 融合所在层）：
- **`dense=int8,kv=fp8`**：`sm_120a` Tensor Core 上中小 batch（`C=1..16`）每步延迟更低，`C=1` 达 **`679.8 tok/s`**，`C=16` 达 **`1,543.2 tok/s`**。
- **`dense=fp8,kv=fp8`**：在 `C=32..64` 大矩阵乘法下扩展更均衡，`C=64` 达 **`2,241.4 tok/s`**。

### 3. `--prefill-chunk 16384` vs `8192`
将 `--prefill-chunk` 从 `8192` 提升至 `16384` 后，~90K 冷 Prefill 吞吐提升至 **`24,045 tok/s`**，同时 `C=16` 平均 TTFT 仅 **`61.2 ms`**。

---

## 三、双槽涡轮 Max-Q 卡温控曲线：`300W` vs `325W`

| 功耗墙设定 | ~100K 冷 Prefill | 1M 满载连续压测峰值温度 | 稳态评估 |
| :--- | ---: | ---: | :--- |
| `325W`（上限解锁） | `24.4K tok/s` | **`88°C`**（逼近降频墙，风扇全速） | 收益 `<3%`，热余量过小，不推荐 7×24 运行 |
| **`300W`（额定锁定）** | **`24.0K tok/s`** | **`70–72°C`**（全程零降频，安静稳定） | **强烈推荐**：性能差距 `<3%`，温度直降 **`16°C`** |

配合 `nvidia-smi -pm 1` 与 CPU `performance` 调频策略可消除首字延迟抖动与 PCIe PLE 查表卡顿（见 [`systemd/gpu-cpu-tune.service`](../systemd/gpu-cpu-tune.service)）。

---

## 四、CUDA 13.1 编译 `seppia main (sm_120a)` 踩坑与修复

以下两处检测与自动修补已集成在 [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh) 中：

1. **`sm_120f` 架构目标报错**：将 `CMakeLists.txt` 中的 `120f-real` 替换为 `120a-real`，`compute_120f,code=sm_120f` 替换为 `compute_120a,code=sm_120a`。
2. **`cvt.rn.bf16x2.e2m1x2` 需要 CUDA 13.2+**：在 CUDA `< 13.2` 时将 `src/kernels/common/nvfp4_quant.cuh` 中的 `SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT` 设为 `0`，回落至内置 CUDA 12.8–13.1 路径。本方案主权重为原生 FP8，热路径不走 E2M1，**零性能损失**。
3. **超大 `--ctx` 池叠加宽 Suffix 投机触发 `qsa_index_select: insufficient scratch` 断流修复**：
   - **现象**：开启 `--ctx 4718592` 后，长上下文工具调用/高重复代码输出时中途抛 `qsa_select.cu:500: qsa_index_select: insufficient scratch`（此时显存仍空余 `8+ GiB`）。
   - **根因**：Qwen4 的 `indexer_compress_ratio = 4`，4.5M 池对应 `1,179,648` 个 QSA 块（每 token 需 `4.50 MiB` 缓冲）。当宽 Suffix 投机单步验证 `> 16` 个 token（`pos_dev != nullptr`）时，`src/models/qwen4/forward.cpp` 用 `qsa_select_ws_bytes` 把缓冲硬截断在 `72 MiB`（仅够 16 个 token），但因 `pos_dev != nullptr` 又跳过了分片循环，导致直接断言失败。
   - **修复**：在 `forward.cpp` 预测量（`pos_dev != nullptr || tokens <= k_max_step_rows`）与运行期（`pos_dev != nullptr`）两处按真实 `sl.tokens` 分配完整 `qsa_index_select_scratch_bytes`（16K Prefill 保持原分片不变）。已在 285K 上下文连续 3 轮触发 **135 次 `wide_suffix`** 压测通过（解码 **`954–1,033 tok/s`**，**0 报错**，显存仍稳在 `86.95 / 95.06 GiB`），补丁已自动集成至 [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh)。
4. **`Loop::admit_one` 分级磁盘 KV 恢复失败导致全槽位泄漏与 100% CPU 活锁修复（已向上游提交 PR [`sfumato-ai/seppia#351`](https://github.com/sfumato-ai/seppia/pull/351)）**：
   - **现象**：原地升级 `seppia` 二进制且保留了旧 `/srv/seppia-kv` 磁盘缓存后，首个命中旧 `.kv` 文件的长上下文请求导致服务全面停摆（`generated=0`、GPU `0%`、重启后 Graph 持续 `N/A`），同时引擎调度线程（`Loop::worker_main`）持续 **100% CPU 空转**，甚至 `systemctl stop` 超时需 `SIGKILL`。
   - **根因**：升级后 Qwen4 每页打包 KV 体积由 `168,960 B/page` 变为 `171,520 B/page`（`+2,560 B/page`），但 `layout_version=4` 与 `Fingerprint` 未变更。命中旧文件时，`Loop::admit_one()` 在 `kv_pool_.admit_slot()` 分配槽位与页后直接调用 `ops_.restore_pages()`，既无 RAII 释放保护也无 `try/catch`；`HostRam::restore_chunked()` 抛出 `dst bytes mismatch payload_bytes` 后异常逃逸到 `worker_main()`，永久泄漏 `slot_id` 且请求未出队，16ms 内连漏 `16/16` 槽位（GDB 实测 `active_pages = 16 × 13,783 = 220,528`），此后 `plan::can_admit()` 恒为 `false`，触发 100% CPU 死循环（2 小时刷出 8.29 亿次 `prefix_queries`）。
   - **修复**：① 在 `src/engine/loop.cpp` 加入 `AdmitSlotGuard` RAII 守卫杜绝槽位泄漏；② 用 `try/catch` 包裹 `ops_.restore_pages()`，异常时自动 `store_->remove` + `detach_tier_entry` 驱逐坏缓存并无感退回冷预填；③ 在 `tier_hit` 时将 `admit_need_tokens` 修正为 `full_tokens.size()` 避免 `--kv-grow on` 漏扩容。补丁已同步提交上游 [`sfumato-ai/seppia#351`](https://github.com/sfumato-ai/seppia/pull/351) 并集成到 [`scripts/build_seppia_sm120a.sh`](../scripts/build_seppia_sm120a.sh)。**运维规范**：每次升级重编 `seppia` 二进制前，建议先执行 `rm -f /srv/seppia-kv/*.kv` 清空旧磁盘 KV 缓存。

---

## 五、三级 KV 池账本与 `SEPPIA_HOST_PIN_LIMIT_MB`

- `--ctx 4718592` 分配 **4.5M** 共享 GPU KV 池（FP8 KV 每 1M 占 `10.31 GiB`，共约 `~46.4 GiB`，留 `8.1 GiB` 显存缓冲），`--max-model-len 1048576` 在 API 层严控单请求 **1M** 上限。
- `19.07 GiB` PLE + `96 GB` 内存 KV 会超过默认的 45% 宿主机锁页阈值，需在 `systemd` 中设置：
  ```ini
  Environment=SEPPIA_HOST_PIN_LIMIT_MB=153600
  LimitMEMLOCK=infinity
  ```
  192 GB 宿主机满载后仍余 **`~58 GiB`** 空闲内存。

---

## 六、镜像站批量下载 429 限流绕过

[`scripts/download_models.sh`](../scripts/download_models.sh) 先以单次 `HEAD`（`allow_redirects=False`）解析 302 `Location` 拿到预签名 CDN 直链，再交给 `aria2c -c -x 16 -s 16` 跑满带宽断点续传，彻底避免多线程撞击网关触发 429。

---

## 七、多轮前缀缓存（Prefix Cache）最佳实践

1. 将不变的 System Prompt、工具 Schema、代码库索引与长文档放最前（`system` 或前序 `messages`），勿在头部插入动态时间戳。
2. 多轮追问仅向 `messages` 末尾追加新消息，勿改写历史内容。
3. 团队成员共享同一代码库/规范前缀时可跨会话复用 Tier-1 GPU KV 页，稳定触发 `reuse=checkpoint`（**`19.7 ms`**，**`60.9×`** 加速）。
