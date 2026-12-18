#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Build sfumato-ai/seppia natively for Blackwell RTX PRO 6000 (sm_120a)
#
# Automatically detects NVCC version and applies the verified CUDA 13.1 patches:
#   1. CMakeLists.txt: switch 120f-real / sm_120f -> 120a-real / sm_120a
#   2. arch.cuh / nvfp4_quant.cuh: disable SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT
#      (requires CUDA 13.2+) so CUDA 12.8-13.1 cleanly uses the built-in fallback.
#   3. qwen4/forward.cpp: fix qsa_index_select scratch sizing for large --ctx pools.
#   4. engine/loop.cpp: RAII slot guard + fail-closed tier restore + kv-grow sizing
#      (upstream PR: https://github.com/sfumato-ai/seppia/pull/351).
#
# Optional env vars:
#   SEPPIA_REF=9f4a26f           (git commit or branch; default: 9f4a26f)
#   SRC_DIR=/opt/seppia-src      (build directory)
#   INSTALL_BIN=/usr/local/bin/seppia
# ==============================================================================

SEPPIA_REF="${SEPPIA_REF:-9f4a26f}"
SRC_DIR="${SRC_DIR:-/opt/seppia-src}"
INSTALL_BIN="${INSTALL_BIN:-/usr/local/bin/seppia}"

export PATH="/usr/local/cuda/bin:${PATH}"

echo "[1/5] Checking build dependencies..."
for cmd in git cmake ninja g++ nvcc; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[INFO] Installing missing toolchain packages (cmake, ninja-build, build-essential, git)..."
    apt-get update -qq
    apt-get install -y -qq git cmake ninja-build build-essential pkg-config libssl-dev
    break
  fi
done

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc not found in PATH or /usr/local/cuda/bin. Please install CUDA Toolkit (>= 12.8)." >&2
  exit 1
fi

NVCC_BIN="$(command -v nvcc)"
CUDA_VER="$("$NVCC_BIN" --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' | head -n 1)"
CUDA_MAJOR="${CUDA_VER%%.*}"
CUDA_MINOR="${CUDA_VER#*.}"
echo "[INFO] Detected NVCC: ${NVCC_BIN} (CUDA ${CUDA_VER})"

echo "[2/5] Fetching sfumato-ai/seppia (${SEPPIA_REF})..."
if [ ! -d "${SRC_DIR}/.git" ]; then
  git clone https://github.com/sfumato-ai/seppia.git "${SRC_DIR}"
fi
cd "${SRC_DIR}"
git fetch origin
git checkout -f "${SEPPIA_REF}"
git reset --hard "${SEPPIA_REF}"

echo "[3/5] Applying Blackwell sm_120a compatibility patches if needed..."
# Switch sm_120f -> sm_120a for native Blackwell Workstation / RTX PRO 6000 kernels
if grep -q "120f-real" CMakeLists.txt; then
  sed -i 's/120f-real/120a-real/g; s/compute_120f,code=sm_120f/compute_120a,code=sm_120a/g' CMakeLists.txt
  echo "[PATCH] CMakeLists.txt: switched 120f -> 120a"
fi

# CUDA < 13.2 lacks ptxas support for cvt.rn.bf16x2.e2m1x2; use built-in CUDA 12.8-13.1 fallback
if [ "${CUDA_MAJOR}" -lt 13 ] || { [ "${CUDA_MAJOR}" -eq 13 ] && [ "${CUDA_MINOR}" -lt 2 ]; }; then
  for NVFP4_HDR in "src/kernels/common/arch.cuh" "src/kernels/common/nvfp4_quant.cuh"; do
    if [ -f "${NVFP4_HDR}" ] && grep -q "SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT" "${NVFP4_HDR}"; then
      python3 - "${NVFP4_HDR}" <<'PY'
import re, sys
path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    src = f.read()
patched = re.sub(
    r"#define\s+SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT\s+1",
    "#define SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT 0",
    src,
)
with open(path, "w", encoding="utf-8") as f:
    f.write(patched)
PY
      echo "[PATCH] ${NVFP4_HDR}: set SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT=0 for CUDA ${CUDA_VER}"
    fi
  done
fi

# Fix qsa_index_select: insufficient scratch during wide Suffix speculation (>16 tok, pos_dev != nullptr)
# when running with large shared KV pools (e.g. --ctx 4718592 => 1,179,648 QSA blocks @ 4.5 MiB/tok).
QWEN4_FWD="src/models/qwen4/forward.cpp"
if [ -f "${QWEN4_FWD}" ] && grep -q "qsa_select_ws_bytes(sl.tokens, blocks_for_alloc, l2_bytes)" "${QWEN4_FWD}"; then
  python3 - "${QWEN4_FWD}" <<'PY'
import sys
path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    src = f.read()

old1 = (
    "        if (d.top_blocks > 0) {\n"
    "            auto sel_sc = c.scope();\n"
    "            (void)c.alloc_ws(qsa_select_ws_bytes(tokens, st.max_qsa_blocks, l2_bytes));\n"
    "        }"
)
new1 = (
    "        if (d.top_blocks > 0) {\n"
    "            auto sel_sc = c.scope();\n"
    "            (void)c.alloc_ws((pos_dev != nullptr || tokens <= k_max_step_rows)\n"
    "                                 ? kernels::attn::qsa_index_select_scratch_bytes(\n"
    "                                       tokens, st.max_qsa_blocks)\n"
    "                                 : qsa_select_ws_bytes(tokens, st.max_qsa_blocks, l2_bytes));\n"
    "        }"
)
old2 = (
    "            if (blocks_for_alloc > 0) {\n"
    "                auto sel_ws = c.alloc_ws(qsa_select_ws_bytes(sl.tokens, blocks_for_alloc, l2_bytes));"
)
new2 = (
    "            if (blocks_for_alloc > 0) {\n"
    "                auto sel_ws = c.alloc_ws(\n"
    "                    pos_dev != nullptr\n"
    "                        ? kernels::attn::qsa_index_select_scratch_bytes(sl.tokens, blocks_for_alloc)\n"
    "                        : qsa_select_ws_bytes(sl.tokens, blocks_for_alloc, l2_bytes));"
)
if old1 in src and old2 in src:
    src = src.replace(old1, new1, 1).replace(old2, new2, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print("[PATCH] forward.cpp: fixed QSA wide-suffix scratch allocation for large --ctx pools")
PY
fi

# Fix Loop::admit_one KV slot leak & 100% CPU worker livelock when ops_.restore_pages throws
# (e.g. stale disk .kv payload_bytes mismatch across upgrades) or --kv-grow under-counts tier_hit.
# Upstream PR: https://github.com/sfumato-ai/seppia/pull/351
ENGINE_LOOP="src/engine/loop.cpp"
if [ -f "${ENGINE_LOOP}" ] && ! grep -q "AdmitSlotGuard" "${ENGINE_LOOP}"; then
  python3 - "${ENGINE_LOOP}" <<'PY'
import sys
path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    src = f.read()

# 1. Account for full restored pages in can_admit / grow_kv_pages on tier_hit
old1_main = (
    "    const int unmatched = static_cast<int>(full_tokens.size()) - target_reused;\n"
    "    const int admit_need_tokens = unmatched + tail_copy_tokens;\n"
    "    const int initial_extra_pages =\n"
    "        tier_hit ? math::ceil_div(target_reused, page_tokens) : 1;"
)
new1_main = (
    "    const int unmatched = static_cast<int>(full_tokens.size()) - target_reused;\n"
    "    const int admit_need_tokens =\n"
    "        tier_hit ? static_cast<int>(full_tokens.size()) : (unmatched + tail_copy_tokens);\n"
    "    const int initial_extra_pages =\n"
    "        tier_hit ? math::ceil_div(target_reused, page_tokens) : 1;"
)
old1_v08 = (
    "    KvPoolStats ks = kv_pool_.stats();\n"
    "    if (!plan::can_admit(ks, page_tokens, unmatched)) {\n"
    "        if (ks.active_slots < ks.max_slots && ks.mapped_pages < ks.reserved_max_pages) {\n"
    "            const int need_pages = math::ceil_div(unmatched + 256, page_tokens);\n"
    "            const int want = std::min(\n"
    "                ks.reserved_max_pages,\n"
    "                ks.mapped_pages + std::max(need_pages, kv_pool_.config().grow_step_pages));\n"
    "            const int grown = runtime_.grow_kv_pages(want);\n"
    "            if (grown > ks.mapped_pages) kv_pool_.grow_mapped(grown);\n"
    "            ks = kv_pool_.stats();\n"
    "        }\n"
    "        if (!plan::can_admit(ks, page_tokens, unmatched)) return false;\n"
    "    }"
)
new1_v08 = (
    "    const int need_admit_tokens = tier_hit ? static_cast<int>(full_tokens.size()) : unmatched;\n"
    "    KvPoolStats ks = kv_pool_.stats();\n"
    "    if (!plan::can_admit(ks, page_tokens, need_admit_tokens)) {\n"
    "        if (ks.active_slots < ks.max_slots && ks.mapped_pages < ks.reserved_max_pages) {\n"
    "            const int need_pages = math::ceil_div(need_admit_tokens + 256, page_tokens);\n"
    "            const int want = std::min(\n"
    "                ks.reserved_max_pages,\n"
    "                ks.mapped_pages + std::max(need_pages, kv_pool_.config().grow_step_pages));\n"
    "            const int grown = runtime_.grow_kv_pages(want);\n"
    "            if (grown > ks.mapped_pages) kv_pool_.grow_mapped(grown);\n"
    "            ks = kv_pool_.stats();\n"
    "        }\n"
    "        if (!plan::can_admit(ks, page_tokens, need_admit_tokens)) return false;\n"
    "    }"
)

old2 = (
    "    const int32_t slot_id =\n"
    "        kv_pool_.admit_slot(req->id, admit_match, initial_extra_pages, req->tenant_ns, pref_slot);\n"
    "    if (slot_id < 0) return false;\n"
    "    invalidate_pending_batch_draft_slot(slot_id);\n\n"
    "    int start_pos = l1_reused;\n"
    "    tier::Location reuse_location = tier::Location::host_ram;\n"
    "    if (tier_hit) {\n"
    "        const std::vector<int32_t> restore_pids = kv_pool_.slot_pages(slot_id);\n"
    "        const bool ok = ops_.restore_pages(\n"
    "            tier_hit->id, restore_pids, models::SlotRef{slot_id, models::SlotKind::active});\n"
    "        if (ok) {"
)
new2 = (
    "    const int32_t slot_id =\n"
    "        kv_pool_.admit_slot(req->id, admit_match, initial_extra_pages, req->tenant_ns, pref_slot);\n"
    "    if (slot_id < 0) return false;\n"
    "    struct AdmitSlotGuard {\n"
    "        KvPool& pool;\n"
    "        int32_t id = -1;\n"
    "        ~AdmitSlotGuard() noexcept {\n"
    "            if (id >= 0) {\n"
    "                try {\n"
    "                    pool.release_slot(id);\n"
    "                } catch (...) {\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } slot_guard{kv_pool_, slot_id};\n"
    "    invalidate_pending_batch_draft_slot(slot_id);\n\n"
    "    int start_pos = l1_reused;\n"
    "    tier::Location reuse_location = tier::Location::host_ram;\n"
    "    if (tier_hit) {\n"
    "        const std::vector<int32_t> restore_pids = kv_pool_.slot_pages(slot_id);\n"
    "        bool ok = false;\n"
    "        try {\n"
    "            ok = ops_.restore_pages(\n"
    "                tier_hit->id, restore_pids, models::SlotRef{slot_id, models::SlotKind::active});\n"
    "        } catch (...) {\n"
    "            ok = false;\n"
    "        }\n"
    "        if (ok) {"
)
old3 = (
    "        } else {\n"
    "            kv_pool_.detach_tier_entry(tier_hit->id);\n"
    "            kv_pool_.trim_tail_pages(slot_id, 0);"
)
new3 = (
    "        } else {\n"
    "            if (store_ != nullptr) {\n"
    "                try {\n"
    "                    store_->remove(tier_hit->id);\n"
    "                } catch (...) {\n"
    "                }\n"
    "            }\n"
    "            kv_pool_.detach_tier_entry(tier_hit->id);\n"
    "            kv_pool_.trim_tail_pages(slot_id, 0);"
)
old4 = (
    "    active_.push_back(std::move(ar));\n"
    "    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);\n"
    "    return true;"
)
new4 = (
    "    active_.push_back(std::move(ar));\n"
    "    slot_guard.id = -1;\n"
    "    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);\n"
    "    return true;"
)

patched = False
if old1_main in src:
    src = src.replace(old1_main, new1_main, 1)
    patched = True
elif old1_v08 in src:
    src = src.replace(old1_v08, new1_v08, 1)
    patched = True

if old2 in src and old3 in src and old4 in src:
    src = src.replace(old2, new2, 1).replace(old3, new3, 1).replace(old4, new4, 1)
    patched = True

if patched:
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print("[PATCH] loop.cpp: added AdmitSlotGuard + fail-closed tier restore + kv-grow sizing (PR #351)")
PY
fi

echo "[4/5] Configuring and compiling CMake preset sm120..."
rm -rf "${SRC_DIR}/build/sm120"
cmake --preset sm120 \
  -DSEPPIA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_COMPILER="${NVCC_BIN}"

cmake --build --preset sm120 -j "$(nproc)"

echo "[5/5] Installing binary to ${INSTALL_BIN}..."
BUILT_BIN="$(find "${SRC_DIR}/build/sm120" -maxdepth 3 -type f -name seppia -executable | head -n 1)"
if [ -z "${BUILT_BIN}" ]; then
  echo "[ERROR] Built seppia binary not found under ${SRC_DIR}/build/sm120" >&2
  exit 1
fi

install -m 0755 "${BUILT_BIN}" "${INSTALL_BIN}"
echo "[OK] Installed: $("${INSTALL_BIN}" --version)"
