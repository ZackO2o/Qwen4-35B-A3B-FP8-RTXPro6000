#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Build sfumato-ai/seppia natively for Blackwell RTX PRO 6000 (sm_120a)
#
# Automatically detects NVCC version and applies the verified CUDA 13.1 patches:
#   1. CMakeLists.txt: switch 120f-real / sm_120f -> 120a-real / sm_120a
#   2. nvfp4_quant.cuh: disable SEPPIA_HAS_BLACKWELL_E2M1_BF16_CVT (requires
#      CUDA 13.2+) so CUDA 12.8-13.1 cleanly uses the built-in fallback.
#
# Optional env vars:
#   SEPPIA_REF=f61e456           (git commit or branch; default: f61e456)
#   SRC_DIR=/opt/seppia-src      (build directory)
#   INSTALL_BIN=/usr/local/bin/seppia
# ==============================================================================

SEPPIA_REF="${SEPPIA_REF:-f61e456}"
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
  NVFP4_HDR="src/kernels/common/nvfp4_quant.cuh"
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
