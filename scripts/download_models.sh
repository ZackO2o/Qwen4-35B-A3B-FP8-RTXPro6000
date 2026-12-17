#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# High-speed resumable downloader for:
#   1. ukisai/Swift-Qwen4-35B-A3B-FP8                (~56.07 GiB, 33 shards)
#   2. Heretic v3 Uncensored LoRA (.gguf)            (~191 MiB)
#   3. RadixArk/Qwen4-35B-A3B-Dflash2                (~754 MiB)
#
# Resolves 302 CDN redirects once per file via single HEAD request before
# launching aria2c (-x 16 -s 16) to avoid HTTP 429 rate-limiting on mirrors.
#
# Optional env vars:
#   HF_ENDPOINT=https://hf-mirror.com   (default: https://huggingface.co)
#   HF_TOKEN=hf_...                     (optional, for gated/higher rate limits)
#   MODEL_ROOT=/srv/models              (default: /srv/models)
# ==============================================================================

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export MODEL_ROOT="${MODEL_ROOT:-/srv/models}"

if ! command -v aria2c >/dev/null 2>&1; then
  echo "[INFO] Installing aria2..."
  apt-get update -qq && apt-get install -y -qq aria2
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 is required." >&2
  exit 1
fi

mkdir -p "${MODEL_ROOT}/swift-qwen4-35b-a3b-fp8" \
         "${MODEL_ROOT}/heretic-lora" \
         "${MODEL_ROOT}/dflash2"

python3 - <<'PY'
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

HF_ENDPOINT = os.environ["HF_ENDPOINT"].rstrip("/")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
MODEL_ROOT = os.environ["MODEL_ROOT"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_headers():
    h = {"User-Agent": "Qwen4-35B-RTXPro6000-Downloader/1.0"}
    if HF_TOKEN:
        h["Authorization"] = f"Bearer {HF_TOKEN}"
    return h


def api_list_files(repo_id: str, path: str = ""):
    url = f"{HF_ENDPOINT}/api/models/{repo_id}/tree/main"
    if path:
        url += f"/{urllib.parse.quote(path)}"
    req = urllib.request.Request(url, headers=make_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    files = []
    for item in items:
        if item.get("type") == "file":
            files.append((item["path"], int(item.get("size") or 0)))
        elif item.get("type") == "directory":
            files.extend(api_list_files(repo_id, item["path"]))
    return files


def resolve_cdn_url(url: str) -> str:
    opener = urllib.request.build_opener(NoRedirect)
    cur = url
    for _ in range(5):
        req = urllib.request.Request(cur, method="HEAD", headers=make_headers())
        try:
            with opener.open(req, timeout=30):
                return cur
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location")
                if not loc:
                    return cur
                cur = urllib.parse.urljoin(cur, loc)
                # Once redirected off HF_ENDPOINT onto signed CDN storage, stop hopping
                if not cur.startswith(HF_ENDPOINT):
                    return cur
            else:
                return cur
    return cur


def download_file(repo_id: str, rel_path: str, expected_size: int, dst_dir: str):
    dst_path = os.path.join(dst_dir, rel_path)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if expected_size > 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) == expected_size:
        print(f"[SKIP] {repo_id}/{rel_path} ({expected_size / (1024**2):.1f} MiB)")
        return

    raw_url = f"{HF_ENDPOINT}/{repo_id}/resolve/main/{urllib.parse.quote(rel_path)}"
    final_url = resolve_cdn_url(raw_url)
    print(f"[GET ] {repo_id}/{rel_path} ({expected_size / (1024**2):.1f} MiB)")

    cmd = [
        "aria2c",
        "-c",
        "-x", "16",
        "-s", "16",
        "--min-split-size=4M",
        "--max-tries=8",
        "--retry-wait=3",
        "--file-allocation=none",
        "--console-log-level=warn",
        "--summary-interval=15",
        "-d", os.path.dirname(dst_path),
        "-o", os.path.basename(dst_path),
    ]
    if HF_TOKEN and final_url.startswith(HF_ENDPOINT):
        cmd.extend(["--header", f"Authorization: Bearer {HF_TOKEN}"])
    cmd.append(final_url)
    subprocess.run(cmd, check=True)


def download_repo(repo_id: str, dst_dir: str, only_files=None):
    print(f"\n=== Fetching {repo_id} -> {dst_dir} ===")
    files = api_list_files(repo_id)
    for rel_path, size in files:
        if only_files is not None and rel_path not in only_files:
            continue
        if rel_path.startswith(".git"):
            continue
        download_file(repo_id, rel_path, size, dst_dir)


download_repo(
    "ukisai/Swift-Qwen4-35B-A3B-FP8",
    os.path.join(MODEL_ROOT, "swift-qwen4-35b-a3b-fp8"),
)
download_repo(
    "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
    os.path.join(MODEL_ROOT, "heretic-lora"),
    only_files={"lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf"},
)
# Flatten LoRA file path to /srv/models/heretic-lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf
nested = os.path.join(MODEL_ROOT, "heretic-lora", "lora", "Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf")
flat = os.path.join(MODEL_ROOT, "heretic-lora", "Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf")
if os.path.exists(nested) and not os.path.exists(flat):
    os.replace(nested, flat)

download_repo(
    "RadixArk/Qwen4-35B-A3B-Dflash2",
    os.path.join(MODEL_ROOT, "dflash2"),
)

print("\n[OK] All models downloaded successfully.")
PY
