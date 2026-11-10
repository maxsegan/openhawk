#!/usr/bin/env bash
# OpenHawk box preflight: check that a Linux GPU machine is ready to run pipeline stages.
#
# Question: before a borrowed/extra box joins a run, does everything the pipeline needs load and
# run on it? It needs no OpenHawk checkout, no sudo and no video of your own. It generates a short
# synthetic 1080p clip and checks, in order:
#   1. machine: OS, user, cores, RAM, free disk under $HOME, basic tools (git, rsync, zstd)
#   2. NVIDIA: driver version, every GPU visible with its memory
#   3. PyTorch: a throwaway venv (uv-managed Python 3.12, torch 2.10 cu128, as the pipeline pins)
#      runs a matmul, a cuDNN conv net forward pass and a large allocation on EVERY GPU
#   4. video: GPU hardware decode (NVDEC) of the synthetic clip on every GPU, frame count and
#      timestamps checked against what was encoded, then the decoded frames through the net
#   5. network (optional): Tailscale up, the coordinator host reachable, its scoreboard model
#      endpoint answering
# It prints a PASS/WARN/FAIL table and writes preflight_report.json to send back.
#
# Usage:
#   bash box_preflight.sh                              # everything except the network check
#   bash box_preflight.sh --coordinator maxblackwell   # also check the tailnet link
#   PREFLIGHT_KEEP=1 bash box_preflight.sh             # keep the work dir (venv, clip) afterwards
# Options: --work DIR (default ~/openhawk-preflight), --min-disk-gb N (default 1500),
#          --score-port N (default 8621), --skip-torch-install (reuse an existing venv in --work),
#          --gpus 0,3 (test only these GPU indices; default all).
# Downloads: uv (~30 MB) if missing, torch/torchvision cu128 wheels (~3 GB), and a static ffmpeg
# build with NVDEC (~100 MB) if the system ffmpeg lacks CUDA decode. All go under --work.
set -uo pipefail

WORK="$HOME/openhawk-preflight"; COORD=""; SCORE_PORT=8621; MIN_DISK_GB=1500; SKIP_TORCH=0; GPUS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --work) WORK="$2"; shift 2 ;;
    --coordinator) COORD="$2"; shift 2 ;;
    --score-port) SCORE_PORT="$2"; shift 2 ;;
    --min-disk-gb) MIN_DISK_GB="$2"; shift 2 ;;
    --skip-torch-install) SKIP_TORCH=1; shift ;;
    --gpus) GPUS="$2"; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$WORK"; cd "$WORK" || exit 2
RESULTS="$WORK/results.tsv"; : > "$RESULTS"
LOG="$WORK/preflight.log"; : > "$LOG"
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$RESULTS"; printf '%-5s %-28s %s\n' "$2" "$1" "$3"; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "== OpenHawk box preflight ($(date -Is), host $(hostname)) =="

# 1. machine
. /etc/os-release 2>/dev/null
case "${ID:-}" in ubuntu|debian) record os PASS "${PRETTY_NAME:-?}" ;; *) record os WARN "${PRETTY_NAME:-unknown}: tested on Ubuntu 22.04/24.04" ;; esac
grep -qi microsoft /proc/version 2>/dev/null && record wsl WARN "WSL2 detected: works, native Linux preferred"
[ "$(id -un)" = max ] && record user PASS "max" || record user WARN "user is $(id -un); the run expects user 'max' with home /home/max"
CORES=$(nproc); [ "$CORES" -ge 16 ] && record cpu PASS "$CORES threads" || record cpu FAIL "$CORES threads (need >= 16)"
RAM_GB=$(awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo)
[ "$RAM_GB" -ge 64 ] && record ram PASS "${RAM_GB} GB" || record ram FAIL "${RAM_GB} GB (need >= 64)"
DISK_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
[ "$DISK_GB" -ge "$MIN_DISK_GB" ] && record disk PASS "${DISK_GB} GB free under $HOME" || record disk FAIL "${DISK_GB} GB free under $HOME (need >= ${MIN_DISK_GB})"
missing=""; for t in git rsync zstd curl tar xz; do have "$t" || missing="$missing $t"; done
[ -z "$missing" ] && record tools PASS "git rsync zstd curl tar xz" || record tools FAIL "missing:$missing (sudo apt install$missing)"

# 2. NVIDIA
if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  [ "${DRV%%.*}" -ge 570 ] && record driver PASS "$DRV" || record driver FAIL "$DRV (need >= 570 for CUDA 12.8; we run 580)"
  [ -n "$GPUS" ] || GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
  export CUDA_VISIBLE_DEVICES="$GPUS"; NGPU=$(echo "$GPUS" | tr , '\n' | wc -l)
  while IFS=, read -r idx name mem; do record "gpu$idx" PASS "$(echo "$name" | xargs), $(echo "$mem" | xargs)"; done \
    < <(nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.total --format=csv,noheader)
else
  record driver FAIL "nvidia-smi missing or failing: install the NVIDIA driver (580 series)"; NGPU=0
fi

# 3. PyTorch in a throwaway venv
PY="$WORK/venv/bin/python"
if [ "$NGPU" -gt 0 ]; then
  if [ "$SKIP_TORCH" = 0 ] || [ ! -x "$PY" ]; then
    UV=$(command -v uv || echo "$WORK/uv/uv")
    if [ ! -x "$UV" ]; then
      mkdir -p "$WORK/uv"
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/uv" UV_NO_MODIFY_PATH=1 sh >>"$LOG" 2>&1
    fi
    echo "   installing Python 3.12 + torch 2.10 cu128 into $WORK/venv (a few minutes) ..."
    if "$UV" venv -q --python 3.12 "$WORK/venv" >>"$LOG" 2>&1 \
       && "$UV" pip install -q --python "$PY" --index-url https://download.pytorch.org/whl/cu128 \
            "torch==2.10.0" torchvision numpy >>"$LOG" 2>&1; then
      record torch_install PASS "torch 2.10.0+cu128 in $WORK/venv"
    else
      record torch_install FAIL "venv/torch install failed (see $LOG)"
    fi
  fi
fi
if [ -x "$PY" ]; then
  "$PY" - "$WORK" >>"$RESULTS" 2>>"$LOG" <<'PYEOF'
import sys, time, torch, torchvision
def out(k, s, m): print(f"{k}\t{s}\t{m}")
if not torch.cuda.is_available():
    out("torch_cuda", "FAIL", f"torch {torch.__version__} sees no CUDA device"); sys.exit()
out("torch_cuda", "PASS", f"torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, {torch.cuda.device_count()} GPUs")
import os
VIS = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if os.environ.get("CUDA_VISIBLE_DEVICES") else [str(i) for i in range(torch.cuda.device_count())]
net = torchvision.models.resnet50(weights=None).eval()  # random weights: no download
for i in range(torch.cuda.device_count()):
    try:
        d = torch.device(f"cuda:{i}")
        a = torch.randn(8192, 8192, device=d, dtype=torch.float16)
        torch.cuda.synchronize(d); t = time.time()
        for _ in range(20): a @ a
        torch.cuda.synchronize(d); tflops = 20 * 2 * 8192**3 / (time.time() - t) / 1e12
        free, total = torch.cuda.mem_get_info(d)
        big = torch.empty(int(min(20e9, free * 0.8)) // 2, dtype=torch.float16, device=d); del big
        m = net.to(d).half()
        x = torch.randn(32, 3, 224, 224, device=d, dtype=torch.float16)
        with torch.no_grad():
            m(x); torch.cuda.synchronize(d); t = time.time(); m(x); torch.cuda.synchronize(d)
        out(f"torch_gpu{VIS[i]}", "PASS", f"{torch.cuda.get_device_name(d)}: fp16 matmul {tflops:.0f} TFLOP/s, "
            f"conv net {32/(time.time()-t):.0f} img/s, {free/1e9:.0f}/{total/1e9:.0f} GB free")
        net = net.float().cpu(); torch.cuda.empty_cache()
    except Exception as e:
        out(f"torch_gpu{VIS[i]}", "FAIL", f"{type(e).__name__}: {e}"[:200])
PYEOF
  tail -n +1 "$RESULTS" | grep -E '^torch_(cuda|gpu)' | while IFS=$'\t' read -r k s m; do printf '%-5s %-28s %s\n' "$s" "$k" "$m"; done
fi

# 4. video: synthetic clip, NVDEC decode on every GPU, frames through the net
FF=ffmpeg
if ! { have ffmpeg && ffmpeg -hide_banner -hwaccels 2>/dev/null | grep -qx cuda; }; then
  if [ ! -x "$WORK/ffmpeg/bin/ffmpeg" ]; then
    mkdir -p "$WORK/ffmpeg"
    curl -LsSf https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz \
      | tar -xJ -C "$WORK/ffmpeg" --strip-components=1 >>"$LOG" 2>&1
  fi
  FF="$WORK/ffmpeg/bin/ffmpeg"
fi
CLIP="$WORK/synthetic_1080p50.mp4"; FRAMES=500   # 10 s at 50 fps, H.264, like a broadcast file
if "$FF" -hide_banner -loglevel error -y -f lavfi -i "testsrc2=size=1920x1080:rate=50" \
     -f lavfi -i "sine=frequency=440:sample_rate=48000" -t 10 -c:v libx264 -preset veryfast -pix_fmt yuv420p \
     -c:a aac "$CLIP" >>"$LOG" 2>&1; then
  record video_encode PASS "synthetic 1920x1080 50 fps clip, $FRAMES frames + audio"
  for i in ${GPUS//,/ }; do
    # h264_cuvid is the NVDEC decoder itself: it fails instead of silently falling back to the CPU
    n=$("$FF" -hide_banner -loglevel error -c:v h264_cuvid -gpu "$i" -i "$CLIP" -map 0:v -f framemd5 - 2>>"$LOG" | grep -vc '^#')
    [ "$n" = "$FRAMES" ] && record "nvdec_gpu$i" PASS "hardware decode $n/$FRAMES frames" \
                         || record "nvdec_gpu$i" FAIL "hardware decode gave ${n:-0}/$FRAMES frames (see $LOG)"
  done
  pts=$("$FF" -hide_banner -loglevel error -i "$CLIP" -map 0:v -f framemd5 - 2>/dev/null | grep -v '^#' | awk -F, '{print $3}' | sort -n | uniq | wc -l)
  [ "$pts" = "$FRAMES" ] && record timestamps PASS "$pts unique frame timestamps" || record timestamps FAIL "$pts unique timestamps of $FRAMES"
  if [ -x "$PY" ]; then
    "$PY" - "$FF" "$CLIP" >>"$RESULTS" 2>>"$LOG" <<'PYEOF'
import subprocess, sys, time, numpy as np, torch, torchvision
ff, clip = sys.argv[1], sys.argv[2]
raw = subprocess.run([ff, "-loglevel", "error", "-c:v", "h264_cuvid", "-i", clip, "-vf", "scale=640:360",
                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)
net = torchvision.models.resnet18(weights=None).eval().cuda().half()
t = time.time()
with torch.no_grad():
    for b in range(0, len(frames), 50):
        x = torch.from_numpy(frames[b:b + 50].copy()).cuda().permute(0, 3, 1, 2).half() / 255
        y = net(x)
torch.cuda.synchronize()
ok = len(frames) == 500 and torch.isfinite(y).all().item()
print(f"video_to_model\t{'PASS' if ok else 'FAIL'}\t{len(frames)} decoded frames through a conv net on the first tested GPU, {len(frames)/(time.time()-t):.0f} frames/s")
PYEOF
    grep '^video_to_model' "$RESULTS" | while IFS=$'\t' read -r k s m; do printf '%-5s %-28s %s\n' "$s" "$k" "$m"; done
  fi
else
  record video_encode FAIL "could not build the synthetic clip with $FF (see $LOG)"
fi

# 5. network (only with --coordinator)
if [ -n "$COORD" ]; then
  if have tailscale && tailscale status >/dev/null 2>&1; then
    record tailscale PASS "up as $(tailscale ip -4 2>/dev/null | head -1)"
    tailscale ping -c 1 --timeout 5s "$COORD" >>"$LOG" 2>&1 && record coordinator PASS "$COORD reachable over the tailnet" \
                                                         || record coordinator FAIL "$COORD not reachable (tailscale ping)"
  else
    record tailscale FAIL "tailscale not installed or not logged in"
  fi
  t0=$(date +%s.%N)
  if curl -fs --max-time 10 "http://$COORD:$SCORE_PORT/v1/models" >>"$LOG" 2>&1; then
    record scoreboard_model PASS "http://$COORD:$SCORE_PORT answers ($(awk "BEGIN{printf \"%.0f\", ($(date +%s.%N)-$t0)*1000}") ms)"
  else
    record scoreboard_model FAIL "http://$COORD:$SCORE_PORT/v1/models did not answer"
  fi
fi

# summary + JSON report
SUMPY="$PY"; [ -x "$SUMPY" ] || SUMPY=python3
"$SUMPY" - "$RESULTS" "$WORK/preflight_report.json" <<'PYEOF' || echo "(python3 missing: no JSON report; results in $RESULTS)"
import json, socket, sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.count("\t") == 2]
rep = {"host": socket.gethostname(), "checks": [{"check": k, "status": s, "detail": m} for k, s, m in rows]}
json.dump(rep, open(sys.argv[2], "w"), indent=1)
PYEOF
NF=$(awk -F'\t' '$2=="FAIL"' "$RESULTS" | wc -l); NW=$(awk -F'\t' '$2=="WARN"' "$RESULTS" | wc -l)
echo "== $( [ "$NF" = 0 ] && echo READY || echo NOT READY ): $NF failed, $NW warnings. Report: $WORK/preflight_report.json (log: $LOG) =="
[ "${PREFLIGHT_KEEP:-0}" = 1 ] || { rm -rf "$WORK/venv" "$WORK/uv" "$WORK/ffmpeg" "$CLIP"; }
[ "$NF" = 0 ]
