#!/bin/bash
# Wait until the L40 has been idle for STABLE consecutive polls, then run the
# full deployable CLIP baseline.  Never kills or preempts another training.
#
# Environment: ROOT, ARMS, DRAWS, SKIP_PERM, POLL (s), STABLE, MAX_HOURS.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
ROOT=${ROOT:-$W/outputs/fix-20261115-full}
POLL=${POLL:-60}
STABLE=${STABLE:-5}
MAX_HOURS=${MAX_HOURS:-72}
ARMS=${ARMS:-"class shuffle"}
DRAWS=${DRAWS:-20}
SKIP_PERM=${SKIP_PERM:-0}
LOG=$ROOT/logs/gpu_queue.log
mkdir -p "$ROOT/logs"
cd "$W/saga"

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

if pgrep -f "tools/run_baseline_fix.sh" > /dev/null; then
  log "run_baseline_fix.sh already running; queue exits"
  exit 0
fi

start=$(date +%s)
stable=0
log "queue start: poll=${POLL}s stable=${STABLE} max=${MAX_HOURS}h root=$ROOT arms=$ARMS draws=$DRAWS skip_perm=$SKIP_PERM"
while true; do
  now=$(date +%s)
  elapsed=$((now - start))
  if [ "$elapsed" -gt $((MAX_HOURS * 3600)) ]; then
    log "timeout after ${MAX_HOURS}h; GPU still not free"
    exit 2
  fi
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
         | awk -F, '$2 + 0 > 1000 {c++} END {print c + 0}')
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
         | head -1 | tr -d ' ')
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
         | head -1 | tr -d ' ')
  apps=${apps:-1}
  used=${used:-99999}
  util=${util:-100}
  if [ "$apps" -eq 0 ] && [ "$used" -lt 2000 ] && [ "$util" -lt 10 ]; then
    stable=$((stable + 1))
  else
    stable=0
  fi
  log "apps=$apps used=${used}MiB util=${util}% stable=$stable/$STABLE"
  if [ "$stable" -ge "$STABLE" ]; then
    log "GPU free for $STABLE polls; starting full baseline"
    ROOT="$ROOT" ARMS="$ARMS" DRAWS="$DRAWS" SKIP_PERM="$SKIP_PERM" \
      bash tools/run_baseline_fix.sh >> "$LOG" 2>&1
    code=$?
    log "full baseline exit code $code"
    exit "$code"
  fi
  sleep "$POLL"
done
