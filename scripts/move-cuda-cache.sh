#!/bin/bash
# Move ollama's CUDA kernel cache to another folder. Run with sudo.
#
#   sudo scripts/move-cuda-cache.sh /mnt/data/ollama_cuda_cache [limit in GiB, 1-4]
#
# Stops ollama, copies the compiled kernels (so nothing has to be compiled
# again), points CUDA_CACHE_PATH and CUDA_CACHE_MAXSIZE at the new place,
# starts ollama and times one model load. Undoes the edit if a step fails.
# The old folder stays; the last lines say how to remove it.
set -Eeuo pipefail

DEST=${1:-} GIB=${2:-4}
CONF=${CONF:-/etc/ollama-cuda.conf}
API=${API:-http://127.0.0.1:11434}
die() { echo "✗ $*" >&2; exit 1; }

[[ $DEST == /* && $DEST != / && $DEST != *[[:space:]\|\&\\]* ]] || die "give an absolute folder without spaces, e.g. /mnt/data/ollama_cuda_cache"
[[ $GIB =~ ^[1-4]$ ]] || die "the limit is 1 to 4 GiB; NVIDIA's maximum is 4"
[[ $EUID == 0 ]] || die "needs root: sudo $0 $*"
[[ -f $CONF ]] || die "$CONF not found"
[[ -d $(dirname "$DEST") ]] || die "$(dirname "$DEST") does not exist (drive not mounted?)"
DEST=${DEST%/}

RUNAS=$(systemctl show ollama -p User --value); RUNAS=${RUNAS:-root}
OLD=$(sed -n 's/^CUDA_CACHE_PATH=//p' "$CONF" | tail -1 | tr -d "\"'"); OLD=${OLD%/}
[[ $OLD != "$DEST" ]] || die "the cache is already in $DEST"
[[ $DEST/ != "$OLD"/* || -z $OLD ]] || die "$DEST is inside the old cache"
if curl -sf -m 5 "$API/api/ps" | grep -q '"name"'; then
  [[ ${FORCE:-} == 1 ]] || die "a model is loaded, the restart would cut it off. Wait, or: sudo FORCE=1 $0 $*"
fi

BACKUP=$(mktemp "/tmp/$(basename "$CONF").XXXXXX"); cp -p "$CONF" "$BACKUP"
undo() { echo "✗ failed, restoring $CONF" >&2; cp -p "$BACKUP" "$CONF"; systemctl restart ollama || true; }
trap undo ERR

set_var() {   # replace the line, or add it
  if grep -q "^$1=" "$CONF"; then sed -i "s|^$1=.*|$1=$2|" "$CONF"; else echo "$1=$2" >> "$CONF"; fi
}

echo "· stopping ollama"
systemctl stop ollama
echo "· copying ${OLD:-nothing} → $DEST"
install -d -o "$RUNAS" -g "$(id -gn "$RUNAS")" -m 755 "$DEST"
if [[ -n $OLD && -d $OLD ]]; then cp -a "$OLD/." "$DEST/"; fi
set_var CUDA_CACHE_PATH "$DEST"
set_var CUDA_CACHE_MAXSIZE $((GIB * 1024 * 1024 * 1024))
echo "· starting ollama"
systemctl start ollama
for _ in $(seq 60); do curl -sf -m 2 "$API/api/version" >/dev/null && break; sleep 0.5; done
curl -sf -m 2 "$API/api/version" >/dev/null
trap - ERR
rm -f "$BACKUP"

echo "✓ $(grep -E '^CUDA_CACHE_(PATH|MAXSIZE)=' "$CONF" | paste -sd' ')"
echo "✓ $(du -sh "$DEST" | cut -f1) in $DEST"
small=$(curl -sf -m 5 "$API/api/tags" | python3 -c 'import json,sys
m = json.load(sys.stdin)["models"]; print(min(m, key=lambda x: x["size"])["name"] if m else "")' || true)
if [[ -n $small ]]; then
  t=$(curl -s -m 180 -o /dev/null -w '%{time_total}' "$API/api/generate" \
      -d "{\"model\":\"$small\",\"prompt\":\"hi\",\"stream\":false,\"keep_alive\":0,\"options\":{\"num_predict\":1}}" || echo "?")
  echo "✓ loaded $small in ${t}s (a few seconds = the moved cache works; ~50 s = it was compiled again)"
fi
if [[ -n $OLD && -d $OLD ]]; then
  echo; echo "Happy with it? The old copy can go:  sudo rm -r $OLD"
fi
