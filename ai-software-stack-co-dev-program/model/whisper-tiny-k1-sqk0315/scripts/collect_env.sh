#!/usr/bin/env bash
# Record the exact board/software environment used in the report.
set -u
echo "== date =="; date -Is
echo "== uname =="; uname -a
echo "== os =="; grep -E '^(PRETTY_NAME|VERSION_ID|VERSION_CODENAME)=' /etc/os-release || true
echo "== kernel =="; uname -r
echo "== glibc =="; getconf GNU_LIBC_VERSION; ldd --version | head -1
echo "== cpu =="; grep -m1 -E 'model name|isa' /proc/cpuinfo | sed 's/[[:space:]]\+/ /g'
echo "== memory =="; free -h
echo "== python =="; python3 --version
python3 - <<'PY'
for m in ("numpy", "onnxruntime", "onnxruntime_ep_spacemit"):
    try:
        mod = __import__(m)
        print(f"{m} = {getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{m} = NOT INSTALLED ({e})")
PY
echo "== cpu freq/governor =="
for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq; do
  [ -r "$f" ] && echo "$f = $(cat "$f")"
done
echo "== model files =="
MODEL="${1:-models/whisper-tiny}"
[ -f "$MODEL/SHA256SUMS" ] && (cd "$MODEL" && sha256sum -c SHA256SUMS)
