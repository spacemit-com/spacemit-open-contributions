#!/usr/bin/env bash
# Record the K1 environment used for the report.
set -u
export PYTHONPATH="$HOME/gui-k1/pylibs:$HOME/whisper-k1/pylibs${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$HOME/whisper-k1/ep/lib:$HOME/whisper-k1/spert/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$HOME/whisper-k1/ep/lib/libonnxruntime_ep_spacemit.so"
echo "== date =="; date -Is
echo "== uname =="; uname -a
echo "== os =="; grep -E '^(PRETTY_NAME|VERSION_ID|VERSION_CODENAME)=' /etc/os-release || true
echo "== kernel =="; uname -r
echo "== glibc =="; getconf GNU_LIBC_VERSION
echo "== cpu =="; nproc; grep -m1 -E '^isa|^model name' /proc/cpuinfo | sed 's/[[:space:]]\+/ /g'
echo "== memory =="; free -h
echo "== disk =="; df -h /
echo "== python =="; python3 --version
python3 - <<'PY'
for m in ("numpy", "PIL", "jinja2", "tokenizers", "onnxruntime", "onnxruntime_ep_spacemit"):
    try:
        mod = __import__(m)
        print(f"{m} = {getattr(mod, '__version__', 'unknown')} ({getattr(mod, '__file__', '')})")
    except Exception as e:
        print(f"{m} = NOT INSTALLED ({e})")
PY
echo "== freq/governor =="
for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq; do
  [ -r "$f" ] && echo "$f = $(cat "$f")"
done
