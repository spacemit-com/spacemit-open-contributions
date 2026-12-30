#!/usr/bin/env bash
# Source this file on the K1 board before running the scripts.
# Layout expected under WHISPER_K1_HOME (default: directory containing scripts/):
#   ep/      extracted spacemit-ort.riscv64.2.1.0-a4.tar.gz
#   spert/   extracted spine-runtime.riscv64.0.7.6.tar.gz
#   pylibs/  pip --target with onnxruntime==1.31.1+spacemit.a0 and onnxruntime-ep-spacemit==2.1.0a4
export WHISPER_K1_HOME="${WHISPER_K1_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$WHISPER_K1_HOME/pylibs${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$WHISPER_K1_HOME/ep/lib:$WHISPER_K1_HOME/spert/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$WHISPER_K1_HOME/ep/lib/libonnxruntime_ep_spacemit.so"
