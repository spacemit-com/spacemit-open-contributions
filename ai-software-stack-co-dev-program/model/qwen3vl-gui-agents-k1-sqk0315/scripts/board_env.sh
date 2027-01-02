#!/usr/bin/env bash
# Source on the K1 board.  The ORT/EP/SpeRT runtime is shared with the
# Whisper-K1 environment in this workspace; override SPACEMIT_K1_HOME to move it.
export GUI_K1_HOME="${GUI_K1_HOME:-$HOME/gui-k1}"
export SPACEMIT_K1_HOME="${SPACEMIT_K1_HOME:-$HOME/whisper-k1}"
export PYTHONPATH="$GUI_K1_HOME/pylibs:$SPACEMIT_K1_HOME/pylibs${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$SPACEMIT_K1_HOME/ep/lib:$SPACEMIT_K1_HOME/spert/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$SPACEMIT_K1_HOME/ep/lib/libonnxruntime_ep_spacemit.so"
