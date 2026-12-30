#!/bin/bash
# Reproduce MobileNetV3-Large fp16 CPU-reference vs SpacemiT-EP on K1.
# Usage: bash run_cpu_ep.sh <spacemit-ort-package-dir> <spine-runtime-dir> <model.onnx>
set -euo pipefail

PKG="${1:?spacemit-ort package dir}"
SPERT="${2:?spine-runtime dir}"
MODEL="${3:?model.onnx}"
WORK="$(pwd)"

cd "$PKG"
export LD_LIBRARY_PATH="$PKG/lib:$SPERT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PKG/lib/libonnxruntime_ep_spacemit.so"
EP_CFG="session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization"

# Prepare deterministic input (LCG seed, fp32 (1,3,224,224) in [-1,1]) into a test_data_set.
mkdir -p "$WORK/mbtest/test_data_set_0"
python3 "$WORK/npy_tool.py" gen "$WORK/mbtest/test_data_set_0/input_0.npy"
cp "$MODEL" "$WORK/mbtest/model.onnx"

echo "== CPU reference =="
./bin/onnx_test_runner -e cpu -I --output_dir "$WORK/run/cpu_out" "$WORK/mbtest"

echo "== EP =="
./bin/onnx_test_runner -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
  -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4" \
  -C "$EP_CFG" -I --output_dir "$WORK/run/ep_out" "$WORK/mbtest"

echo "== EP with HardSigmoid disabled =="
./bin/onnx_test_runner -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
  -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_DISABLE_OP_TYPE_FILTER|HardSigmoid" \
  -C "$EP_CFG" -I --output_dir "$WORK/run/ep_nohs_out" "$WORK/mbtest"

echo "== compare =="
python3 "$WORK/npy_tool.py" compare "$WORK/run/cpu_out/test_data_set_0/output_0.npy" "$WORK/run/ep_out/test_data_set_0/output_0.npy"
python3 "$WORK/npy_tool.py" compare "$WORK/run/cpu_out/test_data_set_0/output_0.npy" "$WORK/run/ep_nohs_out/test_data_set_0/output_0.npy"

echo "== latency: CPU 4 threads =="
./bin/onnxruntime_perf_test -m times -r 50 -I -x 4 -y 1 "$MODEL"

echo "== latency: EP 4 threads =="
./bin/onnxruntime_perf_test \
  --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" --plugin_eps SpacemiTExecutionProvider \
  --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
  -C "$EP_CFG" -x 1 -y 1 -m times -r 50 -I "$MODEL"
