#!/bin/bash
set -eo pipefail
source /data/opt/env.sh
d=$(mktemp -d "$HOME/.vit-check.XXXXXXXX")
trap 'rm -rf -- "$d"' EXIT
cd "$d"
ulimit -c 0
export HOME=$d TMPDIR=$d
date -u
src=$MODELZOO/classification/vit_b_16/int8
mkdir vit
ln -s "$src"/{vit_b_16.q.onnx,test_case_0,test_case_1} vit/
sha256sum vit/*.onnx "$SPACEMIT_EP_LIB" "$SPERT/lib/libspert.so.1"
ep=SpacemiTExecutionProvider
cfg='session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization session.disable_cpu_ep_fallback|1'
for c in ${1:-4 8};do
 [[ $(ai-core-stat) == '0/8 blk (0%)' ]]
 opts="SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|$c SPACEMIT_EP_INTER_THREAD_NUM|1"
 echo "$opts"
 if [[ ${2:-} == profile || ${2:-} == archive ]];then opts+=" SPACEMIT_EP_DEBUG_PROFILE|$d/trace$c";fi
 timeout 90 nice -n 15 "$PKG/bin/onnx_test_runner" -l "$SPACEMIT_EP_LIB" -e "$ep" -i "$opts" -C "$cfg" -c 1 -r 1 vit
 if [[ ${2:-} == archive ]];then
  sha256sum trace$c*.json
  echo "BEGIN $c"
  gzip -c trace$c*.json | base64
  echo END
  continue
 fi
 if [[ ${2:-} == profile ]];then
  python3 - trace$c*.json <<'PY'
import collections,json,sys
for path in sys.argv[1:]:
 events=json.load(open(path))
 if isinstance(events,dict):events=events['traceEvents']
 print(path,len(events),collections.Counter(e.get('name') for e in events).most_common(15))
 print(collections.Counter((e['name'],e.get('tid')) for e in events if 'mmt4d' in e.get('name','')))
PY
  continue
 fi
 timeout 90 nice -n 15 "$PKG/bin/onnxruntime_perf_test" --plugin_ep_libs "$ep|$SPACEMIT_EP_LIB" --plugin_eps "$ep" --plugin_ep_options "$opts" -C "$cfg" -m times -r 20 -I vit/vit_b_16.q.onnx
done
