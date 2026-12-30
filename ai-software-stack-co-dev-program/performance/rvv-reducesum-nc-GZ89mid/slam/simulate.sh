#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Usage: bash simulate.sh FRONTEND_CLONE NEW_WORKSPACE
set -eo pipefail
d=$(cd "$(dirname "$0")" && pwd)
rv=$(cd "$1" && pwd)
mkdir "$2"
w=$(cd "$2" && pwd)
source /opt/ros/humble/setup.bash
bag="$w/ws/src/fastlio/rosbag/c01_new"
mkdir -p "$(dirname "$bag")"
python3 -B "$rv/tools/synthetic_bag.py" make "$bag" --frames 120 --distance 3 --points 21600
FRAMES=0 bash "$d/survey.sh" "$rv" "$w" sim c01:native:pool:8 c01:base:pool:8 c01:k3:pool:8 c01:check:pool:8
python3 -B "$rv/tools/verify.py" "$w"/results/sim_*
for split in native base k3 check; do
  python3 -B "$rv/tools/synthetic_bag.py" check "$bag/truth.csv" "$w/results/sim_c01_${split}_pool_8/slam_odom.csv" > "$w/$split.json"
done
python3 -B - "$w" <<'PY'
import json, pathlib, sys, re
w=pathlib.Path(sys.argv[1])
stats={}
ref=None
for route in ('native','base','k3','check'):
    folder=w/'results'/('sim_c01_'+route+'_pool_8')
    m=json.loads((folder/'metrics.json').read_text())
    err=json.loads((w/(route+'.json')).read_text())
    sig=re.findall(r'K3_SPLIT frame=(\d+) points=(\d+) near=(\d+).*?signature=([0-9a-f]+)',(folder/'mapping.log').read_text())
    if len(sig)!=109 or m['lidar']!=120 or m['tf']!=109 or m['queue_errors']!=0:
        raise ValueError(route+' incomplete replay')
    if ref is not None and (sig,err)!=ref:
        raise ValueError(route+' inconsistent decisions or error')
    ref=(sig,err)
    stats[route]=dict(err,odom_sha=m['odom_sha'],map_sha=m['map_sha'],decisions=sum(int(r[1]) for r in sig))
(w/'simulation.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
print(json.dumps(stats['k3']))
PY
