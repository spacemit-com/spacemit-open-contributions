#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate live results using fastlio2RV tools and export timing-only evidence."""
from pathlib import Path
import argparse, csv, hashlib, json, re, sys

def fields(log, tag):
    for text in re.findall(r'\b'+tag+r' ([^\n]+)', log):
        yield {k:(v if k=='signature' else int(v)) for k,v in
               re.findall(r'([a-zA-Z_0-9]+)=([0-9a-f]+)',text)}

def single(log,tag):
    values = list(fields(log,tag))
    if len(values)>1:
        raise ValueError('multiple summaries for '+tag)
    return values[0] if values else {}

def capture(folder, out, maps):
    from cadence import analyze, events
    from verify import verify, require
    identity, checked = verify(folder, maps)
    log=(folder/'mapping.log').read_text(errors='replace')
    m=json.loads((folder/'metrics.json').read_text())
    run=json.loads((folder/'run.json').read_text())
    e=events(log)
    cadence=analyze(folder)
    env=run['env']
    require(m['continuous'] and cadence['complete'] and cadence['sequence_consistent'], 'incomplete')
    require(run['x']==4 and run['a']=='8' and env['K3_POSE_DELAY_MS']=='65', 'controls')
    require(m['stages']=='match,deskew,jacobian,classify,gain', 'stages')
    bag=Path(run['bag']).name
    dataset={'c01_new_0.db3':'c01','mid360_03_0.db3':'mid'}[bag]
    mode=env['K3_SPINE_FILTER']
    route=env.get('K3_SLAM_SUM','native')
    s={r['frame']:r for r in fields(log,'K3_SPLIT')}
    h={r['frame']:r for r in fields(log,'K3_PAIR')}
    lio={r['frame']:r for r in fields(log,'K3 LIO')}
    kind='diagnostic' if route=='check' else ('integrated' if s else 'release')
    require(kind!='release' or route=='native', 'missing range reduction trace')
    if kind!='diagnostic':
        require(run['frames']==0 and (m['lidar'],m['imu'])==dict(c01=(1154,23055),mid=(1425,28496))[dataset], 'recording')
    name=f'{dataset}_{kind}_{route}_{mode}'
    info=dict(id=name,source=folder.name,bag=bag,kind=kind,route=route,mode=mode,
              controls={k:v for k,v in env.items() if k.startswith(('K3_','OMP_')) and k not in ('K3_SLAM_SUM','K3_SPINE_FILTER')},
              stats=m,spine=single(log,'K3_SPINE'),reduce=single(log,'K3_REDUCE'),
              fp64_pair=single(log,'K3_F64PAIR'),strict=cadence['strict_pass'],
              strict_issues=cadence['strict_issues'],missed_slots=cadence['missed_slots'],
              peak_pending=cadence['peak_pending'],widths=checked['widths'],
              gain_a_ns=sum(map(int,re.findall(r'K3_WORK stage=gain .*?cpu_ns=(\d+)',log))),
              sensor_times_sha256=hashlib.sha256(json.dumps(identity[1:]).encode()).hexdigest())
    require(mode=='off' or info['spine'].get('compact',0)>0,'FP64 disabled')
    require(mode!='pool' or info['spine']['dispatched']>0,'no gain dispatch')
    require(len(lio)==m['poses']-1,'LIO frame count')
    require(not s or len(s)==m['poses'],'split frame count')
    require(route!='check' or (len(h)==len(s) and info['fp64_pair']),'missing check data')
    with (folder/'latency.csv').open(newline='') as f:
        latency=list(csv.DictReader(f))
    data=[]
    for row in latency:
        i=int(row['scan_index'])+1
        frame=e['FRAME'][int(row['scan_end_ns'])]
        published=e['OUTPUT'][i]['published_ns']
        rx=int(row['odom_monotonic_ns'])
        tx=int(row['lidar_monotonic_ns'])
        item=dict(frame=i, mapping_ns=frame['mapped_ns']-frame['begin_ns'],
                  callback_ns=frame['done_ns']-frame['begin_ns'],
                  publish_latency_ns=published-tx, receive_latency_ns=rx-tx,
                  pub_gap_ns=published-last_pub if data else '',rx_gap_ns=rx-last_rx if data else '')
        last_pub,last_rx=published,rx
        for key in ('imu_ns','voxel_ns','update_ns','match_ns','jacobian_ns','insert_ns'):
            item[key]=lio.get(i,{}).get(key,'')
        if s:
            item.update(s[i])
            require(s[i]['calls']==(0 if route=='native' else (s[i]['points']+511)//512),'batch count')
            if route=='check':
                item.update(h[i])
        data.append(item)
    require(len(data)==m['poses'],'pose count')
    out.mkdir(exist_ok=True,parents=True)
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    (out/(name+'.json')).write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
    print('PASS',name,len(data),m['odom_sha'][:12],m['map_sha'][:12],info['strict'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tools',type=Path,help='fastlio2RV/tools')
    p.add_argument('output',type=Path)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--maps',type=Path,help='optional local map archive indexed by SHA-256')
    args=p.parse_args()
    sys.path.insert(0,str(args.tools.resolve()))
    for folder in args.runs:
        capture(folder,args.output,args.maps)
