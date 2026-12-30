#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recompute per-frame SLAM evidence from the exported, sensor-free timing files."""
from pathlib import Path
import csv
import json
import math
import sys
from statistics import mean

def check(value, label):
    if not value:
        raise ValueError(label)

def load(root):
    reports = {}
    for info in sorted(root.glob('*.json')):
        meta = json.loads(info.read_text(encoding='utf8'))
        m = meta['stats']
        name=meta['id']
        with info.with_suffix('.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        check(name==info.stem and name not in reports and m['valid'] and m['continuous'],name)
        check(len(rows)==m['poses']==m['tf']==m['lidar']-11,name+' lost poses')
        check([int(r['frame']) for r in rows]==list(range(12,m['lidar']+1)),name+' sequence')
        check(m['queue_errors']==0 and m['received']==[m['lidar'],m['imu'],m['lidar'],0],name+' inputs')
        check(m['x']==4 and int(m['a'])==8 and meta['controls']['K3_POSE_DELAY_MS']=='65',name+' controls')
        expected=(180, m['imu']) if meta['kind']=='diagnostic' else {'c01':(1154,23055),'mid':(1425,28496)}[name.split('_')[0]]
        check((m['lidar'],m['imu'])==expected,name+' sensor counts')
        check(abs(m['x100_s']+m['ai_s']-m['cpu_s'])<1.e-6,name+' CPU seconds')
        def samples(key):
            return [int(r[key]) for r in rows if r.get(key,'')!='']
        def total(key):
            return sum(samples(key))
        def gaps(key):
            return sum(not 95000000 <= x <= 105000000 for x in samples(key))
        def p99(key):
            v=sorted(samples(key))
            return v[math.ceil(.99*len(v))-1]/1e6
        def ms(key):
            v=samples(key)
            return mean(v)/1e6 if v else 0.
        def hz(key):
            return 1e9/mean(samples(key))
        check(abs(p99('receive_latency_ns')-m['p99_ms'])<1e-5,name+' latency')
        check(len(samples('pub_gap_ns'))==len(samples('rx_gap_ns'))==len(rows)-1,name+' intervals')
        check(len(samples('mapping_ns'))==len(samples('receive_latency_ns'))==len(rows),name+' timings')
        if meta['kind']!='release':
            check(total('points')>0 and len(samples('split_ns'))==len(rows),name+' split')
            check(all(int(r['calls'])==(0 if meta['route']=='native' else (int(r['points'])+511)//512) for r in rows),name+' nc calls')
            if meta['route'] in ('base','k3'):
                check(len(samples('sum_ns'))==len(rows) and min(samples('sum_ns'))>0,name+' kernel timings')
        strict = (gaps('pub_gap_ns')==0 and max(samples('receive_latency_ns'))<=100000000 and
                  max(samples('publish_latency_ns'))<=100000000)
        check(strict==meta['strict'],name+' cadence')
        row=dict(run=name,frames=m['lidar'],imu=m['imu'],poses=len(rows),tf=m['tf'],queue_errors=m['queue_errors'],
                 x_s=m['x100_s'],a_s=m['ai_s'],total_s=m['cpu_s'],
                 x_pct=m['x100_s']/m['elapsed_s']/4*100,a_pct=m['ai_s']/m['elapsed_s']/8*100,
                 map_mean_ms=ms('mapping_ns'),map_p99_ms=p99('mapping_ns'),callback_mean_ms=ms('callback_ns'),
                 rx_p99_ms=p99('receive_latency_ns'),rx_max_ms=max(samples('receive_latency_ns'))/1e6,
                 publish_hz=hz('pub_gap_ns'),pub_gaps=gaps('pub_gap_ns'),rx_gaps=gaps('rx_gap_ns'),
                 rx_min_gap_ms=min(samples('rx_gap_ns'))/1e6,rx_max_gap_ms=max(samples('rx_gap_ns'))/1e6,
                 pub_min_gap_ms=min(samples('pub_gap_ns'))/1e6,pub_max_gap_ms=max(samples('pub_gap_ns'))/1e6,
                 over_100ms=sum(x>100000000 for x in samples('receive_latency_ns')),
                 slots_late=meta['missed_slots'],strict=strict,points=total('points'),near=total('near'),
                 guards=total('guards'),batches=total('calls'),pack_mean_ms=ms('pack_ns'),sum_mean_ms=ms('sum_ns'),
                 split_mean_ms=ms('split_ns'),voxel_mean_ms=ms('voxel_ns'),update_mean_ms=ms('update_ns'),
                 compact=meta['spine'].get('compact',0),dispatch=meta['spine'].get('dispatched',0),
                 gain_a_s=meta['gain_a_ns']/1e9,absmax_calls=meta['reduce'].get('calls',0),
                 absmax_ms=meta['reduce'].get('ns',0)/1e6,odom_sha=m['odom_sha'],map_sha=m['map_sha'])
        if meta['kind']=='diagnostic':
            pair=meta['fp64_pair']
            check(len(samples('base_ns'))==len(samples('k3_ns'))==len(rows) and pair['calls']==2*meta['reduce']['calls'],name+' paired counts')
            row.update(paired_base_ms=total('base_ns')/1e6,paired_k3_ms=total('k3_ns')/1e6,
                       paired_wins=sum(int(v['base_ns'])>int(v['k3_ns']) for v in rows))
            print(name,'points',row['points'],'calls per version',2*row['batches'],'FP32 ms',
                  total('base_ns')/1e6,total('k3_ns')/1e6,'speedup',total('base_ns')/total('k3_ns'))
            print(name,'FP64 paired',pair,'speedup',pair['scalar_ns']/pair['rvv_ns'])
        reports[name]=(meta,rows,row)
    return reports

def compare(reports,partial=False):
    for key in ('c01','mid'):
        entries=[v for name,v in reports.items() if name.startswith(key+'_') and v[0]['kind']!='diagnostic']
        if not entries and partial: continue
        check(len(entries)>0,'missing '+key)
        first=entries[0][0]
        for meta,rows,row in entries:
            check(meta['controls']==first['controls'],row['run']+' differing environment')
            check(meta['bag']==first['bag'] and meta['sensor_times_sha256']==first['sensor_times_sha256'],row['run']+' differing window')
            for field in ('map_sha','odom_sha'):
                check(meta['stats'][field]==first['stats'][field],row['run']+' differing '+field)
        split=[v[1] for v in entries if v[0]['kind']=='integrated']
        for rows in split[1:]:
            for a,b in zip(split[0],rows):
                check(all(a[k]==b[k] for k in ('frame','points','near','signature')),key+' differing split '+a['frame'])
        print(key,'consistent runs',len(entries),'split checks',len(split))
        for a,b in [('release_native_off','release_native_host'),('release_native_host','release_native_pool'),
                    ('release_native_off','release_native_pool'),('integrated_base_pool','integrated_k3_pool'),
                    ('integrated_native_pool','integrated_k3_pool')]:
            if partial and not all(key+'_'+t in reports for t in (a,b)): continue
            p,q=[reports[key+'_'+t][2] for t in (a,b)]
            changes={k:round(100*(q[k]/p[k]-1),3) for k in ('sum_mean_ms','split_mean_ms','voxel_mean_ms',
                     'map_mean_ms','map_p99_ms','rx_p99_ms','x_s','a_s','total_s') if p[k]}
            print(key,a,'to',b,'time change (%)',changes)
        if not partial:
            check(key+'_diagnostic_check_pool' in reports,key+' missing diagnostics')
            diag,paired,_=reports[key+'_diagnostic_check_pool']
            check(diag['controls']==first['controls'] and len(split)==3 and len(entries)==6,key+' missing groups')
            for a,b in zip(paired,split[0]):
                check(all(a[k]==b[k] for k in ('frame','points','near','signature')),key+' diagnostic prefix '+a['frame'])
            print(key,'diagnostic prefix verified',len(paired))

def write(reports,out):
    with out.open('w',encoding='utf8',newline='') as stream:
        for idx,(_,_,row) in enumerate(reports.values()):
            if not idx:
                columns=dict.fromkeys(k for _,_,r in reports.values() for k in r)
                w=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
                w.writeheader()
            w.writerow({k:round(v,8) if type(v)==float else v for k,v in row.items()})

if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'data'
    results=load(root)
    compare(results,'--partial' in sys.argv)
    write(results,root.parent/'slam_summary.csv')
