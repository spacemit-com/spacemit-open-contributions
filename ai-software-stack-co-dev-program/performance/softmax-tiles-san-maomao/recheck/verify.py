"""Recompute the replication and new experiment. Standard library by default."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
from statistics import median
import sys

import challenge as m
import k3sm_bench as b
import k3sm_compare as old
from k3sm_compare import check
from k3sm_review import review

ROOT = m.ROOT


def values(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines()]


def record(path, rows, verify):
    print(path.name, len(rows))
    buf = StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if verify:
        check(path.read_text("utf8")==buf.getvalue(),"output changed "+path.name)
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(buf.getvalue())


def paired(first,second):
    for name in ("run1","run2","eq1","eq2","serial1","serial2","pair1","pair2","cross1","cross2"):
        x,*a,last=values(first/(name+".jsonl"))
        y,*z,done=values(second/(name+".jsonl"))
        check(x["utc"]!=y["utc"] and {**x,"utc":y["utc"]}==y,"unexpected replication header "+name)
        check(len(a)==len(z)==last["cases"]==done["cases"], "length "+name)
        for left,right in zip(a,z):
            check(all(left[t]==right[t] for t in ("n","c","align64","input_sha256","thread_masks")),
                  "replication inputs/settings "+name)
            check(left["blocks"]!=right["blocks"],"identical timing data "+name)
    for folder in (first,second):
        with (folder/"boundary.csv").open(encoding="utf8") as f:
            print(folder.name,"boundary counts",Counter((r["mode"],r["requested_grid_x"],r["status"])
                                                      for r in csv.DictReader(f)))
    for experiment in ("timings","matched","serial","serial-matched","cross"):
        def read(folder):
            with (folder/(experiment+".csv")).open(encoding="utf8") as f:
                return {(r["rows"],r["cols"],r["base"],r.get("tile",r.get("variant"))):r for r in csv.DictReader(f)}
        a,z=read(first),read(second)
        check(a.keys()==z.keys(),"shape set")
        for key,x in a.items():
            y=z[key]
            ratio=float(y["speedup"])/float(x["speedup"])
            yield dict(experiment=experiment,rows=key[0],cols=key[1],base=key[2],variant=key[3],
                       previous=x["speedup"],repeat=y["speedup"],relative_change=round(ratio-1,6),
                       previous_flag=x["conclusion"],repeat_flag=y["conclusion"],
                       identical_flag=int(x["conclusion"]==y["conclusion"]))


def load(path,run,orig,with_numpy):
    head,*rows,done=values(path)
    shapes=m.shapes(run)
    expected=dict(m.settings(),kind="header",mode="challenge",run=run,seed=m.SEEDS[run-1],cases=len(shapes))
    for key in ("cpu","allowed_cpu","model","kernel","system","python","triton","numpy","runtime"):
        expected[key]=orig[key]
    check({k:v for k,v in head.items() if k!="utc"}==expected,"challenge metadata")
    check(done["kind"]=="done" and done["cases"]==len(rows)==len(shapes)
          and datetime.fromisoformat(done["utc"])>datetime.fromisoformat(head["utc"]), "incomplete")
    diag=done["runtime_check"]
    check(diag["launch_sync"] and len(diag["driver_sha256"])==64,"driver sync")
    samples={}
    for (n,c),row in zip(shapes,rows):
        check((row["n"],row["c"])==(n,c) and row["align64"]==[0,0],"shape or alignment")
        check(row["grids"]==dict(B=min(n,512),L=(n+3)//4,P=min(n,8),Q=min(n,32)),"bad grid")
        check(row["thread_masks"] and len(row["input_sha256"])==64,"metadata")
        if with_numpy:
            import numpy as np
            check(m.sha256(m.inputs(np,n,c,run).tobytes()).hexdigest()==row["input_sha256"],"input")
        for key in m.KEYS:
            a,mass,t,d=row["checks"][key]
            check(old.within(a,2e-6) and old.within(mass,1e-5) and old.within(t,a)
                  and old.within(d,3e-6),"numerical error")
        loops=row["loops"]
        check(type(loops) is int and 1<=loops<=b.MAX_REPEATS and len(row["blocks"])==b.CYCLES,"loops")
        times={k:[] for k in m.KEYS}
        for s,(order,ns) in zip(m.orders(run,n,c),row["blocks"]):
            check(s==order and len(ns)==8 and all(type(v) is int and v>0 for v in ns),"schedule")
            for k in m.KEYS:
                times[k].append(sum(v for key,v in zip(order,ns) if key==k)/(2*loops))
        for i in range(8):
            check(Counter(seq[i] for seq,_ in row["blocks"])==dict.fromkeys(m.KEYS,3),"order balance")
        samples[n,c]=row,times
    return samples,diag


def compare(a,z):
    for n,c in sorted(a):
        u,x=a[n,c]
        v,y=z[n,c]
        check(u["input_sha256"]!=v["input_sha256"] and u["thread_masks"]==v["thread_masks"],"repeat")
        for pair in ("BL","BP","BQ","LP","LQ","PQ"):
            ref,key=pair
            f,g=([left/right for left,right in zip(record[ref],record[key])] for record in (x,y))
            together=f+g
            ratio=median(together)
            flag=old.direction(f) if old.direction(f)==old.direction(g) else "unclear"
            yield dict(rows=n,cols=c,base=ref,variant=key,base_programs=u["grids"][ref],
                       candidate_programs=u["grids"][key],ref_ns=round(median(x[ref]+y[ref]),2),
                       candidate_ns=round(median(x[key]+y[key]),2),speedup_1=round(median(f),6),
                       speedup_2=round(median(g),6),speedup=round(ratio,6),
                       wins=sum(r>1 for r in together),mad=round(median(abs(r-ratio) for r in together),6),
                       conclusion=flag)


def findings(repeated,extra):
    """Summaries use shape medians, not ratios of pooled means."""
    out=["# 独立复测 · 全量结果索引","","## 原条件复现","",
         "一致指前后两次测量的判定相同。两次测量各有独立的两轮，1.05 倍门槛和每轮至少 9 / 12 次同方向的判据保持不变。",
         "","|组别|比较|形状数|首次中位数|复测中位数|复测快 / 慢 / 未定|一致|反向|",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,text in (("timings","二维"),("matched","二维等启动"),("serial","组内逐行"),
                     ("serial-matched","组内逐行等启动"),("cross","交叉")):
        for p in (("BL","BT","TL") if key=="cross" else ("14","12","24")):
            s=[r for r in repeated if r["experiment"]==key and r["base"]+r["variant"]==p]
            a,z=[median(float(x[k]) for x in s) for k in ("previous","repeat")]
            cnt=Counter(x["repeat_flag"] for x in s)
            flags=" / ".join(str(cnt[k]) for k in ("gain","regression","unclear"))
            same=sum(x["identical_flag"] for x in s)
            flips=sum({x["previous_flag"],x["repeat_flag"]}=={"gain","regression"} for x in s)
            out.append(f"|{text}|{p[0]}→{p[1]}|{len(s)}|{a:.3f}|{z:.3f}|{flags}|{same}|{flips}|")
    out.extend(["","1、2、4 为每组行数。原交叉对照 B 为逐行，T 为二维四行，L 为组内逐行四行。反向仅计从稳定快变为稳定慢或相反的项目。",
                "","## 新输入与固定网格","","每个单元格为 9 个列宽的加速比中位数。大于 1 表示箭头右侧的候选耗时更低。括号为两种输入都满足加速判据的列宽数。超过 512 行的 B 使用 512 个 program 循环处理，全部只启动一次。",
                "","|行数|B→L|B→P|B→Q|L→P|L→Q|P→Q|","|---:|---:|---:|---:|---:|---:|---:|"])
    for n in m.ROWS:
        cells=[]
        for p in ("BL","BP","BQ","LP","LQ","PQ"):
            s=[r for r in extra if r["rows"]==n and r["base"]+r["variant"]==p]
            med=median(x["speedup"] for x in s)
            count=sum(x["conclusion"]=="gain" for x in s)
            cells.append(f"{med:.3f} ({count}/9)")
        out.append(f"|{n}|"+"|".join(cells)+"|")
    out.extend(["","L 为四行循环，P 和 Q 分别最多用 8 和 32 个 program，按实际网格步长轮流处理各行。每个形状分两轮测不同输入。只在同一轮、同一输入内配对。",
                "","[原条件逐项比对](repeat.csv) · [新增逐项比对](challenge.csv)",""])
    return "\n".join(out)


def chart(extra):
    """Direct paired comparison with L avoids the change of baseline at N=513."""
    doc=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="910" viewBox="0 0 1080 910" role="img">',
         '<title>FP32 Softmax on K3, same launch count. Two cyclic grids compared with 4 contiguous rows per program</title>',
         '<rect width="1080" height="910" fill="#f8fafc"/>','<g font-family="Arial,sans-serif">']
    def label(x,y,t,size=15,col="#142f42",weight=400,align="start"):
        doc.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{weight}" text-anchor="{align}">{t}</text>')
    label(37,40,"SPACEMIT K3     /     FP32 SOFTMAX     /     SINGLE LAUNCH",15,"#00675c",700)
    label(37,81,"Cyclic grids vs four contiguous rows per program",32,"#142f42",700)
    label(37,112,"Median paired speedup across 9 widths. Counts show how many widths favor the cyclic grid on both inputs.",17)
    label(37,140,"Each shape uses 12 rounds per input. Above 1.00 means the cyclic kernel was faster.",16,"#475f71")
    label(97,188,"Rows",16,"#263d53",700,"end")
    cols=[(128,"P   /   Up to 8 programs","#00675c"),(600,"Q   /   Up to 32 programs","#365da3")]
    med={}
    for n in m.ROWS:
        for pair in ("LP","LQ"):
            s=[r for r in extra if r["base"]+r["variant"]==pair and r["rows"]==n]
            med[n,pair]=(median(x["speedup"] for x in s),sum(x["conclusion"]=="gain" for x in s))
    limit=max(1.5,max(v[0] for v in med.values())*1.04)
    unit=283/limit
    for x,name,color in cols:
        label(x,188,name,17,color,700)
        label(x+378,188,"Wins",14,color,600)
    for j,n in enumerate(m.ROWS):
        y=218+j*33
        if j%2==0:
            doc.append(f'<rect x="26" y="{y-16}" width="1028" height="32" fill="#ecf2f6"/>')
        label(95,y+5,n,16,"#203c55",600,"end")
        for pair,(x,_,col) in zip(("LP","LQ"),cols):
            g,wins=med[n,pair]
            doc.append(f'<rect x="{x}" y="{y-8}" width="{g*unit:.2f}" height="16" rx="3" fill="{col if g>=1 else "#aa4628"}"/>')
            label(x+354,y+5,f"{g:.3f}×",15,"#142f42",600,"end")
            label(x+417,y+5,f"{wins}/9",15,"#142f42",400,"end")
    for x,_,_ in cols:
        doc.append(f'<line x1="{x+unit:.2f}" y1="200" x2="{x+unit:.2f}" y2="830" stroke="#263d53" stroke-width="1.5" stroke-dasharray="3 3"/>')
        label(x+unit,849,"1.00×",14,"#475f71",600,"middle")
    label(37,881,"Column counts: 31, 32, 33, 63, 64, 65, 127, 128, 129. Both grid limits use the same cyclic kernel.",15,"#475f71")
    return "\n".join(doc+["</g></svg>",""])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--numpy",action="store_true",help="regenerate the challenge input hashes")
    p.add_argument("--folder",type=Path,default=Path(__file__).parent)
    args=p.parse_args()
    folder=args.folder
    first=ROOT/"evidence"
    second=folder/"repeat"
    review(first,True)
    if not args.verify and not (second/"timings.csv").exists():
        review(second,False)
    review(second,True)
    repeated=list(paired(first,second))
    record(folder/"repeat.csv",repeated,args.verify)
    h=values(first/"run1.jsonl")[0]
    (a,ad),(z,zd)=[load(folder/f"challenge{i}.jsonl",i,h,args.numpy) for i in (1,2)]
    check(ad==zd,"runtime identity")
    table=list(compare(a,z))
    record(folder/"challenge.csv",table,args.verify)
    summary=findings(repeated,table)
    svg=folder/"grid.svg"
    if args.verify:
        check(svg.read_text("utf8")==chart(table),"chart changed")
    else:
        with svg.open("x",encoding="utf8",newline="\n") as f:
            f.write(chart(table))
    report=folder/"summary.md"
    if args.verify:
        check(report.read_text("utf8")==summary,"summary changed")
    else:
        with report.open("x",encoding="utf8",newline="\n") as f:
            f.write(summary)
    for flag in ("BL","BP","BQ","LP","LQ","PQ"):
        for lo,hi in ((8,512),(513,2047)):
            group=[r for r in table if r["base"]+r["variant"]==flag and lo<=r["rows"]<=hi]
            print(flag,lo,hi,Counter(r["conclusion"] for r in group),median(r["speedup"] for r in group))
    print("PASS",len(a),"additional shapes,",len(a)*2*8*b.CYCLES,"additional timed batches")


if __name__=="__main__":
    main()
