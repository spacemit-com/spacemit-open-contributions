"""Make a compact SVG from validated full and matched logs, standard library only."""
from html import escape
from pathlib import Path
from math import log2
import sys
import k3sm_bench as b
import k3sm_compare as c


def draw(folder, serial=False):
    def dataset(name):
        first,second = (c.read_run(folder/f"{name}{j}.jsonl") for j in (1,2))
        mode = "full" if name in ("run","serial") else "matched"
        c.check((first[0].get("layout")=="serial")==serial,"unexpected layout")
        c.check(first[0]["mode"]==mode and second[0]["mode"]==mode, "unexpected input")
        return {(row["rows"],row["cols"]):row for row in c.compare(first,second)
                if row["base"]=="1" and row["tile"]=="4"}
    full,ctrl = (dataset("serial"),dataset("pair")) if serial else (dataset("run"),dataset("eq"))
    width,height=1080,844
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
         '<title>Short-row Softmax on K3, paired speedup vs one row per program</title>',
         '<rect width="100%" height="100%" fill="#f8fafc"/>',
         '<g font-family="Arial, sans-serif" fill="#152d41">']
    def text(x,y,s,size=15,weight=400,color="#152d41",align="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{escape(str(s))}</text>')
    def cell(x,y,r):
        state=r["conclusion"]
        g=r["speedup"]
        level=min(1,abs(log2(g))/.6)
        if state=="unclear":
            bg,fg="#e8edf2","#465568"
        elif state=="gain":
            bg,fg=("#00675c","#ffffff") if level>=.6 else ("#aeebd9","#06483c")
        else:
            bg,fg=("#a73d1a","#ffffff") if level>=.6 else ("#ffd8bf","#772809")
        out.append(f'<rect x="{x}" y="{y}" width="87" height="33" rx="4" fill="{bg}"/>')
        text(x+43.5,y+22,f"{g:.2f}×",16,600,fg,"middle")
    text(32,33,"SPACEMIT K3    /    SPINETRITON    /    FP32",14,700,"#007467")
    text(32,70,("Row loop" if serial else "2D tile")+"   /   Four rows per program vs one",31,700)
    text(32,98,"Paired time ratio  =  one-row time / four-row time. Each cell pools 24 rounds across two runs.",16)
    for x,color,s in [(32,"#00675c","Faster"),(151,"#a73d1a","Slower"),(268,"#e8edf2","Inconclusive")]:
        out.append(f'<rect x="{x}" y="119" width="18" height="14" rx="3" fill="{color}"/>')
        text(x+24,132,s,15,600)
    text(1037,132,"Two runs must agree on direction and pass the 5% threshold.",14,400,"#425469","end")
    text(32,172,"Rows",15,700)
    for j,col in enumerate(b.COLS):
        text(159+j*93,172,col,15,700,"#152d41","middle")
    def stripe(y,n,data):
        text(88,y+22,n,16,600,"#263d53","end")
        for j,col in enumerate(b.COLS):
            cell(115+93*j,y,data[n,col])
    for i,n in enumerate(b.ROWS):
        stripe(186+37*i+(i//4)*8,n,full)
    text(32,669,"513 and 514 rows above use two launches for the one-row kernel and one for the four-row kernel.",15)
    text(32,705,"Control   /   Both implementations use two launches",19,700)
    for i,n in enumerate((513,514)):
        stripe(719+37*i,n,ctrl)
    text(32,822,"Times include dispatch. Gray cells may have a large ratio if the two runs disagree.",15,400,"#425469")
    out.append("</g></svg>")
    return "\n".join(out)


def cross_chart(rows):
    """A dot is a median across six widths. Whiskers span the widths, not a CI."""
    from statistics import median
    groups = sorted({r["rows"] for r in rows})
    doc = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 714" width="1040" height="714" role="img">',
           '<title>K3 single-launch paired speedups, range across six column counts</title>',
           '<rect width="1040" height="714" fill="#f8fafc"/>',
           '<g font-family="Arial, sans-serif" fill="#152d41">']
    def label(x,y,value,pt=15,color="#152d41",weight=400,align="start"):
        doc.append(f'<text x="{x}" y="{y}" font-size="{pt}" font-weight="{weight}" text-anchor="{align}" fill="{color}">{escape(str(value))}</text>')
    def line(x,y,a,b,color,width=1):
        doc.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{width}"/>')
    def px(v):
        return round(106+(v-.25)*402,2)
    teal,red = "#00675c","#ab411c"
    label(32,34,"K3    /    FP32 SOFTMAX    /    ONE LAUNCH EACH",14,teal,700)
    label(32,73,"Four rows per program, two reduction strategies",29,"#142f42",700)
    label(32,102,"Speedup vs one row per program. Each dot is the median over six widths. Bars span the minimum to maximum.",16)
    label(82,151,"Rows",15,"#37566b",700,"end")
    label(876,151,"2D tile",16,red,700,"end")
    label(984,151,"Row loop",16,teal,700,"end")
    for i,n in enumerate(groups):
        y=184+i*34
        if i%2==0:
            doc.append(f'<rect x="24" y="{y-17}" width="980" height="34" fill="#edf2f6"/>')
    for t in (.25,.5,.75,1,1.25,1.5,1.75,2):
        col = "#304b60" if t==1 else "#cfdae2"
        line(px(t),162,px(t),644,col,2 if t==1 else 1)
        label(px(t),151,f"{t:g}×",15,"#37566b",700 if t==1 else 400,"middle")
    for i,n in enumerate(groups):
        y=184+i*34
        label(82,y+5,n,16,"#152d41",600,"end")
        for key,offset,color,right in (("T",-5,red,876),("L",5,teal,984)):
            xs = [r["speedup"] for r in rows if r["rows"]==n and r["base"]=="B" and r["variant"]==key]
            c.check(len(xs)==6, "expected six widths")
            mid = median(xs)
            line(px(min(xs)),y+offset,px(max(xs)),y+offset,color,2)
            doc.append(f'<circle cx="{px(mid)}" cy="{y+offset}" r="4.5" fill="{color}"/>')
            label(right,y+5,f"{mid:.3f}×",15,color,600,"end")
    label(32,672,"Columns: 32, 33, 64, 65, 128, 129. Each shape uses 24 paired rounds across two processes.",15)
    label(32,696,"Above 1× is faster. Ranges show variation across shapes, not uncertainty intervals.",15)
    return "\n".join(doc+["</g></svg>"])


if __name__ == "__main__":
    print(draw(Path(sys.argv[1]), "--serial" in sys.argv))
