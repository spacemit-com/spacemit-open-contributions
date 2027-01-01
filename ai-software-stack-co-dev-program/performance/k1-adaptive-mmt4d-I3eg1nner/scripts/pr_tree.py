"""Create a standalone local report tree with relative links for review, without publishing.

Version 2 adds the K3 X100 and A100 text evidence (no executables). The frozen
version 1 archive is unchanged; see notes/publication.md.
"""
from pathlib import Path
import os,shutil,re,sys
os.chdir(Path(__file__).resolve().parents[1])
dest=Path(sys.argv[1] if len(sys.argv)>1 else 'build/contest-pr')/'ai-software-stack-co-dev-program/performance/k1-adaptive-mmt4d-I3eg1nner'
if dest.exists():shutil.rmtree(dest)
dest.mkdir(parents=True,exist_ok=True)
for src in Path('submission').glob('*.md'):
    text=src.read_text().replace('../results/','results/').replace('../patches/','patches/').replace('../notes/','notes/').replace('../figures/','figures/').replace('../a100/','a100/')
    if src.name!='README.md':continue
    text=text.replace('](UPSTREAM.md)','](submission/UPSTREAM.md)').replace('](VALIDATION.md)','](submission/VALIDATION.md)').replace('](REPRODUCE.md)','](submission/REPRODUCE.md)').replace('](DETAILS.md)','](submission/DETAILS.md)').replace('../scripts/','scripts/').replace('../build/','build/')
    text=text.replace('`../scripts`','`scripts`').replace('`../patches`','`patches`').replace('`../results`','`results`')
    (dest/src.name).write_text(text)
K3_RESULTS=re.compile(r'^(K3[-_].*\.txt|a100-.*\.log|v72-formal\.(csv|md))$')
A100_SKIP={'grid','grid-c2','check-c2','toggle','spe_mmt4d_quantize_x8x8_inner_kernel.h','ime2c2_kernel.h','spe_mmt4d_quantize_x8x8_inner_kernel_c2.h','__pycache__'}
for src in ['submission','patches','notes','results','scripts','a100','figures']:
    for item in Path(src).iterdir():
        if src=='scripts' and item.name not in ('audit_source.py','armstate.py','stage.py','deps.py','scan-build.sh','build.sh','check.sh','formal.cc','formal.sh','formal_report.py','formal_audit.py','pair.sh','summary.py','text-check.sh','diff.cc','scan.cc','paired.py','upstream.py','check_patch.py','replay.sh','prepare-volume.sh','k3-verify.sh','k3-run.sh','k3-report.py','a100-build.py','a100-probe.cc','a100-run.sh','pr_tree.py','figures.py','v72f.py','v72g.py','formal-rem.cc','formal-tiny.cc','k3-verify-head.sh','k3-sweep.sh','k3-run-sweep.sh','k3-sweep-report.py','a100-build-head.py'):continue
        if item.name not in ('v7.patch','v72.patch','v72f.patch','v72g.patch','mutant-exitchecks.patch','00-protocol.md','v7-selfcontrol-prereg.md','k3.md','a100.md','model-attribution.md','RSI.md','v7-chaindry-prereg.md','v7-chaindry.md','v7-crossbin-prereg.md','v7-crossbin.md','v7-crossday-prereg.md','v7-crossday.md','v7-crossperiod.md','v7-indepnull.md','v7-layout-prereg.md','v7-layout.md','v7-period3.md','v7-period4-longk.md') and src in ('patches','notes'):continue
        if src=='results' and re.search(r'-rem-|-tiny-|cmake-rvvonly-|cmake-mut-|v72g-objcmp',item.name) and item.is_file():
            (dest/src).mkdir(exist_ok=True);shutil.copyfile(item,dest/item);continue  # remainder sweep and RVV-only logs  # REQUANT experiments are not part of this report
        if src=='results' and re.search(r'rq|v73|v74',item.name):continue  # REQUANT experiments are not part of this report
        if src=='results' and not re.search(r'formal|v72[fg]?-text|^summary.md|cmake-v[07]-|cmake-v72-|cmake-v72[fg]-|cmake-main72[fg]-|diff-(multi0|v7|v72|v72[fg])-|pair-v7-fresh|verified-binaries|pair-v8-scan-v7|-os.txt',item.name) and not K3_RESULTS.match(item.name):continue
        if src=='a100' and (item.name in A100_SKIP or not item.is_file()):continue
        if src=='figures' and item.suffix!='.png':continue
        if not item.is_file():continue
        (dest/src).mkdir(exist_ok=True)
        shutil.copyfile(item,dest/item)
for f in dest.rglob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        if not link.startswith('http') and not (f.parent/link).is_file():raise FileNotFoundError(f'{f}: {link}')
print(dest)
