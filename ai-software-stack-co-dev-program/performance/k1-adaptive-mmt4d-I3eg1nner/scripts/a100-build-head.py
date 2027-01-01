"""Adapt the upstream IME2 dequant test so that only the kernel calls run on an A100 compute
core (the X100 host cannot execute IME2). Same transformation as scripts/a100-build.py, but
parameterised over the source tree so the PR head's test helper can be checked:

    TREE=build/src-prhead OUT=build/a100-check-prhead python3 scripts/a100-build-head.py

The expected number of nonempty calls is derived from the helper's shape-array size
(4 flags/element combinations x shapes x 2 bias choices x 3 modes).
"""
import os,re,subprocess as sp,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
root=Path(os.environ.get('TREE','build/src-v72'))
out=Path(os.environ.get('OUT','build/a100-check'))
src=root/'tests/include/mmt4d_dequant_v2_test.h'
test=root/'tests/unit-tests/ime2/test_mmt4d_dequant_v2.cc'
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
header=src.read_text()
nshapes=int(re.search(r'std::array<std::array<int64_t, 3>, (\d+)>',header).group(1))
expect=4*nshapes*2*3
start=header.index('                if (mode == Plain) {')
end=header.index('                for (size_t i = 0; i < out.size();',start)
calls=header[start:end]
wrapper='''                unsigned long observed=0;
                auto work = [&]() {
'''+calls+'''                };
                if (!march) work();
                else {
                    auto f=cc->launch(spert::Grid{1},[&](spert::Context*) {
                        observed=__riscv_vlenb();
                        if (observed==128) work();
                    });
                    ASSERT_TRUE(f.valid());
                    ASSERT_EQ(f.sync(),spert::Status::Ok);
                    ASSERT_EQ(observed,128ul);
                    ++executed;
                }
'''
header=change(header,calls,wrapper)
header=change(header,'#pragma once','''#include <spert.hpp>
static spert::Stream* cc;
static unsigned executed;
''')
body=change(test.read_text(),'#include "mmt4d_dequant_v2_test.h"','')
body=change(body,'''    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "Requires VLEN=1024";
    }''','''    auto h=spert::backend("spacemit-k3");
    ASSERT_TRUE(h.valid());
    ASSERT_STREQ(spert::backend_name(h),"spacemit-k3");
    auto info=spert::backend_info(h);
    ASSERT_EQ(info.core_arch_id,0xa064);
    ASSERT_EQ(info.vlen,128u);
    spert::Stream stream(h,1);
    ASSERT_TRUE(stream.valid());
    ASSERT_EQ(stream.core_count(),1u);
    cc=&stream;
    executed=0;
    printf("backend=%s arch=%lx host_vlenb=%lu granted=%u\\n",spert::backend_name(h),(unsigned long)info.core_arch_id,(unsigned long)__riscv_vlenb(),stream.core_count());''')
body=change(body,'= __riscv_vlenb();','= info.vlen;')
body=change(body,'    CheckDequant(arch.value);',f'''    CheckDequant(arch.value);
    cc=nullptr;
    ASSERT_EQ(executed,{expect}u);
    printf("tile_vlenb=128 shapes={nshapes} checked_calls=%u\\n",executed);''')
out.with_suffix('.cc').write_text(header+body)
for p in (src,test,out.with_suffix('.cc')):print(hashlib.sha256(p.read_bytes()).hexdigest(),p,flush=True)
inc=' '.join(f'-I{root}/{d}' for d in ('inc','src','utils','tests/include','src/ime2','src/ime2/inner-kernel','src/ime2/micro-kernel'))
srcs=' '.join(f'{root}/src/{d}/spe_mmt4d_{f}' for d in ('ime2','scalar') for f in ('add_quantize_v2.cc','quantize_v2.cc','quantize_x*.cc'))
sp.run(['docker','run','--rm','--network=none','--platform','linux/amd64','-v','k1b-vol:/w:ro','-v',f'{Path.cwd()}:/t','-w','/t','ubuntu:22.04','bash','-ec',f'''
g=build/deps/googletest/googletest
rt=build/deps/spine_runtime_riscv64
/w/tc/*/bin/riscv64-unknown-linux-gnu-g++ -std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O2 -fno-tree-vectorize \\
 {inc} -I$rt/include -Ibuild/deps/spine_tensor_types/include -I$g -I$g/include \\
 -DSPINE_KERNEL_ENABLE_IME2 -ffunction-sections -fdata-sections -Wl,--gc-sections \\
 {out.with_suffix('.cc')} $g/src/{{gtest-all,gtest_main}}.cc {root}/src/spe_kernel_cxx_helper.cc {srcs} \\
 -L$rt/lib -lspert -pthread -latomic -o {out}
sha256sum {out}
'''],check=True)
print('expected nonempty calls:',expect,'shapes:',nshapes)
