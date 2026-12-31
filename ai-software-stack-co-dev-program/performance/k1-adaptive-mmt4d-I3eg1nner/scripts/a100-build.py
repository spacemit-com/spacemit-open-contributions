"""Adapt the upstream test: only kernel calls run on the compute core."""
import os, subprocess as sp,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
root=Path('build/src-v72')
src=root/'tests/include/mmt4d_dequant_v2_test.h'
test=root/'tests/unit-tests/ime2/test_mmt4d_dequant_v2.cc'
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
header=src.read_text()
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
body=change(body,'    CheckDequant(arch.value);','''    CheckDequant(arch.value);
    cc=nullptr;
    ASSERT_EQ(executed,4u*9*2*3);
    printf("tile_vlenb=128 checked_calls=%u\\n",executed);''')
out=Path('build/a100-check.cc');out.write_text(header+body)
for p in (src,test,out):print(hashlib.sha256(p.read_bytes()).hexdigest(),p,flush=True)
sp.run(['docker','run','--rm','--network=none','--platform','linux/amd64','-v','k1b-vol:/w:ro','-v',f'{Path.cwd()}:/t','-w','/t','ubuntu:22.04','bash','-ec',r'''
g=build/deps/googletest/googletest
rt=build/deps/spine_runtime_riscv64
/w/tc/*/bin/riscv64-unknown-linux-gnu-g++ -std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O2 -fno-tree-vectorize \
 -Ibuild/src-v72/{inc,src,utils,tests/include,src/ime2,src/ime2/inner-kernel,src/ime2/micro-kernel} -I$rt/include -Ibuild/deps/spine_tensor_types/include -I$g -I$g/include \
 -DSPINE_KERNEL_ENABLE_IME2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
 build/a100-check.cc $g/src/{gtest-all,gtest_main}.cc build/src-v72/src/spe_kernel_cxx_helper.cc \
 build/src-v72/src/{ime2,scalar}/spe_mmt4d_{add_quantize_v2,quantize_v2,quantize_x*}.cc \
 -L$rt/lib -lspert -pthread -latomic -o build/a100-check
sha256sum build/a100-check
'''],check=True)
