// Same-binary A/B/A: the original IME2 kernel and the C2 candidate are both
// linked into this executable and selected per arm. See round2-prereg.md.
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_common_inner.h"
#include <spe_kernel.h>
#include <spert.hpp>
#include "spert_arch_info.h"
#include <riscv_vector.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cassert>
#include "ime2c2_kernel.h"
using namespace mlir::speir;
using namespace mlir::speir::spekernel;
using namespace std;
using Clock=chrono::steady_clock;
struct Shape {int m,n,k;};
using Entry=void(*)(void*,int64_t,const std::array<int64_t,2>&,void*,int64_t,const std::array<int64_t,2>&,void*,int64_t,const std::array<int64_t,2>&,int64_t,int64_t,int64_t,int64_t,int64_t,void*);
int main(){
    setbuf(stdout,nullptr);
    auto h=spert::backend("spacemit-k3");
    assert(h.valid() && spert::backend_info(h).core_arch_id==0xa064);
    printf("backend %s host_vlenb %lu\n",spert::backend_name(h),(unsigned long)__riscv_vlenb());
    SpineArchInfoDef arch{};
    arch.fields.vector_info=128;arch.fields.core_ext_info.fields.rvv=1;
    arch.fields.core_ext_info.fields.ime=SPE_ARCH_IME2;
    using L=ConstPackedPtr<int8_t,Tile2D<16,16>>;
    using R=ConstPackedPtr<int8_t,Tile2D<32,16>>;
    using O=PackedPtr<float,Tile2D<1,1>>;
    constexpr auto flags=EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    Entry entry[3]={
        &spe_mmt4d_entry_v2<L,R,O,ime2::spe_mmt4d_quantize_v2<L,R,O,flags>>,
        &spe_mmt4d_entry_v2<L,R,O,ime2c2::spe_mmt4d_quantize_v2<L,R,O,flags>>,
        &spe_mmt4d_entry_v2<L,R,O,ime2::spe_mmt4d_quantize_v2<L,R,O,flags>>};
    assert(entry[0]==entry[2] && entry[0]!=entry[1]);
    // The production dispatch must still resolve to the original kernel.
    auto fn=get_spe_mmt4d_quantize_function_v2<L,R,O>(arch.value,flags);
    auto ptr=fn.target<Entry>();assert(ptr && *ptr==entry[0]);
    const Shape cases[]={{1,512,64},{2,512,64},{3,512,64},{4,512,64},{1,512,512},{4,512,512},{16,512,512},{17,513,513},{1,2048,1024},{16,2048,1024},{64,2048,1024},{197,768,768},{197,3072,768},{197,768,3072}};
    const char* name[3]={"A1","B","A2"};
    for(int batch=0;batch<5;++batch)for(int arm=0;arm<3;++arm){
        const int order[2][4]={{1,2,4,8},{8,4,2,1}};
        for(int ci=0;ci<4;++ci){
            int cores=order[batch%2][ci];
            spert::Stream stream(h,cores);
            assert(stream.valid() && stream.core_count()==cores);
            for(auto shape:cases){
                int m=shape.m,n=shape.n,k=shape.k;
                int kp=(k+15)/16*16,panels=(n+31)/32,np=panels*32, pitch=np+32;
                vector<int8_t> a((m+15)/16*16*kp);
                auto b=(int8_t*)spert::Alloc(np*kp,spert::kMemMMZ);assert(b);
                fill_n(b,np*kp,0);
                auto x=[](int i,int t){return (13*i+5*t+2)%19-9;};
                auto y=[](int j,int t){return (11*j+7*t+1)%17-8;};
                for(int i=0;i<m;i++)for(int t=0;t<k;t++)a[i/16*16*kp+t/16*256+i%16*16+t%16]=x(i,t);
                for(int j=0;j<n;j++)for(int t=0;t<k;t++)b[j/32*32*kp+t/16*512+j%32*16+t%16]=y(j,t);
                vector<int> cols(np);vector<float> scale(np),bias(np),out((m+1)*pitch),ref(out.size(),-99999);
                spe_epilogue_params_t<float> ep{};auto &p=ep.parameters;
                p.ReQuantAndDeQuant.scale=scale.data();p.ReQuantAndDeQuant.scale_stride_0=128;
                p.MMT4D.cols_sum=cols.data();p.MMT4D.cols_sum_stride_0=128;
                p.AddBias.bias=bias.data();p.AddBias.bias_stride_0=128;
                p.MinMaxClip.f_min_value=-1e8f;p.MinMaxClip.f_max_value=1e8f;
                int dots[19][17]={};
                for(int i=0;i<19;i++)for(int j=0;j<17;j++)for(int t=0;t<k;t++)dots[i][j]+=x(i,t)*y(j,t);
                for(int j=0;j<n;j++){
                    cols[j]=j%5-2;scale[j]=(1+j%7)*.125f;bias[j]=j*.0625f;
                    for(int i=0;i<m;i++)ref[i*pitch+j]=(dots[i%19][j%17]+cols[j])*scale[j]+bias[j];
                }
                Entry e=entry[arm];
                auto run=[&]{
                    auto f=stream.launch(spert::Grid{(unsigned)cores},[&](spert::Context *ctx){
                        assert(__riscv_vlenb()==128);
                        int id=ctx->program_id(),lo=id*panels/cores,hi=(id+1)*panels/cores;
                        if(lo==hi)return;
                        e(a.data(),0,{16L*kp,256},b+lo*32*kp,0,{32L*kp,512},out.data()+32*lo,0,{64L*pitch,4L*pitch},m,min(n,32*hi)-32*lo,k,0,32*lo,&ep);
                    });
                    assert(f.valid() && f.sync()==spert::Status::Ok);
                };
                fill(out.begin(),out.end(),-99999);run();
                if(out!=ref){printf("FAIL %d %d %d %d %d %s\n",batch,cores,m,n,k,name[arm]);return 3;}
                run();printf("ns %d %s %d %d %d %d",batch,name[arm],cores,m,n,k);
                for(int i=0;i<9;i++){
                    auto t=Clock::now();run();auto dt=Clock::now()-t;
                    printf(" %lld",(long long)chrono::duration_cast<chrono::nanoseconds>(dt).count());
                }
                assert(out==ref);puts("");
                spert::Free(b);
            }
        }
    }
    puts("complete");
}
