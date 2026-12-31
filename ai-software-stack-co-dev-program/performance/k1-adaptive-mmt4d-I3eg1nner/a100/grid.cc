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
using namespace mlir::speir;
using namespace mlir::speir::spekernel;
using namespace std;
using Clock=chrono::steady_clock;
struct Shape {int m,n,k;};
int main(int argc,char**){
    bool dma=argc>1;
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
    auto fn=get_spe_mmt4d_quantize_function_v2<L,R,O>(arch.value,flags);
    auto expected=&spe_mmt4d_entry_v2<L,R,O,ime2::spe_mmt4d_quantize_v2<L,R,O,flags>>;
    auto ptr=fn.target<decltype(expected)>();assert(ptr && *ptr==expected);
    const Shape cases[]={{1,512,64},{2,512,64},{3,512,64},{4,512,64},{1,512,512},{4,512,512},{16,512,512},{17,513,513},{1,2048,1024},{16,2048,1024},{64,2048,1024},{197,768,768},{197,3072,768},{197,768,3072}};
    for(int batch=0;batch<5;++batch)for(int idx=0;idx<4;++idx){
        int cores=1<<(batch%2?3-idx:idx);
        if(dma && cores!=1)continue;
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
            for(int z=-1;z<3;z++){
                int mode=z<0?-1:batch%2?2-z:z;
                if(!dma && mode>0)continue;
                if(mode<0 && m!=1)continue;
                auto run=[&]{
                    auto f=stream.launch(spert::Grid{(unsigned)cores},[&](spert::Context *ctx){
                        assert(__riscv_vlenb()==128);
                        if(mode<0)return;
                        int id=ctx->program_id(),lo=id*panels/cores,hi=(id+1)*panels/cores;
                        if(lo==hi)return;
                        auto compute=[&](int j,int end,int8_t* data){
                            fn(a.data(),0,{16L*kp,256},data,0,{32L*kp,512},out.data()+32*j,0,{64L*pitch,4L*pitch},m,min(n,32*end)-32*j,k,0,32*j,&ep);
                        };
                        if(!mode){compute(lo,hi,b+lo*32*kp);return;}
                        int step=max(1,65536/(32*kp)),bytes=step*32*kp;
                        auto buf=ctx->alloc_shared(mode*bytes);assert(buf.data);
                        auto slot=[&](int j){return (int8_t*)buf.data+((j-lo)/step%mode)*bytes;};
                        auto copy=[&](int j){return ctx->copy_async(slot(j),b+j*32*kp,min(step,hi-j)*32*kp);};
                        auto pending=copy(lo);
                        for(int j=lo;j<hi;j+=step){
                            assert(pending.valid() && pending.sync()==spert::Status::Ok);
                            if(mode==2 && j+step<hi)pending=copy(j+step);
                            compute(j,min(j+step,hi),slot(j));
                            if(mode==1 && j+step<hi)pending=copy(j+step);
                        }
                        ctx->free_shared(buf);
                    });
                    assert(f.valid() && f.sync()==spert::Status::Ok);
                };
                fill(out.begin(),out.end(),-99999);run();
                if(mode>=0 && out!=ref){printf("FAIL %d %d %d %d %d\n",cores,m,n,k,mode);return 3;}
                run();printf("ns %d %d %d %d %d %d",batch,cores,m,n,k,mode);
                for(int i=0;i<9;i++){
                    auto t=Clock::now();run();auto dt=Clock::now()-t;
                    printf(" %lld",(long long)chrono::duration_cast<chrono::nanoseconds>(dt).count());
                }
                assert(mode<0 || out==ref);puts("");
            }
            spert::Free(b);
        }
    }
    puts("complete");
}
