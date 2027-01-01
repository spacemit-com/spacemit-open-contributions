#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_common_inner.h"
#include <spe_kernel.h>
#include "spert_arch_info.h"
#include <riscv_vector.h>
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
using namespace mlir::speir;
using namespace mlir::speir::spekernel;
int main() {
    if (__riscv_vlenb()!=32) return 1;
    SpineArchInfoDef arch{};
    arch.fields.vector_info=32;
    arch.fields.core_ext_info.fields.rvv=1;
    arch.fields.core_ext_info.fields.ime=SPE_ARCH_IME1;
    using L=ConstPackedPtr<int8_t,Tile2D<8,8>>;
    using R=ConstPackedPtr<int8_t,Tile2D<16,8>>;
    using O=PackedPtr<float,Tile2D<1,1>>;
    constexpr auto flags=EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    auto fn=get_spe_mmt4d_quantize_function_v2<L,R,O>(arch.value,flags);
    auto expected=&spe_mmt4d_entry_v2<L,R,O,ime1::spe_mmt4d_quantize_v2<L,R,O,flags>>;
    auto ptr=fn.target<decltype(expected)>();
    if(!ptr || *ptr!=expected) return 2;
#ifdef FRESH
    for(int64_t n:{384,768})
    for(int64_t k:{96,320,768}) {
#else
    constexpr int64_t n=512;
    for(int64_t k:{64,256,1024}) {
#endif
        std::vector<int8_t> a(24*k), b(n*k);
        std::vector<int32_t> cols(n);
        std::vector<float> scale(n,0.125f),out(n*24),ref(n*24);
        for(int i=0;i<24;i++) for(int t=0;t<k;t++) a[i/8*8*k+t/8*64+i%8*8+t%8]=(i*13+t*5+2)%19-9;
        for(int j=0;j<n;j++) for(int t=0;t<k;t++) b[j/16*16*k+t/8*128+j%16*8+t%8]=(j*11+t*7+1)%17-8;
        for(int i=0;i<24;i++) for(int j=0;j<n;j++) {
            int sum=0;
            for(int t=0;t<k;t++) sum+=((i*13+t*5+2)%19-9)*((j*11+t*7+1)%17-8);
            ref[i*n+j]=sum*0.125f;
        }
        spe_epilogue_params_t<float> ep{};
        auto &p=ep.parameters;
        p.ReQuantAndDeQuant.scale=scale.data(); p.ReQuantAndDeQuant.scale_stride_0=64;
        p.MMT4D.cols_sum=cols.data(); p.MMT4D.cols_sum_stride_0=64;
        p.MinMaxClip.f_min_value=-1e8f; p.MinMaxClip.f_max_value=1e8f;
#ifdef ROTATE
        const int copies=(8<<20)/(n*k);
        b.resize(n*k*copies);
        for(int i=1;i<copies;++i) std::copy_n(b.data(),n*k,b.data()+i*n*k);
        for(int64_t m:{1,8,9}) for(int count:{1,copies}) {
            int pos=0;
            auto run=[&]{
                fn(a.data(),0,{8*k,64},b.data()+pos*n*k,0,{16*k,128},out.data(),0,{32*n,4*n},m,n,k,0,0,&ep);
                if(++pos==count) pos=0;
            };
            std::fill(out.begin(),out.end(),-999999.f);
            for(int i=0;i<count;++i){
                run();
                if(!std::equal(ref.begin(),ref.begin()+m*n,out.begin()) || !std::all_of(out.begin()+m*n,out.end(),[](float v){return v==-999999.f;})) return 3;
            }
            for(int r=0;r<5;++r){
                auto start=std::chrono::steady_clock::now();
                for(int i=0;i<copies;++i)run();
                auto elapsed=std::chrono::steady_clock::now()-start;
                printf("sample %ld %ld %ld %d %d %.2f\n",m,n,k,count,r,std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()/double(copies));
            }
#else
#ifdef FRESH
        for(int64_t m:{1,2,3,4,5,8,10,11,12}) {
#else
        for(int64_t m:{1,8,2,9,4,16,7,15,17}) {
#endif
            auto run=[&]{fn(a.data(),0,{8*k,64},b.data(),0,{16*k,128},out.data(),0,{32*n,4*n},m,n,k,0,0,&ep);};
            std::fill(out.begin(),out.end(),-999999.f);
            run();
            if(!std::equal(ref.begin(),ref.begin()+m*n,out.begin()) || !std::all_of(out.begin()+m*n,out.end(),[](float v){return v==-999999.f;})) return 3;
            for(int i=0;i<10;i++)run();
            for(int r=0;r<5;r++) {
                auto start=std::chrono::steady_clock::now();
                for(int i=0;i<100;i++)run();
                auto elapsed=std::chrono::steady_clock::now()-start;
                printf("sample %ld %ld %ld %d %.2f\n",m,n,k,r,std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()/100.);
            }
#endif
        }
    }
    puts("complete");
}
