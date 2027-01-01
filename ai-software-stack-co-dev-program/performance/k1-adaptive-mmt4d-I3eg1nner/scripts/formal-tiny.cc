// Small-width variant of formal.cc: same protocol, but 15 and 17 columns (one partial
// or one full plus one partial column tile) at depths 32 and 41 (four K8 tiles, and four
// plus a two-tile remainder). Shapes: M in {1,2,3,4,5,7,8,9} x (N,K) in the four pairs.
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_common_inner.h"
#include <spe_kernel.h>
#include "spert_arch_info.h"
#include <riscv_vector.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <array>
#include <utility>
#include <vector>
using namespace mlir::speir;
using namespace mlir::speir::spekernel;
using Clock=std::chrono::steady_clock;
using Bytes=std::vector<int8_t>;
// Plain row-major to panel-major reference pack over kc = ceil(k/8) K8 tiles,
// excluding allocation. Padding stays zero: the buffers are cleared once in main.
__attribute__((noinline)) double pack(const Bytes& in,Bytes& out,int rows,int k,int tile){
    auto t=Clock::now();
    const int kc=(k+7)/8;
    for(int i=0;i<rows;i++) for(int j=0;j<k;j+=8)
        memcpy(&out[i/tile*(tile*kc*8)+(j/8)*(tile*8)+(i%tile)*8],&in[i*k+j],std::min(8,k-j));
    asm volatile("" ::: "memory");
    return std::chrono::duration<double,std::nano>(Clock::now()-t).count();
}
int main(){
    if(__riscv_vlenb()!=32)return 1;
    SpineArchInfoDef arch{};
    arch.fields.vector_info=32;arch.fields.core_ext_info.fields.rvv=1;
    arch.fields.core_ext_info.fields.ime=SPE_ARCH_IME1;
    using L=ConstPackedPtr<int8_t,Tile2D<8,8>>;
    using R=ConstPackedPtr<int8_t,Tile2D<16,8>>;
    using O=PackedPtr<float,Tile2D<1,1>>;
    constexpr auto flags=EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    auto fn=get_spe_mmt4d_quantize_function_v2<L,R,O>(arch.value,flags);
    auto expected=&spe_mmt4d_entry_v2<L,R,O,ime1::spe_mmt4d_quantize_v2<L,R,O,flags>>;
    auto ptr=fn.target<decltype(expected)>();if(!ptr||*ptr!=expected)return 2;
    for(const auto [n,k]:std::array<std::pair<int,int>,4>{{{15,32},{15,41},{17,32},{17,41}}}){
        const int kc=(k+7)/8;  // K8 tiles; 64 bytes per A tile row block, 128 per B tile
        Bytes x(136*k),y(n*k),a(17*64*kc),b((n+15)/16*128*kc);
        std::fill(a.begin(),a.end(),0);std::fill(b.begin(),b.end(),0);
        for(int i=0;i<136;i++)for(int j=0;j<k;j++)x[i*k+j]=(i*13+j*5+2)%19-9;
        for(int i=0;i<n;i++)for(int j=0;j<k;j++)y[i*k+j]=(i*11+j*7+1)%17-8;
        pack(y,b,n,k,16);double rhs=pack(y,b,n,k,16);
        std::vector<int32_t> cols(n);std::vector<float> scale(n,0.125f),out(136*n);
        spe_epilogue_params_t<float> ep{}; auto &p=ep.parameters;
        p.ReQuantAndDeQuant.scale=scale.data();p.ReQuantAndDeQuant.scale_stride_0=64;
        p.MMT4D.cols_sum=cols.data();p.MMT4D.cols_sum_stride_0=64;
        p.MinMaxClip.f_min_value=-1e8f;p.MinMaxClip.f_max_value=1e8f;
        // Operands repeat every 19 rows and 17 columns.
        int ref[19][17]={};
        for(int i=0;i<19;i++)for(int j=0;j<17;j++)for(int t=0;t<k;t++)ref[i][j]+=x[i*k+t]*y[j*k+t];
        for(int m:{1,2,3,4,5,7,8,9}){
            pack(x,a,m,k,8);double lhs=pack(x,a,m,k,8);
            auto run=[&]{fn(a.data(),0,{64L*kc,64},b.data(),0,{128L*kc,128},out.data(),0,{32L*n,4L*n},m,n,k,0,0,&ep);};
            std::fill(out.begin(),out.end(),-999999.f);run();
            for(int i=0;i<136*n;i++)if(out[i]!=(i<m*n?ref[i/n%19][i%n%17]*.125f:-999999.f))return 3;
            int reps=std::clamp(4000000/(n*k*((m+7)/8)),1,100);
            for(int r=0;r<10;r++)for(int j=0;j<reps;j++)run();
            auto start=Clock::now();for(int j=0;j<reps;j++)run();
            double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count()/reps;
            printf("row %d %d %d %d %.3f %.0f %.0f\n",m,n,k,reps,ns,lhs,rhs);
        }
    }
    puts("complete");
}
